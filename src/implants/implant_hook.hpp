// SPDX-License-Identifier: Apache-2.0
// M3 scriptable residual implants: the ggml scheduler eval hook.
//
// The callback is installed through llama_context_params::cb_eval and
// cb_eval_user_data.  Its type is ggml_backend_sched_eval_callback, the
// scheduler's two-phase (ask then handle) eval callback.  It observes only the
// four named residual tensors below
// and only for the batch tokens that fall inside a hook's (seq_id, pos) span.
// With no active hook the callback returns false for every ask call, so the
// scheduler batches the whole graph and the implant path never calls
// ggml_backend_tensor_get/set (zero extra device synchronisations).
#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

// Residual tensors that a hook may address.  loopvec_pre / loopvec_pN are
// named by the Inkling loop graph; l_out-<layer> and result_norm are named by
// llama_context::graph_get_cb().
inline constexpr const char * IMPLANT_TENSORS[] = {
    "loopvec_pre",
    "loopvec_p0",
    "loopvec_p1",
    "loopvec_p2",
    "l_out-17",
    "result_norm",
};

inline constexpr const char * IMPLANT_KINDS[] = {
    "probe",
    "add",
    "norm_add",
    "ablate",
};

struct ImplantHook {
    std::string           tensor = "loopvec_p2";
    std::string           kind   = "probe";   // probe | add | norm_add | ablate
    int                   seq_id = 0;         // -1 matches every sequence
    int                   pos_min = 0;        // inclusive
    int                   pos_max = std::numeric_limits<int>::max();  // exclusive
    bool                  gen_only = false;   // pos >= gen_start instead of [pos_min, pos_max)
    int                   gen_start = -1;     // set by the driver for gen_only
    float                 alpha = 0.0f;       // add / norm_add scale
    float                 beta  = 1.0f;       // ablate scale
    float                 bias  = 0.0f;       // probe offset b
    std::vector<float>    vector;             // probe: w, add/norm_add: v, ablate: u
    bool                  active = true;

    bool matches(int seq, int pos) const {
        if (!active) return false;
        if (seq_id >= 0 && seq != seq_id) return false;
        if (gen_only) {
            const int lo = gen_start >= 0 ? gen_start : pos_min;
            return pos >= lo;
        }
        return pos >= pos_min && pos < pos_max;
    }
};

struct ProbeRead {
    int         seq_id = 0;
    int         pos    = 0;
    std::string tensor;
    double      dot  = 0.0;
    double      norm = 0.0;
};

class ImplantEngine {
public:
    int                   n_embd = 0;
    std::vector<ImplantHook> hooks;
    std::vector<ProbeRead>   probe_reads;
    std::int64_t          tensor_get_calls = 0;
    std::int64_t          tensor_set_calls = 0;

    // The columns of a hidden tensor are the tokens of the ubatch currently
    // being decoded.  The driver sets this immediately before llama_decode
    // and clears it after, so a column index maps to (seq_id, pos).
    struct ActiveBatch {
        bool             valid = false;
        std::vector<int> seq;
        std::vector<int> pos;
    } batch;

    bool has_active() const {
        for (const ImplantHook & h : hooks) {
            if (h.active) return true;
        }
        return false;
    }

    void set_batch(const std::vector<int> & seq, const std::vector<int> & pos) {
        batch.valid = true;
        batch.seq   = seq;
        batch.pos   = pos;
    }

    void clear_batch() {
        batch.valid = false;
        batch.seq.clear();
        batch.pos.clear();
    }

    // ask==true: does any active hook need a tensor with this name and shape?
    bool wants(const ggml_tensor * t) const {
        if (!batch.valid || !has_active()) return false;
        if (t == nullptr || t->type != GGML_TYPE_F32) return false;
        if (static_cast<int>(t->ne[0]) != n_embd) return false;
        if (static_cast<int>(t->ne[1]) != static_cast<int>(batch.seq.size())) return false;
        const std::string name(t->name);
        for (const ImplantHook & h : hooks) {
            if (!h.active || h.tensor != name) continue;
            for (std::size_t j = 0; j < batch.seq.size(); ++j) {
                if (h.matches(batch.seq[j], batch.pos[j])) return true;
            }
        }
        return false;
    }

    // ask==false: read, probe and/or write back the matching residual rows.
    void handle(ggml_tensor * t) {
        if (t == nullptr || !batch.valid) return;
        const std::string name(t->name);
        const int n_tok = static_cast<int>(t->ne[1]);
        if (n_tok != static_cast<int>(batch.seq.size())) return;

        std::vector<ImplantHook *> hits;
        for (ImplantHook & h : hooks) {
            if (!h.active || h.tensor != name) continue;
            for (int j = 0; j < n_tok; ++j) {
                if (h.matches(batch.seq[j], batch.pos[j])) {
                    hits.push_back(&h);
                    break;
                }
            }
        }
        if (hits.empty()) return;

        const std::size_t n = static_cast<std::size_t>(n_embd) * static_cast<std::size_t>(n_tok);
        std::vector<float> h(n);
        ++tensor_get_calls;
        ggml_backend_tensor_get(t, h.data(), 0, n * sizeof(float));

        bool mutated = false;
        for (ImplantHook * hp : hits) {
            const ImplantHook & im = *hp;
            if (static_cast<int>(im.vector.size()) < n_embd) continue;

            for (int j = 0; j < n_tok; ++j) {
                if (!im.matches(batch.seq[j], batch.pos[j])) continue;
                float * row = h.data() + static_cast<std::size_t>(j) * n_embd;

                if (im.kind == "probe") {
                    double dot = static_cast<double>(im.bias);
                    double n2  = 0.0;
                    for (int i = 0; i < n_embd; ++i) {
                        dot += static_cast<double>(im.vector[i]) * row[i];
                        n2  += static_cast<double>(row[i]) * row[i];
                    }
                    probe_reads.push_back({batch.seq[j], batch.pos[j], name, dot, std::sqrt(n2)});
                    continue;
                }

                if (im.kind == "add") {
                    for (int i = 0; i < n_embd; ++i) {
                        row[i] += im.alpha * im.vector[i];
                    }
                } else if (im.kind == "norm_add") {
                    double n2 = 0.0;
                    for (int i = 0; i < n_embd; ++i) n2 += static_cast<double>(row[i]) * row[i];
                    const float s = im.alpha * static_cast<float>(std::sqrt(n2));
                    for (int i = 0; i < n_embd; ++i) {
                        row[i] += s * im.vector[i];
                    }
                } else if (im.kind == "ablate") {
                    double d = 0.0;
                    for (int i = 0; i < n_embd; ++i) d += static_cast<double>(im.vector[i]) * row[i];
                    const float s = im.beta * static_cast<float>(d);
                    for (int i = 0; i < n_embd; ++i) {
                        row[i] -= s * im.vector[i];
                    }
                } else {
                    continue;
                }
                mutated = true;
            }
        }

        if (mutated) {
            ++tensor_set_calls;
            ggml_backend_tensor_set(t, h.data(), 0, n * sizeof(float));
        }
    }
};

inline bool implant_eval_callback(ggml_tensor * t, bool ask, void * user_data) {
    auto * engine = static_cast<ImplantEngine *>(user_data);
    // Idle fast path: no implant or probe is active.  Return false without
    // touching a tensor so the scheduler keeps the graph batched.
    if (engine == nullptr || !engine->has_active()) return false;
    if (ask) return engine->wants(t);
    engine->handle(t);
    return true;
}
