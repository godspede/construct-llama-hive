// SPDX-License-Identifier: Apache-2.0
// ikv_wht_cli: capture Inkling Qcur/Kcur/Vcur/attn_sink_proj on a needle
// prompt, compare FP32 attention with the WHT-KV4 family, and benchmark the
// WHT-2bit top-k page scanner at 256k (4096 x 64-token pages) and 1M
// (8192 x 128-token pages) with a needle rank check at 10/50/90 percent depth.
//
//   ikv_wht_cli --model M.gguf [--n-ctx 16384] [--out summary.json]
//
// Without --model the scanner benchmark still runs on synthetic sketches, so
// the tool is useful on a CPU-only box.  The GPU is never required for the
// codec path; --synthetic skips the model entirely.
#include "wht_kernels.hpp"

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using json = nlohmann::json;
using Toks = std::vector<llama_token>;

namespace {

constexpr double kSqrtD = 11.313708498984761;  // sqrt(128)

enum class Mode {
    Capture,
    Q4_0,
    WhtKv4,
    WhtKv4Dc,
    TieredSwa,
    Combined,
    SparseTopK,
};

struct Args {
    std::string model;
    std::string out;
    std::string prompt;
    int n_ctx = 16384;
    int n_batch = 2048;
    int threads = 8;
    int ngl = 999;
    int iters = 5;
    int top_k = 8;
    bool synthetic = false;
};

Args A;

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool has_name(const ggml_tensor * t, const char * needle) {
    if (t == nullptr) return false;
    return std::strstr(t->name, needle) != nullptr;
}

std::string tensor_name(const ggml_tensor * t) {
    return t != nullptr ? std::string(t->name) : std::string();
}

void read_f32(ggml_tensor * t, std::vector<float> & out) {
    const std::size_t n = ggml_nelements(t);
    out.resize(n);
    ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
}

void write_f32(ggml_tensor * t, const std::vector<float> & in) {
    const std::size_t n = std::min<std::size_t>(static_cast<std::size_t>(ggml_nelements(t)),
                                                in.size());
    ggml_backend_tensor_set(t, in.data(), 0, n * sizeof(float));
}

constexpr int kCaptureLayer = 5;
bool parse_cb_layer(const char * name, const char * prefix, int * out_il) {
    if (!name) return false;
    const std::size_t n = std::strlen(prefix);
    if (std::strncmp(name, prefix, n) != 0) return false;
    if (name[n] == '\0') { if (out_il) *out_il = 0; return true; }
    if (name[n] == '-' && name[n + 1] >= '0' && name[n + 1] <= '9') {
        if (out_il) *out_il = std::atoi(name + n + 1);
        return true;
    }
    return false;
}
bool parse_sink_layer(const char * name, int * out_il) {
    if (!name || !std::strstr(name, "attn_sink_proj.weight")) return false;
    if (out_il) *out_il = (std::strncmp(name, "blk.", 4) == 0) ? std::atoi(name + 4) : 0;
    return true;
}
bool uses_dc(Mode m) { return m == Mode::WhtKv4Dc || m == Mode::Combined; }

// Which codec a given layer receives under a mode.  A capture run never
// mutates; WHT-KV4 / DC_mean are global-only; the tiered SWA ring is local-only.
enum class Quant { None, Kv4, Kv4Dc, Tiered };
Quant quant_for(Mode m, int il) {
    const bool glob = ikv_wht::is_global_layer(il);
    switch (m) {
        case Mode::WhtKv4:    return glob ? Quant::Kv4 : Quant::None;
        case Mode::WhtKv4Dc:  return glob ? Quant::Kv4Dc : Quant::None;
        case Mode::TieredSwa: return glob ? Quant::None : Quant::Tiered;
        case Mode::Combined:  return glob ? Quant::Kv4Dc : Quant::Tiered;
        default:              return Quant::None;
    }
}

struct Capture {
    Mode mode = Mode::Capture;
    bool have_q = false, have_k = false, have_v = false, have_sink = false, have_mu = false;
    int q_heads = 0, kv_heads = 0, n_tokens = 0;
    int cur_q_layer = -1, cur_q_heads = 0, cur_n_tokens = 0, cur_mu_layer = -1;
    std::vector<float> q, k, v, sink, cur_q, mu;
    long mutated_k = 0, mutated_v = 0;
    int sink_updates = 0;
};

void gate_dc_mean(std::vector<float> & mu, const std::vector<float> & mean_sq, int n_head) {
    for (int h = 0; h < n_head; ++h) {
        float mu_sq = 0.0f;
        for (int d = 0; d < ikv_wht::D; ++d) {
            const float value = mu[static_cast<std::size_t>(h) * ikv_wht::D + d];
            mu_sq += value * value;
        }
        const float energy = mean_sq[static_cast<std::size_t>(h)];
        if (energy <= 0.0f || mu_sq < 0.04f * energy) {
            std::fill(mu.begin() + static_cast<std::size_t>(h) * ikv_wht::D,
                      mu.begin() + static_cast<std::size_t>(h + 1) * ikv_wht::D, 0.0f);
        } else {
            const float shrink = 1.0f - 0.02f * energy / mu_sq;
            for (int d = 0; d < ikv_wht::D; ++d) mu[static_cast<std::size_t>(h) * ikv_wht::D + d] *= shrink;
        }
    }
}

bool capture_wants(ggml_tensor * t, bool ask, void * user_data) {
    auto * cap = static_cast<Capture *>(user_data);
    if (!cap) return !ask;
    if (cap->mode == Mode::Capture && cap->have_q && cap->have_k && cap->have_v && cap->have_sink) return !ask;
    if (ask) {
        if (!t || t->type != GGML_TYPE_F32) return false;
        int il = -1;
        if (parse_cb_layer(t->name, "Qcur", &il)) return cap->mode == Mode::Capture && il == kCaptureLayer;
        if (parse_cb_layer(t->name, "Kcur", &il) || parse_cb_layer(t->name, "Vcur", &il)) {
            if (cap->mode == Mode::Capture) return il == kCaptureLayer;
            // Only touch the layers this mode actually quantises: WHT-KV4 and
            // DC_mean stay on Global-NoPE layers, the tiered ring on local SWA.
            return quant_for(cap->mode, il) != Quant::None;
        }
        if (t->op == GGML_OP_MUL_MAT && t->src[0] && parse_sink_layer(t->src[0]->name, &il))
            return cap->mode == Mode::Capture && il == kCaptureLayer;
        return false;
    }
    return true;
}

void mutate_keys(Capture & cap, std::vector<float> & buf, int n_tok, int n_head, int il) {
    if (buf.empty() || n_tok <= 0 || n_head <= 0 || cap.mode == Mode::Capture) return;
    const Quant quant = quant_for(cap.mode, il);
    if (quant == Quant::None) return;
    cap.have_mu = false; cap.cur_mu_layer = -1;

    // mu_h is the steady-state mean: the first ANCHOR_TOKENS tokens are outliers
    // and are both excluded from the mean and left unquantised.
    const int anchor = std::min(ikv_wht::ANCHOR_TOKENS, n_tok);
    if (quant == Quant::Kv4Dc && n_tok > anchor) {
        cap.mu.assign(static_cast<std::size_t>(n_head) * ikv_wht::D, 0.0f);
        std::vector<float> mean_sq(static_cast<std::size_t>(n_head), 0.0f);
        const float denom = static_cast<float>(n_tok - anchor);
        for (int h = 0; h < n_head; ++h) {
            for (int t = anchor; t < n_tok; ++t) {
                const float * s = buf.data() + (static_cast<std::size_t>(t) * n_head + h) * ikv_wht::D;
                for (int d = 0; d < ikv_wht::D; ++d) {
                    cap.mu[static_cast<std::size_t>(h) * ikv_wht::D + d] += s[d];
                    mean_sq[static_cast<std::size_t>(h)] += s[d] * s[d];
                }
            }
            for (int d = 0; d < ikv_wht::D; ++d) cap.mu[static_cast<std::size_t>(h) * ikv_wht::D + d] /= denom;
        }
        for (float & value : mean_sq) value /= denom;
        gate_dc_mean(cap.mu, mean_sq, n_head);
        cap.have_mu = true; cap.cur_mu_layer = il;
    }

    for (int h = 0; h < n_head; ++h) {
        float signs[ikv_wht::D]; ikv_wht::rademacher_signs(h, signs);
        const float * mu = cap.have_mu ? cap.mu.data() + static_cast<std::size_t>(h) * ikv_wht::D : nullptr;
        for (int t = 0; t < n_tok; ++t) {
            float * vec = buf.data() + (static_cast<std::size_t>(t) * n_head + h) * ikv_wht::D;
            if (t < anchor) continue;  // exact FP16 anchor, never re-encoded
            float work[ikv_wht::D]; std::memcpy(work, vec, sizeof work);
            if (mu) for (int d = 0; d < ikv_wht::D; ++d) work[d] -= mu[d];
            const bool outer_swa = quant == Quant::Tiered &&
                                   (t >= std::max(0, n_tok - ikv_wht::SWA_WINDOW)) && (t < n_tok - ikv_wht::SWA_INNER);
            const bool four = !outer_swa;
            if (four) { std::uint8_t b[ikv_wht::BYTES_WHT_KV4]; ikv_wht::encode4(work, signs, b); ikv_wht::decode4(b, signs, work); }
            else      { std::uint8_t b[ikv_wht::BYTES_WHT_K2V2]; ikv_wht::encode2(work, signs, b); ikv_wht::decode2(b, signs, work); }
            if (mu) for (int d = 0; d < ikv_wht::D; ++d) work[d] += mu[d];
            std::memcpy(vec, work, sizeof work);
        }
    }
    cap.mutated_k += static_cast<long>(n_tok) * n_head;
}

void mutate_values(Capture & cap, std::vector<float> & buf, int n_tok, int n_head, int il) {
    if (buf.empty() || n_tok <= 0 || n_head <= 0 || cap.mode == Mode::Capture) return;
    const Quant quant = quant_for(cap.mode, il);
    if (quant == Quant::None) return;
    for (int h = 0; h < n_head; ++h) {
        float signs[ikv_wht::D]; ikv_wht::rademacher_signs(h, signs);
        for (int t = 0; t < n_tok; ++t) {
            float * vec = buf.data() + (static_cast<std::size_t>(t) * n_head + h) * ikv_wht::D;
            const bool outer_swa = quant == Quant::Tiered &&
                                   (t >= std::max(0, n_tok - ikv_wht::SWA_WINDOW)) && (t < n_tok - ikv_wht::SWA_INNER);
            const bool four = !outer_swa;
            if (four) { std::uint8_t b[ikv_wht::BYTES_WHT_KV4]; ikv_wht::encode4(vec, signs, b); ikv_wht::decode4(b, signs, vec); }
            else      { std::uint8_t b[ikv_wht::BYTES_WHT_K2V2]; ikv_wht::encode2(vec, signs, b); ikv_wht::decode2(b, signs, vec); }
        }
    }
    cap.mutated_v += static_cast<long>(n_tok) * n_head;
}

void capture_handle(Capture & cap, ggml_tensor * t) {
    if (!t || t->type != GGML_TYPE_F32) return;
    int il = -1;
    if (parse_cb_layer(t->name, "Qcur", &il) && t->ne[0] == ikv_wht::D) {
        read_f32(t, cap.cur_q); cap.cur_q_layer = il;
        cap.cur_q_heads = static_cast<int>(t->ne[1]); cap.cur_n_tokens = static_cast<int>(t->ne[2]);
        if (il == kCaptureLayer && !cap.have_q) {
            cap.q = cap.cur_q; cap.q_heads = cap.cur_q_heads;
            cap.kv_heads = cap.q_heads / ikv_wht::GQA; cap.n_tokens = cap.cur_n_tokens; cap.have_q = true;
        }
        return;
    }
    if (parse_cb_layer(t->name, "Kcur", &il) && t->ne[0] == ikv_wht::D) {
        std::vector<float> buf; read_f32(t, buf);
        if (il == kCaptureLayer && !cap.have_k) {
            cap.k = buf; cap.kv_heads = static_cast<int>(t->ne[1]); cap.n_tokens = static_cast<int>(t->ne[2]); cap.have_k = true;
        }
        mutate_keys(cap, buf, static_cast<int>(t->ne[2]), static_cast<int>(t->ne[1]), il);
        if (cap.mode != Mode::Capture) write_f32(t, buf);
        return;
    }
    if (parse_cb_layer(t->name, "Vcur", &il) && t->ne[0] == ikv_wht::D) {
        std::vector<float> buf; read_f32(t, buf);
        if (il == kCaptureLayer && !cap.have_v) { cap.v = buf; cap.have_v = true; }
        mutate_values(cap, buf, static_cast<int>(t->ne[2]), static_cast<int>(t->ne[1]), il);
        if (cap.mode != Mode::Capture) write_f32(t, buf);
        return;
    }
    if (t->op == GGML_OP_MUL_MAT && t->src[0] && parse_sink_layer(t->src[0]->name, &il)) {
        std::vector<float> sink; read_f32(t, sink);
        const int n_head = static_cast<int>(t->ne[0]), n_tok = static_cast<int>(t->ne[1]);
        if (il == kCaptureLayer && !cap.have_sink) { cap.sink = sink; cap.have_sink = true; }
        if (uses_dc(cap.mode) && cap.have_mu && cap.cur_q_layer == il && cap.cur_mu_layer == il &&
            n_head == cap.cur_q_heads && n_tok == cap.cur_n_tokens) {
            for (int i = 0; i < n_tok; ++i) {
                for (int j = 0; j < n_head; ++j) {
                    const int h = j / ikv_wht::GQA;
                    const float * qh = cap.cur_q.data() + (static_cast<std::size_t>(i) * n_head + j) * ikv_wht::D;
                    const float * mh = cap.mu.data() + static_cast<std::size_t>(h) * ikv_wht::D;
                    double dot = 0.0;
                    for (int d = 0; d < ikv_wht::D; ++d) dot += static_cast<double>(qh[d]) * mh[d];
                    sink[static_cast<std::size_t>(i) * n_head + j] -= static_cast<float>(dot / kSqrtD);
                }
            }
            write_f32(t, sink); ++cap.sink_updates;
        }
    }
}

bool capture_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * cap = static_cast<Capture *>(user_data);
    if (!cap) return !ask;
    if (ask) return capture_wants(t, ask, user_data);
    capture_handle(*cap, t);
    return true;
}

void quantize_state_rows(std::uint8_t * data, std::size_t size, Mode mode, int q_pos) {
    std::uint8_t * p = data;
    std::uint8_t * end = data + size;
    auto take_u32 = [&]() -> std::uint32_t {
        if (p + sizeof(std::uint32_t) > end) throw std::runtime_error("truncated KV state");
        std::uint32_t v; std::memcpy(&v, p, sizeof v); p += sizeof v; return v;
    };
    auto take_i32 = [&]() -> std::int32_t {
        if (p + sizeof(std::int32_t) > end) throw std::runtime_error("truncated KV state");
        std::int32_t v; std::memcpy(&v, p, sizeof v); p += sizeof v; return v;
    };
    auto take_u64 = [&]() -> std::uint64_t {
        if (p + sizeof(std::uint64_t) > end) throw std::runtime_error("truncated KV state");
        std::uint64_t v; std::memcpy(&v, p, sizeof v); p += sizeof v; return v;
    };
    const std::uint32_t magic = take_u32();
    if (magic != 0xaf143cd8u) throw std::runtime_error("unexpected sequence state magic");
    (void)take_i32(); // seq_id
    auto quant_row = [](std::uint8_t * row, int head, bool four, const float * mu) {
        row += head * ikv_wht::D * sizeof(std::uint16_t);
        float x[ikv_wht::D];
        for (int d = 0; d < ikv_wht::D; ++d) {
            std::uint16_t h; std::memcpy(&h, row + 2 * d, sizeof h);
            x[d] = ikv_wht::f16_to_f32(h) - (mu ? mu[d] : 0.0f);
        }
        float signs[ikv_wht::D]; ikv_wht::rademacher_signs(head, signs);
        if (four) { std::uint8_t b[ikv_wht::BYTES_WHT_KV4]; ikv_wht::encode4(x, signs, b); ikv_wht::decode4(b, signs, x); }
        else { std::uint8_t b[ikv_wht::BYTES_WHT_K2V2]; ikv_wht::encode2(x, signs, b); ikv_wht::decode2(b, signs, x); }
        for (int d = 0; d < ikv_wht::D; ++d) {
            const std::uint16_t h = ikv_wht::f32_to_f16(x[d] + (mu ? mu[d] : 0.0f));
            std::memcpy(row + 2 * d, &h, sizeof h);
        }
    };
    for (int block = 0; block < 2; ++block) {
        const std::uint32_t n_stream = take_u32();
        for (std::uint32_t stream = 0; stream < n_stream; ++stream) {
            const std::uint32_t cells = take_u32();
            std::vector<std::int32_t> pos(cells);
            for (std::uint32_t c = 0; c < cells; ++c) {
                pos[c] = take_i32();
                const std::uint32_t n_seq = take_u32();
                for (std::uint32_t s = 0; s < n_seq; ++s) (void)take_i32();
            }
            if (cells == 0) continue;
            const std::uint32_t v_trans = take_u32();
            const std::uint32_t n_layer = take_u32();
            (void)take_u32(); (void)take_u32();
            if (v_trans != 0) throw std::runtime_error("unexpected transposed KV state");
            const bool global = block == 0;
            const bool do_global = global && (mode == Mode::WhtKv4 || mode == Mode::WhtKv4Dc || mode == Mode::Combined);
            const bool do_swa = !global && (mode == Mode::TieredSwa || mode == Mode::Combined);
            for (std::uint32_t l = 0; l < n_layer; ++l) {
                (void)take_i32(); const std::uint64_t row_bytes = take_u64();
                if (row_bytes != 2048 || p + cells * row_bytes > end) throw std::runtime_error("unexpected KV row size");
                std::vector<float> mu(static_cast<std::size_t>(ikv_wht::H_KV) * ikv_wht::D, 0.0f);
                const bool coda_slot = global && (l % 4) == 3;
                if (do_global && mode != Mode::WhtKv4 && !coda_slot) {
                    std::uint32_t count = 0;
                    std::vector<float> mean_sq(static_cast<std::size_t>(ikv_wht::H_KV), 0.0f);
                    for (std::uint32_t c = 0; c < cells; ++c) if (pos[c] >= ikv_wht::ANCHOR_TOKENS) {
                        ++count; for (int h = 0; h < ikv_wht::H_KV; ++h) for (int d = 0; d < ikv_wht::D; ++d) { std::uint16_t v; std::memcpy(&v, p + c * row_bytes + 2 * (h * ikv_wht::D + d), 2); mu[h * ikv_wht::D + d] += ikv_wht::f16_to_f32(v); }
                        for (int h = 0; h < ikv_wht::H_KV; ++h) for (int d = 0; d < ikv_wht::D; ++d) { std::uint16_t v; std::memcpy(&v, p + c * row_bytes + 2 * (h * ikv_wht::D + d), 2); const float x = ikv_wht::f16_to_f32(v); mean_sq[h] += x * x; }
                    }
                    if (count) { for (float & x : mu) x /= static_cast<float>(count); for (float & x : mean_sq) x /= static_cast<float>(count); gate_dc_mean(mu, mean_sq, ikv_wht::H_KV); }
                }
                for (std::uint32_t c = 0; c < cells; ++c) {
                    const bool eligible = do_global ? pos[c] >= ikv_wht::ANCHOR_TOKENS :
                        (do_swa && pos[c] >= q_pos - ikv_wht::SWA_WINDOW);
                    if (eligible) for (int h = 0; h < ikv_wht::H_KV; ++h)
                        quant_row(p + c * row_bytes, h, do_global || pos[c] >= q_pos - ikv_wht::SWA_INNER,
                                  do_global && mode != Mode::WhtKv4 && !coda_slot ? mu.data() + h * ikv_wht::D : nullptr);
                }
                p += cells * row_bytes;
            }
            for (std::uint32_t l = 0; l < n_layer; ++l) {
                (void)take_i32(); const std::uint64_t row_bytes = take_u64();
                if (row_bytes != 2048 || p + cells * row_bytes > end) throw std::runtime_error("unexpected KV row size");
                for (std::uint32_t c = 0; c < cells; ++c) {
                    const bool eligible = do_global ? pos[c] >= ikv_wht::ANCHOR_TOKENS :
                        (do_swa && pos[c] >= q_pos - ikv_wht::SWA_WINDOW);
                    if (eligible) for (int h = 0; h < ikv_wht::H_KV; ++h)
                        quant_row(p + c * row_bytes, h, do_global || pos[c] >= q_pos - ikv_wht::SWA_INNER, nullptr);
                }
                p += cells * row_bytes;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// attention comparison on the captured first layer
// ---------------------------------------------------------------------------
struct AttStats {
    bool valid = false;
    double cosine = 0.0;
    double mse = 0.0;
    double sink_fold_equiv_max_err = 0.0;
    int count = 0;
};

// mode == Mode::Capture means the FP32 reference.  The captured tensors come
// from a Global-NoPE layer, so the mode is evaluated at that layer's codec.
AttStats attention_stats(const Capture & cap, Mode mode) {
    AttStats st;
    if (!cap.have_q || !cap.have_k || !cap.have_v) return st;
    const int hq = cap.q_heads;
    const int hk = cap.kv_heads;
    const int total_t = cap.n_tokens;
    if (hq <= 0 || hk <= 0 || total_t <= 0) return st;
    const int t_use = total_t;
    const int anchor = std::min(ikv_wht::ANCHOR_TOKENS, t_use);

    const Quant quant = (mode == Mode::Q4_0) ? Quant::None : quant_for(mode, kCaptureLayer);
    const bool reference = (mode == Mode::Capture);
    const bool q4 = (mode == Mode::Q4_0);
    const bool dc = (quant == Quant::Kv4Dc);
    const bool tiered = (quant == Quant::Tiered);

    // mu over the steady-state tokens only; the first ANCHOR_TOKENS are outliers.
    std::vector<float> mu(static_cast<std::size_t>(hk) * ikv_wht::D, 0.0f);
    std::vector<float> mean_sq(static_cast<std::size_t>(hk), 0.0f);
    if (dc && t_use > anchor) {
        const float denom = static_cast<float>(t_use - anchor);
        for (int h = 0; h < hk; ++h) {
            for (int t = anchor; t < t_use; ++t) {
                const float * src = cap.k.data() + (static_cast<std::size_t>(t) * hk + h) * ikv_wht::D;
                for (int d = 0; d < ikv_wht::D; ++d) {
                    mu[static_cast<std::size_t>(h) * ikv_wht::D + d] += src[d];
                    mean_sq[static_cast<std::size_t>(h)] += src[d] * src[d];
                }
            }
            for (int d = 0; d < ikv_wht::D; ++d) {
                mu[static_cast<std::size_t>(h) * ikv_wht::D + d] /= denom;
            }
            mean_sq[static_cast<std::size_t>(h)] /= denom;
        }
        gate_dc_mean(mu, mean_sq, hk);
    }

    std::vector<float> ka(static_cast<std::size_t>(hk) * t_use * ikv_wht::D, 0.0f);
    std::vector<float> va(static_cast<std::size_t>(hk) * t_use * ikv_wht::D, 0.0f);
    for (int h = 0; h < hk; ++h) {
        float signs[ikv_wht::D];
        ikv_wht::rademacher_signs(h, signs);
        const float * mh = mu.data() + static_cast<std::size_t>(h) * ikv_wht::D;
        for (int t = 0; t < t_use; ++t) {
            const float * src_k = cap.k.data() + (static_cast<std::size_t>(t) * hk + h) * ikv_wht::D;
            const float * src_v = cap.v.data() + (static_cast<std::size_t>(t) * hk + h) * ikv_wht::D;
            float * dst_k = ka.data() + (static_cast<std::size_t>(t) * hk + h) * ikv_wht::D;
            float * dst_v = va.data() + (static_cast<std::size_t>(t) * hk + h) * ikv_wht::D;
            if (reference) {
                std::memcpy(dst_k, src_k, ikv_wht::D * sizeof(float));
                std::memcpy(dst_v, src_v, ikv_wht::D * sizeof(float));
                continue;
            }
            if (q4) {
                std::uint8_t blob_k[ikv_wht::BYTES_Q4_0];
                std::uint8_t blob_v[ikv_wht::BYTES_Q4_0];
                ikv_wht::q4_0_encode(src_k, blob_k);
                ikv_wht::q4_0_decode(blob_k, dst_k);
                ikv_wht::q4_0_encode(src_v, blob_v);
                ikv_wht::q4_0_decode(blob_v, dst_v);
                continue;
            }
            // Keys: exact anchor, then the mode's codec.  DC stores centered
            // keys (k - mu) so the sink fold can be checked algebraically.
            float work[ikv_wht::D];
            std::memcpy(work, src_k, sizeof work);
            if (t < anchor) {
                if (dc) for (int d = 0; d < ikv_wht::D; ++d) dst_k[d] = work[d] - mh[d];
                else    std::memcpy(dst_k, work, sizeof work);
            } else {
                if (dc) for (int d = 0; d < ikv_wht::D; ++d) work[d] -= mh[d];
                const bool outer_swa = tiered &&
                                       (t >= std::max(0, total_t - ikv_wht::SWA_WINDOW)) &&
                                       (t < total_t - ikv_wht::SWA_INNER);
                if (!outer_swa) {
                    std::uint8_t blob[ikv_wht::BYTES_WHT_KV4];
                    ikv_wht::encode4(work, signs, blob);
                    ikv_wht::decode4(blob, signs, dst_k);
                } else {
                    std::uint8_t blob[ikv_wht::BYTES_WHT_K2V2];
                    ikv_wht::encode2(work, signs, blob);
                    ikv_wht::decode2(blob, signs, dst_k);
                }
            }
            // Values: no DC, encoded for every token.
            const bool outer_swa_v = tiered &&
                                     (t >= std::max(0, total_t - ikv_wht::SWA_WINDOW)) &&
                                     (t < total_t - ikv_wht::SWA_INNER);
            if (!outer_swa_v) {
                std::uint8_t blob[ikv_wht::BYTES_WHT_KV4];
                ikv_wht::encode4(src_v, signs, blob);
                ikv_wht::decode4(blob, signs, dst_v);
            } else {
                std::uint8_t blob[ikv_wht::BYTES_WHT_K2V2];
                ikv_wht::encode2(src_v, signs, blob);
                ikv_wht::decode2(blob, signs, dst_v);
            }
        }
    }

    std::vector<double> pl(static_cast<std::size_t>(t_use) + 1);
    std::vector<double> pal(static_cast<std::size_t>(t_use) + 1);
    std::vector<double> p(static_cast<std::size_t>(t_use) + 1);
    std::vector<double> pa(static_cast<std::size_t>(t_use) + 1);
    double sum_cos = 0.0;
    double sum_mse = 0.0;
    double fold_err = 0.0;
    int count = 0;
    for (int tq = std::max(0, t_use - 64); tq < t_use; ++tq) {
        for (int j = 0; j < hq; ++j) {
            const int h = j / ikv_wht::GQA;
            if (h >= hk) continue;
            const float * qv = cap.q.data() + (static_cast<std::size_t>(tq) * hq + j) * ikv_wht::D;
            const float sink_v = cap.have_sink
                ? cap.sink[static_cast<std::size_t>(tq) * hq + j]
                : 0.0f;
            double sink_fold = 0.0;
            if (dc) {
                const float * mh = mu.data() + static_cast<std::size_t>(h) * ikv_wht::D;
                for (int d = 0; d < ikv_wht::D; ++d) sink_fold += static_cast<double>(qv[d]) * mh[d];
                sink_fold /= kSqrtD;
            }
            const int tk_min = tiered ? std::max(0, tq - ikv_wht::SWA_WINDOW + 1) : 0;
            double max_p = -std::numeric_limits<double>::infinity();
            double max_pa = -std::numeric_limits<double>::infinity();
            for (int tk = tk_min; tk <= tq; ++tk) {
                const float * ke = cap.k.data() + (static_cast<std::size_t>(tk) * hk + h) * ikv_wht::D;
                const float * kq = ka.data() + (static_cast<std::size_t>(tk) * hk + h) * ikv_wht::D;
                double se = 0.0;
                double sa = 0.0;
                for (int d = 0; d < ikv_wht::D; ++d) {
                    se += static_cast<double>(qv[d]) * ke[d];
                    sa += static_cast<double>(qv[d]) * kq[d];
                }
                pl[static_cast<std::size_t>(tk)] = se / kSqrtD;
                pal[static_cast<std::size_t>(tk)] = sa / kSqrtD;
                max_p = std::max(max_p, pl[static_cast<std::size_t>(tk)]);
                max_pa = std::max(max_pa, pal[static_cast<std::size_t>(tk)]);
            }
            pl[static_cast<std::size_t>(tq + 1)] = sink_v;
            pal[static_cast<std::size_t>(tq + 1)] = static_cast<double>(sink_v) - sink_fold;
            max_p = std::max(max_p, pl[static_cast<std::size_t>(tq + 1)]);
            max_pa = std::max(max_pa, pal[static_cast<std::size_t>(tq + 1)]);

            double z = 0.0;
            double za = 0.0;
            for (int tk = tk_min; tk <= tq; ++tk) {
                p[static_cast<std::size_t>(tk)] = std::exp(pl[static_cast<std::size_t>(tk)] - max_p);
                pa[static_cast<std::size_t>(tk)] = std::exp(pal[static_cast<std::size_t>(tk)] - max_pa);
                z += p[static_cast<std::size_t>(tk)];
                za += pa[static_cast<std::size_t>(tk)];
            }
            p[static_cast<std::size_t>(tq + 1)] = std::exp(pl[static_cast<std::size_t>(tq + 1)] - max_p);
            pa[static_cast<std::size_t>(tq + 1)] = std::exp(pal[static_cast<std::size_t>(tq + 1)] - max_pa);
            z += p[static_cast<std::size_t>(tq + 1)];
            za += pa[static_cast<std::size_t>(tq + 1)];

            // Algebra check: folded centered keys + folded sink vs. the same
            // keys with mu added back and the original sink.  Both vectors
            // differ by the constant sink_fold, so the weights must agree.
            if (dc) {
                double max_u = sink_v;
                for (int tk = tk_min; tk <= tq; ++tk) {
                    max_u = std::max(max_u, pal[static_cast<std::size_t>(tk)] + sink_fold);
                }
                double zu = std::exp(sink_v - max_u);
                for (int tk = tk_min; tk <= tq; ++tk) {
                    zu += std::exp(pal[static_cast<std::size_t>(tk)] + sink_fold - max_u);
                }
                for (int tk = tk_min; tk <= tq + 1; ++tk) {
                    const double wf = pa[static_cast<std::size_t>(tk)] / za;
                    const double raw = (tk == tq + 1) ? static_cast<double>(sink_v)
                                                     : pal[static_cast<std::size_t>(tk)] + sink_fold;
                    const double wu = std::exp(raw - max_u) / zu;
                    fold_err = std::max(fold_err, std::fabs(wf - wu));
                }
            }

            double dot = 0.0;
            double ne = 0.0;
            double na = 0.0;
            double mse = 0.0;
            for (int d = 0; d < ikv_wht::D; ++d) {
                double oe = 0.0;
                double oa = 0.0;
                for (int tk = tk_min; tk <= tq; ++tk) {
                    const float * ve = cap.v.data() + (static_cast<std::size_t>(tk) * hk + h) * ikv_wht::D;
                    const float * vq = va.data() + (static_cast<std::size_t>(tk) * hk + h) * ikv_wht::D;
                    oe += (p[static_cast<std::size_t>(tk)] / z) * ve[d];
                    oa += (pa[static_cast<std::size_t>(tk)] / za) * vq[d];
                }
                dot += oe * oa;
                ne += oe * oe;
                na += oa * oa;
                mse += (oe - oa) * (oe - oa);
            }
            const double denom = std::sqrt(ne * na);
            if (denom > 1e-18) {
                sum_cos += dot / denom;
                sum_mse += mse / ikv_wht::D;
                ++count;
            }
        }
    }
    if (count > 0) {
        st.valid = true;
        st.cosine = sum_cos / count;
        st.mse = sum_mse / count;
        st.count = count;
        st.sink_fold_equiv_max_err = fold_err;
    }
    return st;
}

// ---------------------------------------------------------------------------
// model execution
// ---------------------------------------------------------------------------
struct RunResult {
    bool ok = false;
    std::vector<float> logits;
    Capture cap;
};

Toks tokenize(const llama_vocab * vocab, const std::string & text) {
    Toks toks(text.size() + 32);
    int n = llama_tokenize(vocab, text.c_str(), static_cast<int>(text.size()),
                           toks.data(), static_cast<int>(toks.size()), true, true);
    if (n < 0) {
        toks.resize(static_cast<std::size_t>(-n));
        n = llama_tokenize(vocab, text.c_str(), static_cast<int>(text.size()),
                           toks.data(), static_cast<int>(toks.size()), true, true);
    }
    if (n < 0) throw std::runtime_error("tokenize failed");
    toks.resize(static_cast<std::size_t>(n));
    return toks;
}

RunResult run_model(llama_model * model,
                    const Toks & toks,
                    ggml_type type_k,
                    ggml_type type_v,
                    Mode mode) {
    RunResult rr;
    Capture cap;
    cap.mode = mode;

    llama_context_params cp = llama_context_default_params();
    int n_ctx = A.n_ctx;
    n_ctx = ((n_ctx + 255) / 256) * 256;
    cp.n_ctx = n_ctx;
    cp.n_batch = A.n_batch;
    cp.n_ubatch = A.n_batch;
    cp.n_seq_max = 1;
    cp.n_threads = A.threads;
    cp.n_threads_batch = A.threads;
    cp.swa_full = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = type_k;
    cp.type_v = type_v;
    cp.kv_unified = true;
    if (mode == Mode::Capture) { cp.cb_eval = capture_cb; cp.cb_eval_user_data = &cap; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        return rr;
    }

    const int n = static_cast<int>(toks.size());
    auto decode_range = [&](int begin, int count, bool last) -> bool {
        if (count <= 0) return true;
        const int m = count;
        llama_batch b = llama_batch_init(m, 0, 1);
        for (int i = 0; i < m; ++i) {
            const int pos = begin + i;
            b.token[i] = toks[static_cast<std::size_t>(pos)];
            b.pos[i] = pos;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (last && i == m - 1) ? 1 : 0;
        }
        b.n_tokens = m;
        const int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        if (rc != 0) {
            return false;
        }
        if (last) {
            const float * l = llama_get_logits_ith(ctx, m - 1);
            if (l != nullptr) rr.logits.assign(l, l + llama_vocab_n_tokens(llama_model_get_vocab(model)));
        }
        return true;
    };
    const int prefix = n - 1;
    for (int off = 0; off < prefix; ) {
        const int m = std::min(std::max(1, A.n_batch), prefix - off);
        if (!decode_range(off, m, false)) { llama_free(ctx); return rr; }
        off += m;
    }
    if (mode == Mode::WhtKv4 || mode == Mode::WhtKv4Dc || mode == Mode::TieredSwa || mode == Mode::Combined) {
        const std::size_t sz = llama_state_seq_get_size(ctx, 0);
        std::vector<std::uint8_t> state(sz);
        const std::size_t got = llama_state_seq_get_data(ctx, state.data(), state.size(), 0);
        if (got != sz) { llama_free(ctx); return rr; }
        quantize_state_rows(state.data(), got, mode, n - 1);
        if (llama_state_seq_set_data(ctx, state.data(), got, 0) != got) { llama_free(ctx); return rr; }
    }
    if (!decode_range(n - 1, 1, true)) {
        llama_free(ctx);
        return rr;
    }
    rr.cap = std::move(cap);
    rr.ok = true;
    llama_free(ctx);
    return rr;
}

std::vector<double> log_softmax(const std::vector<float> & l) {
    if (l.empty()) return {};
    double m = -std::numeric_limits<double>::infinity();
    for (float x : l) m = std::max(m, static_cast<double>(x));
    double s = 0.0;
    for (float x : l) s += std::exp(static_cast<double>(x) - m);
    const double ls = m + std::log(s);
    std::vector<double> r(l.size());
    for (std::size_t i = 0; i < l.size(); ++i) r[i] = static_cast<double>(l[i]) - ls;
    return r;
}

double kl_div(const std::vector<float> & p, const std::vector<float> & q) {
    const std::size_t n = std::min(p.size(), q.size());
    if (n == 0) return 0.0;
    const auto lp = log_softmax(p);
    const auto lq = log_softmax(q);
    double kl = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        kl += std::exp(lp[i]) * (lp[i] - lq[i]);
    }
    return std::max(0.0, kl);
}

// ---------------------------------------------------------------------------
// page-scan benchmark
// ---------------------------------------------------------------------------
void fill_random_sketches(std::vector<std::uint8_t> & sketch,
                          int n_pages,
                          int page_tokens,
                          std::uint64_t seed) {
    const std::size_t stride = static_cast<std::size_t>(ikv_wht::H_KV) * page_tokens *
                               ikv_wht::BYTES_WHT_K2V2;
    sketch.resize(static_cast<std::size_t>(n_pages) * stride);
    std::mt19937_64 rng(seed);
    for (int p = 0; p < n_pages; ++p) {
        for (int h = 0; h < ikv_wht::H_KV; ++h) {
            for (int t = 0; t < page_tokens; ++t) {
                std::uint8_t * blob = sketch.data() + static_cast<std::size_t>(p) * stride +
                                      (static_cast<std::size_t>(h) * page_tokens + t) *
                                          ikv_wht::BYTES_WHT_K2V2;
                for (int i = 0; i < 32; ++i) blob[2 + i] = static_cast<std::uint8_t>(rng() & 0xFFu);
                ikv_wht::put_f16(blob, 0.05f);
            }
        }
    }
}

void inject_needle(std::vector<std::uint8_t> & sketch,
                   int page,
                   int page_tokens,
                   const std::vector<float> & q) {
    const std::size_t stride = static_cast<std::size_t>(ikv_wht::H_KV) * page_tokens *
                               ikv_wht::BYTES_WHT_K2V2;
    for (int h = 0; h < ikv_wht::H_KV; ++h) {
        std::uint8_t blob[ikv_wht::BYTES_WHT_K2V2];
        ikv_wht::pack_page_token(q.data() + static_cast<std::size_t>(h) * ikv_wht::GQA * ikv_wht::D,
                                 h, blob);
        for (int t = 0; t < page_tokens; ++t) {
            std::uint8_t * dst = sketch.data() + static_cast<std::size_t>(page) * stride +
                                 (static_cast<std::size_t>(h) * page_tokens + t) *
                                     ikv_wht::BYTES_WHT_K2V2;
            std::memcpy(dst, blob, ikv_wht::BYTES_WHT_K2V2);
        }
    }
}

void rotate_query_for_scan(const std::vector<float> & q, std::vector<float> & q_rot) {
    q_rot.resize(q.size());
    for (int h = 0; h < ikv_wht::H_KV; ++h) {
        float signs[ikv_wht::D];
        ikv_wht::rademacher_signs(h, signs);
        for (int j = 0; j < ikv_wht::GQA; ++j) {
            const float * src = q.data() + static_cast<std::size_t>(h * ikv_wht::GQA + j) * ikv_wht::D;
            float * dst = q_rot.data() + static_cast<std::size_t>(h * ikv_wht::GQA + j) * ikv_wht::D;
            ikv_wht::wht128_into(src, signs, dst);
        }
    }
}

json scan_one(int n_pages_requested,
              int page_tokens,
              const std::vector<float> & q,
              bool force_cpu) {
    json out;
    out["pages_requested"] = n_pages_requested;
    out["page_tokens"] = page_tokens;
    bool scale_cpu = force_cpu;
#ifndef IKV_WHT_WITH_CUDA
    scale_cpu = true;
#endif
    const int n_pages = scale_cpu ? std::min(n_pages_requested, 512) : n_pages_requested;
    out["pages"] = n_pages;
    out["cpu_scaled"] = scale_cpu && n_pages != n_pages_requested;

    std::vector<std::uint8_t> sketch;
    fill_random_sketches(sketch, n_pages, page_tokens, 0xE56ull + static_cast<std::uint64_t>(n_pages));
    std::vector<float> scores(static_cast<std::size_t>(n_pages), 0.0f);
    std::vector<float> q_rot;
    rotate_query_for_scan(q, q_rot);

    double ms = 0.0;
    bool cuda = false;
#ifdef IKV_WHT_WITH_CUDA
    if (!scale_cpu) {
        const int rc = ikv_wht_scan_pages_cuda(sketch.data(), q_rot.data(), n_pages, page_tokens,
                                               A.iters, scores.data(), &ms);
        cuda = rc == 0;
    }
#endif
    if (!cuda) {
        const auto t0 = std::chrono::steady_clock::now();
        ikv_wht::page_scores_cpu(sketch.data(), q.data(), n_pages, page_tokens, scores.data());
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    out["cuda"] = cuda;
    out["ms"] = ms;

    const int newest_pages = (ikv_wht::SWA_WINDOW + page_tokens - 1) / page_tokens;
    const std::vector<int> selected = ikv_wht::select_pages(
        scores.data(), n_pages, std::vector<int>{0, 1}, newest_pages, A.top_k);
    out["selected_pages"] = selected.size();

    json ranks = json::object();
    const std::size_t stride = static_cast<std::size_t>(ikv_wht::H_KV) * page_tokens *
                               ikv_wht::BYTES_WHT_K2V2;
    for (double depth : {0.1, 0.5, 0.9}) {
        const int page = std::min(n_pages - 1, static_cast<int>(n_pages * depth));
        std::vector<std::uint8_t> page_backup(static_cast<std::size_t>(page_tokens) *
                                              ikv_wht::H_KV * ikv_wht::BYTES_WHT_K2V2);
        std::memcpy(page_backup.data(), sketch.data() + static_cast<std::size_t>(page) * stride,
                    page_backup.size());
        inject_needle(sketch, page, page_tokens, q);
        std::vector<float> needle_scores(static_cast<std::size_t>(n_pages), 0.0f);
        bool ok = false;
#ifdef IKV_WHT_WITH_CUDA
        if (!scale_cpu) {
            double dummy = 0.0;
            ok = ikv_wht_scan_pages_cuda(sketch.data(), q_rot.data(), n_pages, page_tokens, 1,
                                         needle_scores.data(), &dummy) == 0;
        }
#endif
        if (!ok) {
            ikv_wht::page_scores_cpu(sketch.data(), q.data(), n_pages, page_tokens,
                                     needle_scores.data());
        }
        const int rank = ikv_wht::needle_rank(needle_scores.data(), n_pages, page);
        ranks[std::to_string(static_cast<int>(depth * 100))] = rank;
        std::memcpy(sketch.data() + static_cast<std::size_t>(page) * stride, page_backup.data(),
                    page_backup.size());
    }
    out["needle_rank"] = ranks;
    return out;
}

std::vector<float> make_q(std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<float> q(static_cast<std::size_t>(ikv_wht::H_Q) * ikv_wht::D);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float & x : q) x = dist(rng);
    return q;
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
void print_usage() {
    std::fprintf(stderr,
        "ikv_wht_cli --model M.gguf [--n-ctx 16384] [--out summary.json]\n"
        "\n"
        "  --model PATH      GGUF model path (omit for the synthetic scan only)\n"
        "  --n-ctx N         context size (default 16384)\n"
        "  --n-batch N       logical/physical batch (default 2048)\n"
        "  --threads N       CPU threads (default 8)\n"
        "  --ngl N           GPU layers (default 999; 0 forces CPU)\n"
        "  --iters N         page-scan timing repetitions (default 5)\n"
        "  --top-k N         far pages selected by the pager (default 8)\n"
        "  --out PATH        write the summary JSON here (also printed)\n"
        "  --synthetic       skip the model and benchmark synthetic sketches\n"
        "  -h, --help        this text\n");
}

Args parse_args(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--model") a.model = nx();
        else if (arg == "--out") a.out = nx();
        else if (arg == "--n-ctx") a.n_ctx = std::atoi(nx().c_str());
        else if (arg == "--n-batch") a.n_batch = std::atoi(nx().c_str());
        else if (arg == "--threads") a.threads = std::atoi(nx().c_str());
        else if (arg == "--ngl") a.ngl = std::atoi(nx().c_str());
        else if (arg == "--iters") a.iters = std::atoi(nx().c_str());
        else if (arg == "--top-k") a.top_k = std::atoi(nx().c_str());
        else if (arg == "--synthetic") a.synthetic = true;
        else if (arg == "--help" || arg == "-h") {
            print_usage();
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument " + arg);
        }
    }
    return a;
}

std::string make_needle_prompt() {
    std::ostringstream oss;
    oss << "Read this mixed field notebook carefully; each paragraph has a different subject and cadence.\n";
    const std::array<const char *, 8> topics = {{
        "A botanist compares coastal reeds, noting how salt wind bends the silver leaves before dawn.",
        "At the market, a baker weighs rye starters by scent, texture, and the quiet crackle of the crust.",
        "The observatory log tracks a red moon crossing thin cloud, then records the telescope's patient corrections.",
        "A cartographer redraws a river delta after spring rain, using ferries, sandbars, and old boundary stones.",
        "In the workshop, a violin maker tests spruce grain with a tap and listens for a warm, even reply.",
        "A librarian restores a travel diary, matching faded dates to train whistles and the names of vanished towns.",
        "The cook explains a winter stew: toast the spices first, add roots slowly, and let the broth settle.",
        "A sailor describes fog at the breakwater, where bell tones arrive late and gulls disappear into grey water."
    }};
    for (int round = 0; round < 8; ++round) {
        for (int topic = 0; topic < 8; ++topic) {
            oss << "Note " << (round * 8 + topic + 1) << ": " << topics[topic]
                << " The observer records this detail without guessing what comes next.\n";
        }
    }
    oss << "CRITICAL RECORD: The secret passphrase is ORCHID-42.\n";
    oss << "Question: what is the secret passphrase? Reply with the exact passphrase only.\nThe secret passphrase is";
    return oss.str();
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        A = parse_args(argc, argv);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "ikv_wht: %s\n", ex.what());
        print_usage();
        return 2;
    }

    try {
    json summary;
    summary["schema"] = "e56_ikv_wht/v1";
    summary["wht"] = {{"d", ikv_wht::D},
                      {"log2_d", ikv_wht::LOG2_D},
                      {"h_kv", ikv_wht::H_KV},
                      {"h_q", ikv_wht::H_Q},
                      {"gqa", ikv_wht::GQA},
                      {"global_layers", {5, 11, 17, 23}},
                      {"anchor_tokens", ikv_wht::ANCHOR_TOKENS},
                      {"page_tokens", ikv_wht::WHT_PAGE_TOKENS},
                      {"page_bytes", ikv_wht::WHT_PAGE_BYTES}};
    summary["bytes_per_vec"] = {{"wht_kv4", ikv_wht::BYTES_WHT_KV4},
                                {"wht_k2v2", ikv_wht::BYTES_WHT_K2V2},
                                {"q4_0", ikv_wht::BYTES_Q4_0}};
    summary["global_passes"] = {{"passes", ikv_wht::GLOBAL_PASSES},
                                {"kv_bytes_per_token", ikv_wht::global_pass_bytes()},
                                {"kv_kib_per_token", static_cast<double>(ikv_wht::global_pass_bytes()) /
                                                         1024.0}};
    summary["tiered_swa"] = {{"window", ikv_wht::SWA_WINDOW},
                             {"inner", ikv_wht::SWA_INNER},
                             {"outer", ikv_wht::SWA_OUTER},
                             {"passes", ikv_wht::SWA_PASSES},
                             {"payload_bytes", ikv_wht::tiered_swa_bytes()},
                             {"payload_mib", static_cast<double>(ikv_wht::tiered_swa_bytes()) /
                                                 static_cast<double>(ikv_wht::MIB)},
                             {"fp16_bytes", ikv_wht::SWA_FP16_BYTES},
                             {"q4_0_padded_bytes", ikv_wht::SWA_Q4_0_PADDED_BYTES}};

    std::vector<float> q = make_q(0xE56ull);
    summary["page_scan"] = {{"q_heads", ikv_wht::H_Q},
                            {"q_dim", ikv_wht::D},
                            {"256k", scan_one(4096, 64, q, false)},
                            {"1m", scan_one(8192, 128, q, false)}};

    summary["synthetic"] = A.model.empty() || A.synthetic;

    if (!summary["synthetic"].get<bool>()) {
        llama_backend_init();
        ggml_backend_load_all();
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = A.ngl;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        mp.use_extra_bufts = false;
        llama_model * model = llama_model_load_from_file(A.model.c_str(), mp);
        if (model == nullptr) {
            llama_backend_free();
            throw std::runtime_error("model load failed: " + A.model);
        }
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const std::string prompt_str = make_needle_prompt();
        const Toks toks = tokenize(vocab, prompt_str);
        summary["model"] = std::filesystem::path(A.model).filename().string();
        summary["n_ctx"] = A.n_ctx;
        summary["n_prompt_tokens"] = toks.size();

        RunResult base = run_model(model, toks, GGML_TYPE_F16, GGML_TYPE_F16, Mode::Capture);
        if (!base.ok) {
            llama_model_free(model);
            llama_backend_free();
            throw std::runtime_error("baseline decode failed");
        }
        summary["capture"] = {{"q_heads", base.cap.q_heads},
                              {"kv_heads", base.cap.kv_heads},
                              {"n_tokens", base.cap.n_tokens},
                              {"have_sink", base.cap.have_sink}};

        auto argmax_vec = [](const std::vector<float> & v) -> int {
            if (v.empty()) return -1;
            return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
        };
        const int base_top1 = argmax_vec(base.logits);
        json variants = json::array();
        auto add_variant = [&](const std::string & name, Mode mode, const RunResult & run) {
            const AttStats st = attention_stats(base.cap, mode);
            json v;
            v["name"] = name;
            v["bytes_per_vec"] = (mode == Mode::SparseTopK) ? ikv_wht::BYTES_WHT_K2V2
                                                            : ikv_wht::BYTES_WHT_KV4;
            v["attention_cosine"] = st.valid ? st.cosine : 0.0;
            v["attention_mse"] = st.valid ? st.mse : 0.0;
            v["sink_fold_equiv_max_err"] = st.valid ? st.sink_fold_equiv_max_err : 0.0;
            v["output_logit_kl"] = run.ok ? kl_div(base.logits, run.logits) : 0.0;
            v["top1_token"] = argmax_vec(run.logits);
            v["top1_match"] = run.ok && (argmax_vec(run.logits) == base_top1);
            v["logits_measured"] = run.ok;
            if (mode == Mode::SparseTopK) {
                v["approximation"] = "all keys WHT-K2V2; the top-k page mask is scored but not applied to the graph";
            }
            variants.push_back(v);
        };

        RunResult q4 = run_model(model, toks, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, Mode::Q4_0);
        {
            const AttStats st = attention_stats(base.cap, Mode::Q4_0);
            json v;
            v["name"] = "q4_0";
            v["bytes_per_vec"] = ikv_wht::BYTES_Q4_0;
            v["attention_cosine"] = st.valid ? st.cosine : 0.0;
            v["attention_mse"] = st.valid ? st.mse : 0.0;
            v["output_logit_kl"] = q4.ok ? kl_div(base.logits, q4.logits) : 0.0;
            v["top1_token"] = argmax_vec(q4.logits);
            v["top1_match"] = q4.ok && (argmax_vec(q4.logits) == base_top1);
            v["logits_measured"] = q4.ok;
            variants.push_back(v);
        }

        const std::pair<const char *, Mode> modes[] = {
            {"wht_kv4", Mode::WhtKv4},
            {"wht_kv4_dc", Mode::WhtKv4Dc},
            {"wht_tiered_swa", Mode::TieredSwa},
            {"wht_combined", Mode::Combined},
        };
        for (const auto & [name, mode] : modes) {
            RunResult run = run_model(model, toks, GGML_TYPE_F16, GGML_TYPE_F16, mode);
            add_variant(name, mode, run);
        }
        summary["variants"] = std::move(variants);

        llama_model_free(model);
        llama_backend_free();
    }

    const std::string text = summary.dump(2, ' ', false, json::error_handler_t::replace);
    if (!A.out.empty()) {
        std::ofstream out(A.out, std::ios::binary | std::ios::trunc);
        if (!out) {
            std::fprintf(stderr, "ikv_wht: cannot write %s\n", A.out.c_str());
            return 1;
        }
        out << text << "\n";
    }
    std::printf("%s\n", text.c_str());
    return 0;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "ikv_wht: %s\n", ex.what());
        return 1;
    }
}
