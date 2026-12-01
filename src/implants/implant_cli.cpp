// implant_cli: drive M3 residual implants over a llama.cpp model.
//
//   implant_cli --model M.gguf --in cases.jsonl --out results.jsonl
//               [--threads N] [--n-batch N] [--ngl N]
//
// Each input line is one JSON case.  Modes:
//   idle  - prefill with no hook (proves the callback's fast path)
//   probe - prefill with a kind="probe" hook and log dot(w, h) + b and ||h||_2
//   steer - prefill a control and a steered sequence and compare logits and generation
//   tool  - single-shot GBNF tool gate with a transient implant, then rollback
//
// The callback is installed as llama_context_params::cb_eval.  Its user data is
// the ImplantEngine in Eng, whose active batch maps tensor columns to (seq, pos).
// Every decode call in this driver carries a single sequence, so llama's
// split_simple ubatch order is the batch order.
#include "implant_hook.hpp"

#include "ggml-backend.h"
#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using json   = nlohmann::json;
using Toks   = std::vector<llama_token>;
using Logits = std::vector<float>;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Args {
    std::string model;
    std::string in;
    std::string out;
    int threads  = 8;
    int n_batch  = 2048;
    int ngl      = -1;   // -1: env IMPLANT_NGL or 999
    int ctx_pad  = 256;
    bool swa_full = false;  // --swa-full: full-size SWA cache
};
static Args A;

struct Eng {
    llama_model *       model = nullptr;
    llama_context *     ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t      mem   = nullptr;
    int                 n_vocab = 0;
    int                 n_embd  = 0;
    ImplantEngine       implants;

    ~Eng() { reset_ctx(); }

    void reset_ctx() {
        if (ctx) {
            llama_free(ctx);
            ctx = nullptr;
        }
        mem = nullptr;
    }
};

static Toks tokenize(const llama_vocab * v, const std::string & s, bool add_special, bool parse_special) {
    Toks t(s.size() + 16);
    int n = llama_tokenize(v, s.c_str(), static_cast<int>(s.size()), t.data(), static_cast<int>(t.size()),
                           add_special, parse_special);
    if (n < 0) {
        t.resize(-n);
        n = llama_tokenize(v, s.c_str(), static_cast<int>(s.size()), t.data(), static_cast<int>(t.size()),
                           add_special, parse_special);
    }
    if (n < 0) throw std::runtime_error("tokenize failed");
    t.resize(n);
    return t;
}

static std::string piece(const llama_vocab * v, llama_token t) {
    char buf[256];
    const int n = llama_token_to_piece(v, t, buf, sizeof buf, 0, false);
    if (n < 0) return "";
    return std::string(buf, n);
}

static int argmax(const Logits & l) {
    if (l.empty()) return -1;
    return static_cast<int>(std::max_element(l.begin(), l.end()) - l.begin());
}

static double max_abs_diff(const Logits & a, const Logits & b) {
    const std::size_t n = std::min(a.size(), b.size());
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
    return m;
}

static std::vector<double> log_softmax(const Logits & l) {
    double m = *std::max_element(l.begin(), l.end());
    double s = 0.0;
    for (float x : l) s += std::exp(static_cast<double>(x) - m);
    const double ls = m + std::log(s);
    std::vector<double> r(l.size());
    for ( std::size_t i = 0; i < l.size(); ++i) r[i] = static_cast<double>(l[i]) - ls;
    return r;
}

static double kl_div(const Logits & p, const Logits & q) {
    const std::size_t n = std::min(p.size(), q.size());
    if (n == 0) return 0.0;
    const auto lp = log_softmax(p), lq = log_softmax(q);
    double kl = 0.0;
    for (std::size_t i = 0; i < n; ++i) kl += std::exp(lp[i]) * (lp[i] - lq[i]);
    return std::max(0.0, kl);
}

static void open_ctx(Eng & e, int n_ctx, int n_seq) {
    e.reset_ctx();
    llama_context_params cp = llama_context_default_params();
    n_ctx = ((n_ctx + A.ctx_pad - 1) / A.ctx_pad) * A.ctx_pad;
    cp.n_ctx           = n_ctx;
    cp.n_batch         = A.n_batch;
    cp.n_ubatch        = A.n_batch;   // one ubatch per decode keeps column order stable
    cp.n_seq_max       = std::max(1, n_seq);
    // Two recurrent-state snapshots per sequence so a rollback can restore the
    // shortconv/recurrent part without touching the attention cache.
    cp.n_rs_seq        = 0;
    cp.n_threads       = A.threads;
    cp.n_threads_batch = A.threads;
    // Keep the SWA cache at its ring size unless --swa-full asks for the full
    // window; Q4_0 K/V keeps peak VRAM well below the 21,805 MiB (21.3 GiB) budget.
    cp.swa_full        = A.swa_full;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k          = GGML_TYPE_Q4_0;
    cp.type_v          = GGML_TYPE_Q4_0;
    cp.kv_unified      = true;
    cp.cb_eval         = implant_eval_callback;
    cp.cb_eval_user_data = &e.implants;
    e.ctx = llama_init_from_model(e.model, cp);
    if (!e.ctx) throw std::runtime_error("llama_init_from_model failed");
    e.vocab   = llama_model_get_vocab(e.model);
    e.mem     = llama_get_memory(e.ctx);
    e.n_vocab = llama_vocab_n_tokens(e.vocab);
    e.n_embd  = llama_model_n_embd(e.model);

    e.implants.n_embd = e.n_embd;
    e.implants.hooks.clear();
    e.implants.probe_reads.clear();
    e.implants.clear_batch();
}

// Decode seqs/pos/toks in order.  Chunked so every llama_decode call carries a
// single ubatch; only the logits of the final token are returned.
static Logits decode_tokens(Eng & e, const std::vector<int> & seqs, const std::vector<int> & poss, const Toks & toks) {
    Logits out;
    const int n = static_cast<int>(toks.size());
    if (static_cast<int>(seqs.size()) != n || static_cast<int>(poss.size()) != n) {
        throw std::runtime_error("decode vectors disagree in length");
    }
    const int chunk = std::max(1, A.n_batch);
    for (int off = 0; off < n; off += chunk) {
        const int m = std::min(chunk, n - off);
        llama_batch b = llama_batch_init(m, 0, 1);
        int last = -1;
        for (int i = 0; i < m; ++i) {
            b.token[i]     = toks[off + i];
            b.pos[i]       = poss[off + i];
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = seqs[off + i];
            const bool want = (off + i == n - 1);
            b.logits[i] = want ? 1 : 0;
            if (want) last = i;
        }
        b.n_tokens = m;
        e.implants.set_batch(std::vector<int>(seqs.begin() + off, seqs.begin() + off + m),
                             std::vector<int>(poss.begin() + off, poss.begin() + off + m));
        const int rc = llama_decode(e.ctx, b);
        e.implants.clear_batch();
        if (rc != 0) {
            llama_batch_free(b);
            throw std::runtime_error("llama_decode failed rc=" + std::to_string(rc));
        }
        if (last >= 0) {
            const float * l = llama_get_logits_ith(e.ctx, last);
            if (!l) {
                llama_batch_free(b);
                throw std::runtime_error("no logits for the last token");
            }
            out.assign(l, l + e.n_vocab);
        }
        llama_batch_free(b);
    }
    return out;
}

static Logits decode_one(Eng & e, int seq, int pos, llama_token tok) {
    return decode_tokens(e, std::vector<int>{seq}, std::vector<int>{pos}, Toks{tok});
}

struct Gen {
    Toks                toks;
    std::string         text;
    std::vector<Logits> logits;
};

static Gen greedy(Eng & e, int seq, int pos0, const Logits & first, int ngen, bool stop_eog = true) {
    Gen g;
    Logits l = first;
    for (int i = 0; i < ngen; ++i) {
        g.logits.push_back(l);
        const llama_token t = argmax(l);
        if (t < 0) break;
        if (stop_eog && llama_vocab_is_eog(e.vocab, t)) break;
        g.toks.push_back(t);
        g.text += piece(e.vocab, t);
        if (i + 1 < ngen) l = decode_one(e, seq, pos0 + i, t);
    }
    return g;
}

static json toks_json(const Toks & t) {
    json j = json::array();
    for (llama_token x : t) j.push_back(x);
    return j;
}

static Toks tokens_from_case(Eng & e, const json & c) {
    if (c.contains("tokens") && !c["tokens"].is_null()) {
        return c["tokens"].get<Toks>();
    }
    const std::string p = c.value("prompt", std::string());
    const bool add_special = c.value("add_special", true);
    return tokenize(e.vocab, p, add_special, true);
}

static ImplantHook hook_from_json(const json & j, int n_embd) {
    ImplantHook h;
    h.tensor    = j.value("tensor", std::string("loopvec_p2"));
    h.kind      = j.value("kind", std::string("probe"));
    h.seq_id    = j.value("seq_id", 0);
    h.pos_min   = j.value("pos_min", 0);
    h.pos_max   = (j.contains("pos_max") && !j["pos_max"].is_null())
                      ? j["pos_max"].get<int>()
                      : std::numeric_limits<int>::max();
    h.gen_only  = j.value("gen_only", false);
    h.gen_start = (j.contains("gen_start") && !j["gen_start"].is_null())
                      ? j["gen_start"].get<int>()
                      : -1;
    h.alpha = j.value("alpha", 0.0f);
    h.beta  = j.value("beta", 1.0f);
    h.bias  = j.value("bias", 0.0f);
    if (j.contains("vector") && j["vector"].is_array() && !j["vector"].empty()) {
        h.vector = j["vector"].get<std::vector<float>>();
    } else if (j.contains("unit_vector_phase") && !j["unit_vector_phase"].is_null()) {
        // The driver fills a deterministic unit vector of the model's width, so
        // a caller need not know n_embd before it has loaded the model.
        const int phase = j["unit_vector_phase"].get<int>();
        h.vector.resize(std::max(0, n_embd));
        for (int i = 0; i < n_embd; ++i) {
            h.vector[i] = ((i + phase) % 2 == 0) ? 1.0f : -1.0f;
        }
        if (n_embd > 0) {
            const float scale = 1.0f / std::sqrt(static_cast<float>(n_embd));
            for (float & x : h.vector) x *= scale;
        }
    }
    if (h.kind != "probe" && h.kind != "add" && h.kind != "norm_add" && h.kind != "ablate") {
        throw std::runtime_error("unknown implant kind " + h.kind);
    }
    if (h.tensor.empty()) throw std::runtime_error("implant tensor is empty");
    return h;
}

static json reads_json(const std::vector<ProbeRead> & reads) {
    json a = json::array();
    for (const ProbeRead & r : reads) {
        a.push_back({{"seq_id", r.seq_id}, {"pos", r.pos}, {"tensor", r.tensor}, {"dot", r.dot}, {"norm", r.norm}});
    }
    return a;
}

// ---------------------------------------------------------------------------------------------------------------------
// idle: no hook at all.  Proves the callback performs zero tensor reads.
// ---------------------------------------------------------------------------------------------------------------------
static json run_idle(Eng & e, const json & c) {
    const Toks prompt = tokens_from_case(e, c);
    const int n = static_cast<int>(prompt.size());
    if (n == 0) throw std::runtime_error("empty prompt");
    open_ctx(e, n + 64, 1);
    llama_memory_seq_rm(e.mem, 0, -1, -1);

    std::vector<int> seqs(n, 0), poss(n);
    for (int i = 0; i < n; ++i) poss[i] = i;
    const std::int64_t g0 = e.implants.tensor_get_calls, s0 = e.implants.tensor_set_calls;
    const Logits l = decode_tokens(e, seqs, poss, prompt);
    json out;
    out["n_prompt_tokens"] = n;
    out["tensor_get_calls"] = e.implants.tensor_get_calls - g0;
    out["tensor_set_calls"] = e.implants.tensor_set_calls - s0;
    out["next_top1"] = argmax(l);
    out["next_top1_text"] = argmax(l) >= 0 ? piece(e.vocab, argmax(l)) : "";
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// probe: read [n_embd, n_tokens] F32 and log the linear readout per token.
// The same prompt is then decoded with no hook to prove 0.0 drift.
// ---------------------------------------------------------------------------------------------------------------------
static json run_probe(Eng & e, const json & c) {
    const Toks prompt = tokens_from_case(e, c);
    const int n = static_cast<int>(prompt.size());
    if (n == 0) throw std::runtime_error("empty prompt");
    open_ctx(e, n + 64, 1);

    ImplantHook h = hook_from_json(c, e.n_embd);
    h.kind = "probe";
    h.active = true;
    e.implants.hooks = {h};

    llama_memory_seq_rm(e.mem, 0, -1, -1);
    std::vector<int> seqs(n, 0), poss(n);
    for (int i = 0; i < n; ++i) poss[i] = i;

    const std::int64_t g0 = e.implants.tensor_get_calls, s0 = e.implants.tensor_set_calls;
    const Logits probe_logits = decode_tokens(e, seqs, poss, prompt);
    const std::int64_t probe_gets = e.implants.tensor_get_calls - g0;
    const std::int64_t probe_sets = e.implants.tensor_set_calls - s0;
    const std::vector<ProbeRead> reads = e.implants.probe_reads;

    e.implants.hooks.clear();
    llama_memory_seq_rm(e.mem, 0, -1, -1);
    const std::int64_t g1 = e.implants.tensor_get_calls, s1 = e.implants.tensor_set_calls;
    const Logits idle_logits = decode_tokens(e, seqs, poss, prompt);
    const std::int64_t idle_gets = e.implants.tensor_get_calls - g1;
    const std::int64_t idle_sets = e.implants.tensor_set_calls - s1;

    json out;
    out["n_prompt_tokens"]       = n;
    out["tensor"]                = h.tensor;
    out["probe_reads"]           = reads_json(reads);
    out["probe_count"]           = reads.size();
    out["probe_tensor_get_calls"] = probe_gets;
    out["probe_tensor_set_calls"] = probe_sets;
    out["idle_tensor_get_calls"]  = idle_gets;
    out["idle_tensor_set_calls"]  = idle_sets;
    out["max_abs_logit_diff"]     = max_abs_diff(probe_logits, idle_logits);
    out["next_top1"]              = argmax(probe_logits);
    out["next_top1_text"]         = argmax(probe_logits) >= 0 ? piece(e.vocab, argmax(probe_logits)) : "";
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// steer: a control sequence and a steered sequence, compared at the next token
// and over a greedy continuation.
// ---------------------------------------------------------------------------------------------------------------------
static json run_steer(Eng & e, const json & c) {
    const Toks prompt = tokens_from_case(e, c);
    const int n = static_cast<int>(prompt.size());
    const int ngen = c.value("ngen", 8);
    if (n == 0) throw std::runtime_error("empty prompt");
    open_ctx(e, n + ngen + 64, 2);

    ImplantHook h = hook_from_json(c, e.n_embd);
    if (h.kind == "probe") throw std::runtime_error("steer mode needs add, norm_add or ablate");
    const int seq = h.seq_id >= 0 ? h.seq_id : 0;
    const int ctl = (seq == 0) ? 1 : 0;
    if (h.gen_only && h.gen_start < 0) h.gen_start = n;
    h.seq_id = seq;
    h.active = true;

    // control
    e.implants.hooks.clear();
    llama_memory_seq_rm(e.mem, ctl, -1, -1);
    std::vector<int> cseq(n, ctl), cpos(n);
    for (int i = 0; i < n; ++i) cpos[i] = i;
    const Logits control_logits = decode_tokens(e, cseq, cpos, prompt);
    const Gen control_gen = greedy(e, ctl, n, control_logits, ngen);

    // steered
    e.implants.hooks.clear();
    llama_memory_seq_rm(e.mem, seq, -1, -1);
    e.implants.hooks = {h};
    std::vector<int> sseq(n, seq), spos(n);
    for (int i = 0; i < n; ++i) spos[i] = i;
    const std::int64_t g0 = e.implants.tensor_get_calls, s0 = e.implants.tensor_set_calls;
    const Logits steered_logits = decode_tokens(e, sseq, spos, prompt);
    const Gen steered_gen = greedy(e, seq, n, steered_logits, ngen);
    const std::int64_t gets = e.implants.tensor_get_calls - g0;
    const std::int64_t sets = e.implants.tensor_set_calls - s0;
    e.implants.hooks.clear();

    json out;
    out["tensor"]                 = h.tensor;
    out["kind"]                   = h.kind;
    out["n_prompt_tokens"]        = n;
    out["control_top1"]           = argmax(control_logits);
    out["steered_top1"]           = argmax(steered_logits);
    out["top1_changed"]           = argmax(control_logits) != argmax(steered_logits);
    out["control_tokens"]         = toks_json(control_gen.toks);
    out["steered_tokens"]         = toks_json(steered_gen.toks);
    out["control_text"]           = control_gen.text;
    out["steered_text"]           = steered_gen.text;
    out["generation_shift"]       = control_gen.toks != steered_gen.toks;
    double gen_diff = 0.0;
    const std::size_t gen_steps = std::min(control_gen.logits.size(), steered_gen.logits.size());
    for (std::size_t i = 0; i < gen_steps; ++i) {
        gen_diff = std::max(gen_diff, max_abs_diff(control_gen.logits[i], steered_gen.logits[i]));
    }
    out["max_abs_logit_diff_generation"] = gen_diff;
    out["generation_steps_compared"]     = gen_steps;
    out["max_abs_logit_diff"]     = max_abs_diff(control_logits, steered_logits);
    out["kl"]                     = kl_div(control_logits, steered_logits);
    out["tensor_get_calls"]       = gets;
    out["tensor_set_calls"]       = sets;
    return out;
}

static std::string trim(const std::string & s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    const auto e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

// ---------------------------------------------------------------------------------------------------------------------
// tool: one grammar-constrained JSON tool call under a transient implant, then
// roll the gate's KV back to pos_end and compare the next continuation token
// against an untouched control sequence.
// ---------------------------------------------------------------------------------------------------------------------
static json run_tool(Eng & e, const json & c) {
    const Toks prompt = tokens_from_case(e, c);
    const int n = static_cast<int>(prompt.size());
    const int max_gate = c.value("max_tool_tokens", 128);
    if (n == 0) throw std::runtime_error("empty prompt");
    open_ctx(e, n + max_gate + 64, 3);

    const int seq = 0;
    const int ctl = 1;
    const int scratch = 2;
    const int pos_end = n;
    llama_memory_seq_rm(e.mem, seq, -1, -1);
    llama_memory_seq_rm(e.mem, ctl, -1, -1);
    llama_memory_seq_rm(e.mem, scratch, -1, -1);

    // Measure untouched control sequence at identical physical KV alignment first,
    // then clear ctl so seq starts at cell 0 and rolls back to the exact pre-gate cells.
    e.implants.hooks.clear();
    std::vector<int> cs(n, ctl), cp(n);
    for (int i = 0; i < n; ++i) cp[i] = i;
    const Logits control_logits = decode_tokens(e, cs, cp, prompt);
    const llama_token next = argmax(control_logits);
    Logits post_ctl;
    if (next >= 0) {
        post_ctl = decode_one(e, ctl, pos_end, next);
    }
    llama_memory_seq_rm(e.mem, ctl, -1, -1);

    std::vector<int> sp(n, seq), pp(n);
    for (int i = 0; i < n; ++i) pp[i] = i;
    const Logits pre_logits = decode_tokens(e, sp, pp, prompt);

    llama_memory_seq_cp(e.mem, seq, scratch, 0, pos_end);
    const size_t partial_cap = llama_state_seq_get_size_ext(
        e.ctx, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    std::vector<uint8_t> partial_buf(partial_cap);
    const size_t state_size = partial_cap > 0
        ? llama_state_seq_get_data_ext(
              e.ctx, partial_buf.data(), partial_buf.size(), seq,
              LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)
        : 0;

    const std::string grammar = c.value("grammar", std::string());
    const std::string root    = c.value("grammar_root", std::string("root"));
    if (grammar.empty()) throw std::runtime_error("tool mode needs a grammar");

    llama_sampler * grammar_smpl = llama_sampler_init_grammar(e.vocab, grammar.c_str(), root.c_str());
    if (!grammar_smpl) throw std::runtime_error("grammar parse failed");
    std::unique_ptr<llama_sampler, void (*)(llama_sampler *)> chain(
        llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    llama_sampler_chain_add(chain.get(), grammar_smpl);
    llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());

    ImplantHook h = hook_from_json(c.contains("implant") ? c["implant"] : json::object(), e.n_embd);
    if (h.kind == "probe") h.kind = "norm_add";
    if (h.gen_only && h.gen_start < 0) h.gen_start = pos_end;
    h.seq_id = seq;
    h.active = true;
    e.implants.hooks = {h};

    Toks gate_tokens;
    std::string gate_text;
    bool gate_complete = false;
    for (int i = 0; i < max_gate; ++i) {
        const llama_token t = llama_sampler_sample(chain.get(), e.ctx, -1);
        if (t < 0) break;
        if (llama_vocab_is_eog(e.vocab, t)) break;
        gate_tokens.push_back(t);
        gate_text += piece(e.vocab, t);
        try {
            (void) json::parse(trim(gate_text));
            gate_complete = true;
            break;
        } catch (...) {
        }
        if (i + 1 < max_gate) {
            decode_one(e, seq, pos_end + i, t);
        }
    }

    // Detach hook, clear seq completely (removing all gate KV cells), restore
    // [0, pos_end) zero-copy from scratch, and restore PARTIAL_ONLY recurrent state.
    e.implants.hooks.clear();
    if (!llama_memory_seq_rm(e.mem, seq, -1, -1)) {
        throw std::runtime_error("failed to clear transient gate seq");
    }
    llama_memory_seq_cp(e.mem, scratch, seq, 0, pos_end);
    llama_memory_seq_rm(e.mem, scratch, -1, -1);
    if (state_size > 0) {
        llama_state_seq_set_data_ext(
            e.ctx, partial_buf.data(), state_size, seq,
            LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    }

    Logits post_seq;
    if (next >= 0) {
        post_seq = decode_one(e, seq, pos_end, next);
    }

    const std::string text = trim(gate_text);
    bool valid_json = false;
    json parsed;
    try {
        parsed = json::parse(text);
        valid_json = true;
    } catch (...) {
    }

    json out;
    out["tensor"]                        = h.tensor;
    out["schema"]                        = c.value("schema", std::string(""));
    out["n_prompt_tokens"]               = n;
    out["pos_end"]                       = pos_end;
    out["gate_tokens"]                   = toks_json(gate_tokens);
    out["gate_len"]                      = gate_tokens.size();
    out["gate_complete"]                 = gate_complete;
    out["tool_text"]                     = text;
    out["tool_valid_json"]               = valid_json;
    out["tool_call"]                     = valid_json ? parsed : json(nullptr);
    out["control_top1"]                  = next;
    out["control_top1_text"]             = next >= 0 ? piece(e.vocab, next) : "";
    out["pre_gate_max_abs_logit_diff"]   = max_abs_diff(pre_logits, control_logits);
    out["post_detach_max_abs_logit_diff"] = max_abs_diff(post_seq, post_ctl);
    out["partial_state_bytes"]           = static_cast<std::int64_t>(state_size);
    out["tensor_get_calls"]              = e.implants.tensor_get_calls;
    out["tensor_set_calls"]              = e.implants.tensor_set_calls;
    return out;
}

static json run_info(Eng & e, const json &) {
    return {{"n_embd", e.n_embd}, {"n_vocab", e.n_vocab}};
}

static json run_case(Eng & e, const json & c) {
    const std::string mode = c.value("mode", std::string());
    json out;
    if (mode == "info") {
        out = run_info(e, c);
    } else if (mode == "idle") {
        out = run_idle(e, c);
    } else if (mode == "probe") {
        out = run_probe(e, c);
    } else if (mode == "steer") {
        out = run_steer(e, c);
    } else if (mode == "tool") {
        out = run_tool(e, c);
    } else {
        throw std::runtime_error("unknown mode " + mode);
    }
    out["mode"] = mode;
    out["ok"] = true;
    return out;
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") A.model = nx();
        else if (a == "--in") A.in = nx();
        else if (a == "--out") A.out = nx();
        else if (a == "--threads") A.threads = std::atoi(nx().c_str());
        else if (a == "--n-batch") A.n_batch = std::atoi(nx().c_str());
        else if (a == "--ngl") A.ngl = std::atoi(nx().c_str());
        else if (a == "--ctx-pad") A.ctx_pad = std::atoi(nx().c_str());
        else if (a == "--swa-full") A.swa_full = true;
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (A.model.empty() || A.in.empty() || A.out.empty()) {
        std::fprintf(stderr,
                     "usage: implant_cli --model M.gguf --in cases.jsonl --out results.jsonl "
                     "[--threads N] [--n-batch N] [--ngl N] [--swa-full]\n");
        return 2;
    }

    llama_backend_init();
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    int ngl = 999;
    if (const char * s = std::getenv("IMPLANT_NGL")) ngl = std::atoi(s);
    if (A.ngl >= 0) ngl = A.ngl;
    mp.n_gpu_layers = ngl;
    mp.use_extra_bufts = false;
    // The --no-mmap safety rule: never map the model, so a concurrent rewrite
    // of the GGUF cannot fault the process mid-decode.  This llama.cpp fork
    // spells that as load_mode == LLAMA_LOAD_MODE_NONE (no mmap, no mlock).
    mp.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model * model = llama_model_load_from_file(A.model.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "model load failed: %s\n", A.model.c_str());
        llama_backend_free();
        return 1;
    }

    std::ifstream in(A.in);
    std::ofstream out_file(A.out, std::ios::trunc);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", A.in.c_str());
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    if (!out_file) {
        std::fprintf(stderr, "cannot open %s\n", A.out.c_str());
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    Eng e;
    e.model   = model;
    e.vocab   = llama_model_get_vocab(model);
    e.n_vocab = llama_vocab_n_tokens(e.vocab);
    e.n_embd  = llama_model_n_embd(model);

    std::string line;
    int rc = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const double t0 = now_s();
        json res;
        try {
            const json c = json::parse(line);
            res = run_case(e, c);
            res["id"] = c.value("id", std::string());
        } catch (const std::exception & ex) {
            res = {{"ok", false}, {"error", ex.what()}};
            try {
                res["id"] = json::parse(line).value("id", std::string());
            } catch (...) {
            }
            rc = 1;
        }
        try {
            res["meta"] = json::parse(line).value("meta", json::object());
        } catch (...) {
        }
        res["wall_s"] = now_s() - t0;
        out_file << res.dump() << "\n";
        out_file.flush();
    }

    e.reset_ctx();
    llama_model_free(model);
    llama_backend_free();
    return rc;
}
