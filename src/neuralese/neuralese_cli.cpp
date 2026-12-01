// SPDX-License-Identifier: Apache-2.0
// neuralese_cli -- Milestone M5: continuous <latent_post> neuralese.
//
//   neuralese_cli --model M.gguf --mode extract --input instances.jsonl --out out.json
//                 [--k-latent 4]
//   neuralese_cli --model M.gguf --mode english_baseline --input instances.jsonl --out out.json
//                 [--n-gen 48] [--answer-steps 24]
//   neuralese_cli --model M.gguf --mode inject_eval --input latent.jsonl --out out.json
//                 [--answer-steps 24] [--lora receiver_lora.gguf --lora-scale 1.0]
//   neuralese_cli --model M.gguf --mode dump-tok-embd --tokens 1,2,3 --out out.json
//
// The sender extracts K=4 continuous pass-state vectors from the
// "loopvec_p2" residual tensor (falling back to "result_norm" / "loopvec_pre").
// The receiver is fed a batch whose rows are Layer-0 input embeddings: the
// tokenized <latent_post> wrapper plus the K continuous rows.  The exact
// post-build_inputs() embeddings of ordinary tokens are obtained with a
// one-token cb_eval on the "embd" tensor (the brief's "inp_embd" probe; this
// llama.cpp names the post-norm tensor "embd" and the raw input placeholder
// "inp_embd", so both are accepted).
//
// stdout carries exactly one JSON object; diagnostics go to stderr.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

using json = nlohmann::json;

namespace neuralese {

using Toks   = std::vector<llama_token>;
using Logits = std::vector<float>;

struct Args {
    std::string model;
    std::string mode = "extract";
    std::string input;
    std::string out;
    std::string tokens;
    std::string lora;
    int k_latent     = 4;
    int n_ctx        = 8192;
    int n_seq        = 4;
    int n_batch      = 2048;
    int n_ubatch     = 512;
    int threads      = 8;
    int n_gen        = 48;
    int answer_steps = 24;
    float lora_scale = 1.0f;
    bool help        = false;
};

// ---------------------------------------------------------------------------------------------
// capture state for llama_context_params::cb_eval
// ---------------------------------------------------------------------------------------------
struct Capture {
    std::vector<std::string> names;
    std::unordered_map<std::string, std::vector<float>> got;
    bool active = false;

    void arm(std::vector<std::string> wanted) {
        names = std::move(wanted);
        got.clear();
        active = true;
    }
    void disarm() { active = false; }

    bool wants(const char * n) const {
        if (!n) return false;
        for (const auto & s : names) {
            if (s == n) return true;
        }
        return false;
    }

    std::pair<std::string, std::vector<float>> take_best_named() {
        for (const auto & s : names) {
            auto it = got.find(s);
            if (it != got.end() && !it->second.empty()) {
                std::vector<float> v = std::move(it->second);
                got.clear();
                active = false;
                return {s, std::move(v)};
            }
        }
        got.clear();
        active = false;
        return {"", {}};
    }
    std::vector<float> take_best() { return take_best_named().second; }
};

static bool capture_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * c = static_cast<Capture *>(ud);
    if (!c || !c->active || !t) return !ask;
    const bool want = c->wants(t->name);
    if (ask) return want;
    if (!want) return true;

    const int64_t ne0 = t->ne[0];
    if (ne0 <= 0) return true;
    const int64_t rows = (int64_t) ggml_nelements(t) / ne0;
    if (rows <= 0) return true;
    const size_t es = ggml_element_size(t);
    std::vector<float> v((size_t) (ne0 * rows));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * es);
    c->got[std::string(t->name)] = std::move(v);
    return true;
}

struct Eng {
    llama_model *       model = nullptr;
    llama_context *     ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t      mem   = nullptr;
    int                 n_vocab = 0;
    int                 n_embd  = 0;
    int                 n_batch = 2048;
    std::vector<float>  tok_norm;
    Capture             capture;

    ~Eng() {
        if (ctx) {
            llama_free(ctx);
            ctx = nullptr;
        }
    }
};

// ---------------------------------------------------------------------------------------------
// llama.cpp plumbing
// ---------------------------------------------------------------------------------------------
static std::vector<float> load_tok_norm(const std::string & model_path, int n_embd) {
    gguf_init_params gp = { true, nullptr };
    gguf_context * gc = gguf_init_from_file(model_path.c_str(), gp);
    if (!gc) return std::vector<float>((size_t) n_embd, 1.0f);
    const int64_t tid = gguf_find_tensor(gc, "token_embd_norm.weight");
    if (tid < 0) { gguf_free(gc); return std::vector<float>((size_t) n_embd, 1.0f); }
    const size_t off = gguf_get_data_offset(gc) + gguf_get_tensor_offset(gc, tid);
    const enum ggml_type ttype = gguf_get_tensor_type(gc, tid);
    gguf_free(gc);
    if (ttype != GGML_TYPE_F32) return std::vector<float>((size_t) n_embd, 1.0f);
    std::vector<float> w((size_t) n_embd, 1.0f);
    std::ifstream f(model_path, std::ios::binary);
    if (!f) return w;
    f.seekg((std::streamoff) off);
    f.read(reinterpret_cast<char *>(w.data()), (std::streamsize) (w.size() * sizeof(float)));
    return w;
}
static void open_ctx(Eng & e, const Args & a) {
    if (e.ctx) {
        llama_free(e.ctx);
        e.ctx = nullptr;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = (uint32_t) a.n_ctx;
    cp.n_batch           = (uint32_t) a.n_batch;
    cp.n_ubatch          = (uint32_t) a.n_ubatch;
    cp.n_seq_max         = (uint32_t) a.n_seq;
    cp.n_threads         = a.threads;
    cp.n_threads_batch   = a.threads;
    cp.swa_full          = false;
    cp.kv_unified        = true;
    cp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k            = GGML_TYPE_Q4_0;
    cp.type_v            = GGML_TYPE_Q4_0;
    cp.n_rs_seq          = 0;
    if (a.mode != "english_baseline") {
        cp.cb_eval           = capture_cb;
        cp.cb_eval_user_data = &e.capture;
    }
    e.ctx = llama_init_from_model(e.model, cp);
    if (!e.ctx) throw std::runtime_error("llama_init_from_model failed");
    e.vocab   = llama_model_get_vocab(e.model);
    e.n_vocab = llama_vocab_n_tokens(e.vocab);
    e.n_embd  = llama_model_n_embd(e.model);
    e.mem     = llama_get_memory(e.ctx);
    e.n_batch = a.n_batch;
    e.tok_norm = load_tok_norm(a.model, e.n_embd);
}

static Toks tokenize(const llama_vocab * v, const std::string & s,
                     bool add_special, bool parse_special) {
    Toks t(s.size() + 16);
    int n = llama_tokenize(v, s.c_str(), (int) s.size(), t.data(), (int) t.size(),
                           add_special, parse_special);
    if (n < 0) {
        t.resize((size_t) -n);
        n = llama_tokenize(v, s.c_str(), (int) s.size(), t.data(), (int) t.size(),
                           add_special, parse_special);
    }
    if (n < 0) throw std::runtime_error("tokenize failed");
    t.resize((size_t) n);
    return t;
}

static std::string piece(const llama_vocab * v, llama_token t) {
    char buf[512];
    int n = llama_token_to_piece(v, t, buf, sizeof buf, 0, false);
    if (n < 0) return "";
    return std::string(buf, (size_t) n);
}

static int argmax(const Logits & l) {
    return (int) (std::max_element(l.begin(), l.end()) - l.begin());
}

static void clear_mem(Eng & e) {
    if (e.mem) llama_memory_clear(e.mem, true);
}

// Decode one already-chosen token for seq and return the next-token logits.
static Logits decode_one(Eng & e, int seq, llama_pos pos, llama_token tok) {
    llama_batch b = llama_batch_init(1, 0, 1);
    b.n_tokens     = 1;
    b.token[0]     = tok;
    b.pos[0]       = pos;
    b.n_seq_id[0]  = 1;
    b.seq_id[0][0] = seq;
    b.logits[0]    = 1;
    const int rc = llama_decode(e.ctx, b);
    if (rc != 0) {
        llama_batch_free(b);
        throw std::runtime_error("llama_decode failed rc=" + std::to_string(rc));
    }
    Logits out;
    const float * l = llama_get_logits_ith(e.ctx, 0);
    out.assign(l, l + e.n_vocab);
    llama_batch_free(b);
    return out;
}

// Prefill a token sequence in chunks; returns the logits at the last token.
static Logits prefill_tokens(Eng & e, int seq, llama_pos pos0, const Toks & toks,
                             bool want_last = true) {
    Logits out;
    if (toks.empty()) return out;
    const int chunk = std::max(1, e.n_batch);
    for (int off = 0; off < (int) toks.size(); off += chunk) {
        const int hi = std::min((int) toks.size(), off + chunk);
        const int n  = hi - off;
        llama_batch b = llama_batch_init(n, 0, 1);
        b.n_tokens = n;
        for (int i = 0; i < n; ++i) {
            b.token[i]     = toks[off + i];
            b.pos[i]       = pos0 + off + i;
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = seq;
            b.logits[i]    = (want_last && off + i == (int) toks.size() - 1) ? 1 : 0;
        }
        const int rc = llama_decode(e.ctx, b);
        if (rc != 0) {
            llama_batch_free(b);
            throw std::runtime_error("llama_decode during prefill failed rc=" + std::to_string(rc));
        }
        if (want_last && hi == (int) toks.size()) {
            const float * l = llama_get_logits_ith(e.ctx, n - 1);
            out.assign(l, l + e.n_vocab);
        }
        llama_batch_free(b);
    }
    llama_synchronize(e.ctx);
    return out;
}

// Decode a batch of raw Layer-0 input embeddings.  rows has n_tokens*n_embd floats.
static Logits prefill_embd(Eng & e, int seq, llama_pos pos0,
                           const std::vector<float> & rows, int n_tokens,
                           bool want_last = true) {
    if (n_tokens <= 0) return {};
    if ((int) rows.size() != n_tokens * e.n_embd) {
        throw std::runtime_error("prefill_embd: row size mismatch");
    }
    Logits out;
    const int chunk = std::max(1, e.n_batch);
    for (int off = 0; off < n_tokens; off += chunk) {
        const int n = std::min(chunk, n_tokens - off);
        llama_batch b = llama_batch_init(n, e.n_embd, 1);
        b.n_tokens = n;
        b.token    = nullptr;              // embedding-only batch
        std::memcpy(b.embd, rows.data() + (size_t) off * e.n_embd,
                    (size_t) n * e.n_embd * sizeof(float));
        for (int i = 0; i < n; ++i) {
            b.pos[i]       = pos0 + off + i;
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = seq;
            b.logits[i]    = (want_last && off + i == n_tokens - 1) ? 1 : 0;
        }
        const int rc = llama_decode(e.ctx, b);
        if (rc != 0) {
            llama_batch_free(b);
            throw std::runtime_error("llama_decode (embd) failed rc=" + std::to_string(rc));
        }
        if (want_last && off + n == n_tokens) {
            const float * l = llama_get_logits_ith(e.ctx, n - 1);
            out.assign(l, l + e.n_vocab);
        }
        llama_batch_free(b);
    }
    llama_synchronize(e.ctx);
    return out;
}

// Exact post-build_inputs() Layer-0 embedding of one ordinary token.
static std::vector<float> embed_one(Eng & e, llama_token tok) {
    clear_mem(e);
    e.capture.arm({"embd", "inp_embd"});
    llama_batch b = llama_batch_init(1, 0, 1);
    b.n_tokens     = 1;
    b.token[0]     = tok;
    b.pos[0]       = 0;
    b.n_seq_id[0]  = 1;
    b.seq_id[0][0] = 0;
    b.logits[0]    = 0;
    const int rc = llama_decode(e.ctx, b);
    llama_batch_free(b);
    auto [name, v] = e.capture.take_best_named();
    (void) name;
    if (rc != 0) {
        throw std::runtime_error("llama_decode during embedding probe failed rc=" + std::to_string(rc));
    }
    if ((int) v.size() != e.n_embd) {
        throw std::runtime_error("embedding probe captured " + std::to_string(v.size()) +
                                 " values; expected " + std::to_string(e.n_embd));
    }
    double ss = 0.0;
    for (int j = 0; j < e.n_embd; ++j) {
        ss += (double) v[(size_t) j] * (double) v[(size_t) j];
    }
    const float inv_rms = 1.0f / std::sqrt((float) (ss / (double) e.n_embd) + 1e-6f);
    const bool has_w = ((int) e.tok_norm.size() == e.n_embd);
    for (int j = 0; j < e.n_embd; ++j) {
        v[(size_t) j] = v[(size_t) j] * inv_rms * (has_w ? e.tok_norm[(size_t) j] : 1.0f);
    }
    return v;
}

struct Gen {
    Toks        toks;
    std::string text;
    int         steps = 0;
};

static Gen greedy(Eng & e, int seq, llama_pos pos, Logits l, int n, bool stop_newline = true) {
    Gen g;
    for (int i = 0; i < n; ++i) {
        const llama_token t = (llama_token) argmax(l);
        if (llama_vocab_is_eog(e.vocab, t)) break;
        const std::string p = piece(e.vocab, t);
        g.toks.push_back(t);
        ++g.steps;
        if (stop_newline) {
            const size_t nl = p.find('\n');
            if (nl != std::string::npos) {
                const std::string cand = g.text + p.substr(0, nl);
                if (cand.find_first_not_of(" \t\r\n") != std::string::npos) {
                    g.text = cand;
                    break;
                }
            }
        }
        g.text += p;
        if (i + 1 < n) { l = decode_one(e, seq, pos, t); ++pos; }
    }
    llama_synchronize(e.ctx);
    return g;
}

// ---------------------------------------------------------------------------------------------
// base64 float32 payloads (little-endian x86)
// ---------------------------------------------------------------------------------------------
static std::string b64(const std::vector<float> & v) {
    static const char * tab =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const unsigned char * p = reinterpret_cast<const unsigned char *>(v.data());
    const size_t n = v.size() * sizeof(float);
    std::string out;
    out.reserve(((n + 2) / 3) * 4);
    for (size_t i = 0; i < n; i += 3) {
        const unsigned a = p[i];
        const unsigned b = i + 1 < n ? p[i + 1] : 0;
        const unsigned c = i + 2 < n ? p[i + 2] : 0;
        out.push_back(tab[a >> 2]);
        out.push_back(tab[((a & 3) << 4) | (b >> 4)]);
        out.push_back(i + 1 < n ? tab[((b & 15) << 2) | (c >> 6)] : '=');
        out.push_back(i + 2 < n ? tab[c & 63] : '=');
    }
    return out;
}

static std::vector<float> unb64(const std::string & s) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<unsigned char> bytes;
    bytes.reserve(s.size() / 4 * 3);
    int buf = 0, bits = 0;
    for (char ch : s) {
        if (ch == '=') break;
        const int v = val(ch);
        if (v < 0) continue;
        buf = (buf << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes.push_back((unsigned char) ((buf >> bits) & 0xff));
        }
    }
    std::vector<float> out(bytes.size() / sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), bytes.data(), out.size() * sizeof(float));
    return out;
}

// ---------------------------------------------------------------------------------------------
// text helpers
// ---------------------------------------------------------------------------------------------
static std::string lower_ascii(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

static std::string trim(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) ++a;
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

static std::string norm_answer(const std::string & s) {
    std::string t = lower_ascii(trim(s));
    std::string out;
    bool ws = false;
    for (char c : t) {
        if (std::isspace((unsigned char) c)) {
            ws = true;
        } else {
            if (ws && !out.empty()) out.push_back(' ');
            ws = false;
            out.push_back(c);
        }
    }
    return out;
}

static std::string jstr(const json & j, const char * key, const std::string & def = "") {
    auto it = j.find(key);
    return it == j.end() || it.value().is_null() ? def : it.value().get<std::string>();
}

// ---------------------------------------------------------------------------------------------
// modes
// ---------------------------------------------------------------------------------------------
static json run_extract(Eng & e, const Args & a, const std::vector<json> & rows) {
    const int k = std::max(1, a.k_latent);
    json out;
    out["mode"]        = "extract";
    out["n_embd"]      = e.n_embd;
    out["k_latent"]    = k;
    out["instances"]   = json::array();

    const Toks default_trig = tokenize(e.vocab, " region severity code action", false, true);
    const Toks fallback_trig = tokenize(e.vocab, "<latent_post>", false, true);
    const Toks & base_trig = ((int) default_trig.size() >= k) ? default_trig : fallback_trig;
    if (base_trig.empty()) throw std::runtime_error("tokenizer produced no trigger tokens");

    for (const json & r : rows) {
        const std::string id = jstr(r, "id");
        const std::string sender_prompt = jstr(r, "sender_prompt");
        const std::string target_text   = jstr(r, "target_text");
        if (sender_prompt.empty()) throw std::runtime_error("extract: empty sender_prompt for " + id);

        clear_mem(e);
        const Toks prompt = tokenize(e.vocab, sender_prompt, false, true);
        prefill_tokens(e, 0, 0, prompt, false);

        std::vector<float> latent;
        latent.reserve((size_t) k * e.n_embd);
        std::string captured_name;
        llama_pos pos = (llama_pos) prompt.size();
        for (int i = 0; i < k; ++i) {
            const std::string sq = jstr(r, "slot_queries");
            const Toks custom_trig = sq.empty() ? Toks{} : tokenize(e.vocab, sq, false, true);
            const Toks & trig = ((int) custom_trig.size() >= k) ? custom_trig : base_trig;
            const llama_token t = trig[(size_t) i % trig.size()];
            e.capture.arm({"loopvec_p2", "result_norm", "loopvec_pre"});
            decode_one(e, 0, pos, t);
            std::vector<float> v = e.capture.take_best();
            if ((int) v.size() != e.n_embd) {
                throw std::runtime_error("extract: residual capture failed for " + id);
            }
            if (captured_name.empty()) {
                // report the tensor that supplied the first vector
                captured_name = "loopvec_p2";
            }
            latent.insert(latent.end(), v.begin(), v.end());
            ++pos;
        }

        static thread_local std::unordered_map<llama_token, std::vector<float>> embd_cache;
        if (out["instances"].empty()) embd_cache.clear();
        std::vector<float> target;
        std::vector<int> target_tokens;
        const Toks tt = tokenize(e.vocab, target_text, false, true);
        for (llama_token t : tt) {
            auto it = embd_cache.find(t);
            if (it == embd_cache.end()) it = embd_cache.emplace(t, embed_one(e, t)).first;
            const auto & v = it->second;
            target.insert(target.end(), v.begin(), v.end());
            target_tokens.push_back((int) t);
        }

        json inst;
        inst["id"]             = id;
        inst["facts"]          = r.value("facts", json::object());
        inst["question"]       = r.value("question", "");
        inst["expected"]       = r.value("expected", "");
        inst["sender_steps"]   = k;
        inst["prompt_tokens"]  = (int) prompt.size();
        inst["latent_b64"]     = b64(latent);
        inst["latent_shape"]   = json::array({k, e.n_embd});
        inst["target_embd_b64"] = b64(target);
        inst["target_shape"]   = json::array({(int) tt.size(), e.n_embd});
        inst["target_tokens"]  = target_tokens;
        inst["capture"]        = captured_name;
        out["instances"].push_back(std::move(inst));
    }
    return out;
}

static json run_english(Eng & e, const Args & a, const std::vector<json> & rows) {
    json out;
    out["mode"]      = "english_baseline";
    out["n_embd"]    = e.n_embd;
    out["instances"] = json::array();
    int correct = 0, total = 0;
    long steps_sum = 0;

    for (const json & r : rows) {
        const std::string id = jstr(r, "id");
        const std::string sender_prompt = jstr(r, "english_sender_prompt", jstr(r, "sender_prompt"));
        const std::string question = jstr(r, "question");
        const std::string expected = jstr(r, "expected");

        clear_mem(e);
        const Toks prompt = tokenize(e.vocab, sender_prompt, false, true);
        Logits l = prefill_tokens(e, 0, 0, prompt, true);
        Gen g = greedy(e, 0, (llama_pos) prompt.size(), std::move(l), a.n_gen, true);

        clear_mem(e);
        const std::string recv = r.contains("english_receiver_prefix")
            ? (jstr(r, "english_receiver_prefix") + trim(g.text) + jstr(r, "english_receiver_suffix", "\nAnswer:"))
            : (g.text + "\nQuestion: " + question + "\nAnswer:");
        const Toks rt = tokenize(e.vocab, recv, false, true);
        Logits rl = prefill_tokens(e, 0, 0, rt, true);
        Gen ans = greedy(e, 0, (llama_pos) rt.size(), std::move(rl), a.answer_steps);

        const bool ok = norm_answer(ans.text) == norm_answer(expected);
        if (ok) ++correct;
        ++total;
        steps_sum += g.steps;

        json inst;
        inst["id"]            = id;
        inst["report"]        = g.text;
        inst["answer"]        = ans.text;
        inst["expected"]      = expected;
        inst["correct"]       = ok;
        inst["sender_steps"]  = g.steps;
        inst["sender_tokens"] = (int) g.toks.size();
        out["instances"].push_back(std::move(inst));
    }
    out["accuracy"]          = total ? (double) correct / (double) total : 0.0;
    out["mean_sender_steps"] = total ? (double) steps_sum / (double) total : 0.0;
    out["total"]             = total;
    return out;
}

static std::vector<std::vector<float>> parse_latent(const json & inst, int k, int n_embd) {
    const std::string s = jstr(inst, "latent_b64");
    const std::vector<float> flat = unb64(s);
    if ((int) flat.size() != k * n_embd) {
        throw std::runtime_error("inject_eval: latent payload has " + std::to_string(flat.size()) +
                                 " floats; expected " + std::to_string(k * n_embd));
    }
    std::vector<std::vector<float>> out;
    out.reserve((size_t) k);
    for (int i = 0; i < k; ++i) {
        out.emplace_back(flat.begin() + (size_t) i * n_embd,
                         flat.begin() + (size_t) (i + 1) * n_embd);
    }
    return out;
}

static double max_abs_diff(const Logits & a, const Logits & b) {
    if (a.size() != b.size()) return INFINITY;
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, (double) std::fabs(a[i] - b[i]));
    }
    return m;
}

static json run_inject(Eng & e, const Args & a, const std::vector<json> & rows) {
    const int k = std::max(1, a.k_latent);
    json out;
    out["mode"]      = "inject_eval";
    out["n_embd"]    = e.n_embd;
    out["k_latent"]  = k;
    out["instances"] = json::array();

    std::unordered_map<llama_token, std::vector<float>> embd_cache;
    auto embed_cached = [&](llama_token t) -> const std::vector<float> & {
        auto it = embd_cache.find(t);
        if (it == embd_cache.end()) {
            it = embd_cache.emplace(t, embed_one(e, t)).first;
        }
        return it->second;
    };

    llama_adapter_lora * adapter = nullptr;
    float scale = a.lora_scale;
    if (!a.lora.empty()) {
        adapter = llama_adapter_lora_init(e.model, a.lora.c_str());
        if (!adapter) throw std::runtime_error("inject_eval: could not load LoRA " + a.lora);
    }

    auto apply_lora = [&](llama_adapter_lora * ad) -> int {
        if (ad) return llama_set_adapters_lora(e.ctx, &ad, 1, &scale);
        return llama_set_adapters_lora(e.ctx, nullptr, 0, nullptr);
    };

    if (adapter) {
        const std::string control_text =
            "The ledger reports code K7Q2 region Nord severity high checksum 8841.\n";
        const Toks control = tokenize(e.vocab, control_text, false, true);
        auto run_control = [&](bool attached) -> Logits {
            clear_mem(e);
            if (apply_lora(attached ? adapter : nullptr) != 0) {
                throw std::runtime_error("inject_eval: llama_set_adapters_lora failed");
            }
            return prefill_tokens(e, 1, 0, control, true);
        };
        Logits l0 = run_control(false);
        Logits l1 = run_control(true);
        Logits l2 = run_control(false);
        const double drift  = max_abs_diff(l2, l0);
        const double effect = max_abs_diff(l1, l0);
        out["lora_hot_swap_ok"]              = (effect > 0.0) && (drift == 0.0);
        out["lora_post_detach_max_logit_diff"] = drift;
        out["lora_attached_logit_delta"]     = effect;
        apply_lora(nullptr);
    }

    int correct = 0, total = 0;
    for (const json & r : rows) {
        const std::string id       = jstr(r, "id");
        const std::string question = jstr(r, "question");
        const std::string expected = jstr(r, "expected");
        const auto latent = parse_latent(r, k, e.n_embd);

        const std::string prefix = jstr(r, "inject_prefix", "<latent_post>\n");
        const std::string suffix = jstr(r, "inject_suffix", "\n</latent_post>\nQuestion: " + question + "\nAnswer:");
        const Toks pre = tokenize(e.vocab, prefix, false, true);
        const Toks suf = tokenize(e.vocab, suffix, false, true);
        std::vector<float> latent_flat;
        latent_flat.reserve((size_t) k * e.n_embd);
        for (const auto & v : latent) latent_flat.insert(latent_flat.end(), v.begin(), v.end());

        clear_mem(e);
        if (adapter && apply_lora(adapter) != 0) throw std::runtime_error("inject_eval: could not attach LoRA");
        prefill_tokens(e, 0, 0, pre, false);
        prefill_embd(e, 0, (llama_pos) pre.size(), latent_flat, k, false);
        Logits l = prefill_tokens(e, 0, (llama_pos) (pre.size() + k), suf, true);
        const int n_tokens = (int) pre.size() + k + (int) suf.size();
        Gen ans = greedy(e, 0, (llama_pos) n_tokens, std::move(l), a.answer_steps, true);
        if (adapter) apply_lora(nullptr);

        const bool ok = norm_answer(ans.text) == norm_answer(expected);
        if (ok) ++correct;
        ++total;

        json inst;
        inst["id"]       = id;
        inst["answer"]   = ans.text;
        inst["expected"] = expected;
        inst["correct"]  = ok;
        inst["n_tokens"] = n_tokens;
        out["instances"].push_back(std::move(inst));
    }

    out["accuracy"] = total ? (double) correct / (double) total : 0.0;
    out["total"]    = total;
    if (adapter) {
        apply_lora(nullptr);
        llama_adapter_lora_free(adapter);
    }
    return out;
}

static json run_dump_embd(Eng & e, const std::string & csv) {
    Toks toks;
    size_t p = 0;
    while (p <= csv.size()) {
        const size_t q = csv.find(',', p);
        const std::string s = csv.substr(p, q == std::string::npos ? std::string::npos : q - p);
        if (!s.empty()) toks.push_back((llama_token) std::atoi(s.c_str()));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    json out;
    out["mode"]    = "dump-tok-embd";
    out["n_embd"]  = e.n_embd;
    out["vectors"] = json::array();
    std::vector<float> all;
    std::vector<int> ids;
    for (llama_token t : toks) {
        std::vector<float> v = embed_one(e, t);
        all.insert(all.end(), v.begin(), v.end());
        ids.push_back((int) t);
        json j;
        j["token"]   = (int) t;
        j["piece"]   = piece(e.vocab, t);
        j["embd_b64"] = b64(v);
        out["vectors"].push_back(std::move(j));
    }
    out["tokens"]    = ids;
    out["embd_b64"] = b64(all);
    out["shape"]     = json::array({(int) toks.size(), e.n_embd});
    return out;
}

// ---------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------
static void usage() {
    std::fprintf(stderr,
        "neuralese_cli --model M.gguf --mode extract|english_baseline|inject_eval|dump-tok-embd\n"
        "  --input PATH        JSONL input (extract, english_baseline, inject_eval)\n"
        "  --out PATH          also write the JSON result to PATH\n"
        "  --k-latent N        continuous <latent_post> rows (default 4)\n"
        "  --n-ctx N --n-seq N --n-batch N --n-ubatch N --threads N\n"
        "  --n-gen N           sender report token budget (default 48)\n"
        "  --answer-steps N    receiver greedy token budget (default 24)\n"
        "  --lora PATH         attach a GGUF LoRA adapter for inject_eval\n"
        "  --lora-scale S      adapter scale (default 1.0)\n"
        "  --tokens a,b,c      token ids for dump-tok-embd\n"
        "  -h, --help          this text\n");
}

static Args parse_args(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--model") a.model = nx();
        else if (arg == "--mode") a.mode = nx();
        else if (arg == "--input") a.input = nx();
        else if (arg == "--out") a.out = nx();
        else if (arg == "--tokens") a.tokens = nx();
        else if (arg == "--lora") a.lora = nx();
        else if (arg == "--k-latent") a.k_latent = std::atoi(nx().c_str());
        else if (arg == "--n-ctx") a.n_ctx = std::atoi(nx().c_str());
        else if (arg == "--n-seq") a.n_seq = std::atoi(nx().c_str());
        else if (arg == "--n-batch") a.n_batch = std::atoi(nx().c_str());
        else if (arg == "--n-ubatch") a.n_ubatch = std::atoi(nx().c_str());
        else if (arg == "--threads") a.threads = std::atoi(nx().c_str());
        else if (arg == "--n-gen") a.n_gen = std::atoi(nx().c_str());
        else if (arg == "--answer-steps") a.answer_steps = std::atoi(nx().c_str());
        else if (arg == "--lora-scale") a.lora_scale = (float) std::atof(nx().c_str());
        else if (arg == "--help" || arg == "-h") a.help = true;
        else throw std::runtime_error("unknown argument " + arg);
    }
    return a;
}

static std::vector<json> read_jsonl(const std::string & path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("could not open " + path);
    std::vector<json> out;
    std::string line;
    int line_no = 0;
    while (std::getline(f, line)) {
        ++line_no;
        if (trim(line).empty()) continue;
        try {
            out.push_back(json::parse(line));
        } catch (const std::exception & ex) {
            throw std::runtime_error("bad JSON on " + path + ":" + std::to_string(line_no) +
                                     ": " + ex.what());
        }
    }
    return out;
}

} // namespace neuralese

int main(int argc, char ** argv) {
    using namespace neuralese;
    Args a;
    try {
        a = parse_args(argc, argv);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "neuralese: %s\n", ex.what());
        usage();
        return 2;
    }
    if (a.help) {
        usage();
        return 0;
    }
    if (a.model.empty()) {
        std::fprintf(stderr, "neuralese: --model is required\n");
        usage();
        return 2;
    }

    std::vector<json> rows;
    try {
        if (a.mode != "dump-tok-embd" && !a.input.empty()) rows = read_jsonl(a.input);
        if (a.mode != "dump-tok-embd" && a.input.empty()) {
            throw std::runtime_error("--input is required for mode " + a.mode);
        }
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "neuralese: %s\n", ex.what());
        return 2;
    }

    llama_backend_init();
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.load_mode    = LLAMA_LOAD_MODE_NONE;   // use_mmap = false
    mp.use_extra_bufts = false;

    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "neuralese: model load failed: %s\n", a.model.c_str());
        llama_backend_free();
        return 1;
    }

    int rc = 0;
    json result;
    {
        Eng e;
        e.model = model;
        try {
            open_ctx(e, a);
            if (a.mode == "extract") {
                result = run_extract(e, a, rows);
            } else if (a.mode == "english_baseline") {
                result = run_english(e, a, rows);
            } else if (a.mode == "inject_eval") {
                result = run_inject(e, a, rows);
            } else if (a.mode == "dump-tok-embd") {
                result = run_dump_embd(e, a.tokens);
            } else {
                throw std::runtime_error("unknown mode " + a.mode);
            }
            result["model"]      = std::filesystem::path(a.model).filename().string();
            result["n_gpu_layers"] = 999;
            result["use_mmap"]   = false;
        } catch (const std::exception & ex) {
            std::fprintf(stderr, "neuralese: %s\n", ex.what());
            result = json{{"mode", a.mode}, {"error", ex.what()}};
            rc = 1;
        }
    }

    const std::string text = result.dump(2, ' ', false, json::error_handler_t::replace);
    std::cout << text << "\n";
    std::cout.flush();
    if (!a.out.empty()) {
        std::ofstream f(a.out, std::ios::binary | std::ios::trunc);
        if (f) f << text << "\n";
        else std::fprintf(stderr, "neuralese: could not write %s\n", a.out.c_str());
    }

    llama_model_free(model);
    llama_backend_free();
    return rc;
}
