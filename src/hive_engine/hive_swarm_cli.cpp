// SPDX-License-Identifier: Apache-2.0
// hive_swarm_cli -- Milestone M1: seed a hive and max out a four-slot swarm on one
// unified 512k hybrid iSWA context, then prove lossless zero-VRAM N-gram speculation.
//
//   hive_swarm_cli --model M.gguf --mode envelope [--n-ctx 524288] [--n-seq 8]
//                  [--ctk q4_0|q8_0|f16] [--ctv ...] [--swa-full]
//                  [--decode-steps 48] [--needle-steps 32]
//   hive_swarm_cli --model M.gguf --mode self-spec [--spec-ngram 3] [--spec-draft 6]
//                  [--n-gen 96]
//
// stdout carries exactly one JSON object; diagnostics go to stderr.

#include "hive_core.hpp"
#include "ggml-backend.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using json = nlohmann::json;

namespace hive {

// ---------------------------------------------------------------------------------------------
// llama.cpp plumbing
// ---------------------------------------------------------------------------------------------
ggml_type parse_kv_type(const std::string & s) {
    if (s == "f16")  return GGML_TYPE_F16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    throw std::runtime_error("unknown kv type " + s + " (expected f16|q8_0|q4_0)");
}

void open_ctx(Eng & e, const Args & a, unsigned n_ctx, unsigned n_seq) {
    if (e.ctx) {
        llama_free(e.ctx);
        e.ctx = nullptr;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = n_ctx;
    cp.n_batch           = a.n_batch;
    cp.n_ubatch          = a.n_ubatch;
    cp.n_seq_max         = n_seq;
    cp.n_rs_seq          = (a.mode == "self-spec") ? std::max(8, a.spec_draft + 4) : 0;
    cp.n_threads         = a.threads;
    cp.n_threads_batch   = a.threads;
    cp.swa_full          = a.swa_full;          // false => W=1024 iSWA ring eviction
    cp.kv_unified        = true;                 // one unified buffer across sequences
    cp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k            = parse_kv_type(a.ctk);
    cp.type_v            = parse_kv_type(a.ctv);
    e.ctx = llama_init_from_model(e.model, cp);
    if (!e.ctx) throw std::runtime_error("llama_init_from_model failed");
    e.vocab  = llama_model_get_vocab(e.model);
    e.n_vocab = llama_vocab_n_tokens(e.vocab);
    e.mem    = llama_get_memory(e.ctx);
    e.n_batch = a.n_batch;
}

Toks tokenize(const llama_vocab * v, const std::string & s, bool add_special, bool parse_special) {
    Toks t(s.size() + 16);
    int n = llama_tokenize(v, s.c_str(), (int) s.size(), t.data(), (int) t.size(),
                           add_special, parse_special);
    if (n < 0) {
        t.resize(-n);
        n = llama_tokenize(v, s.c_str(), (int) s.size(), t.data(), (int) t.size(),
                           add_special, parse_special);
    }
    if (n < 0) throw std::runtime_error("tokenize failed");
    t.resize(n);
    return t;
}

std::string piece(const llama_vocab * v, llama_token t) {
    char buf[512];
    int n = llama_token_to_piece(v, t, buf, sizeof buf, 0, false);
    if (n < 0) return "";
    return std::string(buf, n);
}

int argmax(const Logits & l) {
    return (int) (std::max_element(l.begin(), l.end()) - l.begin());
}

std::vector<Logits> decode_step(Eng & e,
                                const std::vector<int> & seqs,
                                const std::vector<llama_pos> & poss,
                                const std::vector<llama_token> & toks) {
    const int n = (int) toks.size();
    if ((int) seqs.size() != n || (int) poss.size() != n) {
        throw std::runtime_error("decode_step: mismatched sizes");
    }
    std::vector<Logits> out(n);
    if (n == 0) return out;

    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        b.token[i]        = toks[i];
        b.pos[i]          = poss[i];
        b.n_seq_id[i]     = 1;
        b.seq_id[i][0]    = seqs[i];
        b.logits[i]       = 1;
    }
    const int rc = llama_decode(e.ctx, b);
    if (rc != 0) {
        llama_batch_free(b);
        throw std::runtime_error("llama_decode failed rc=" + std::to_string(rc));
    }
    for (int i = 0; i < n; ++i) {
        const float * l = llama_get_logits_ith(e.ctx, i);
        out[i].assign(l, l + e.n_vocab);
    }
    llama_batch_free(b);
    return out;
}

std::vector<Logits> prefill_multi(Eng & e,
                                  const std::vector<int> & seqs,
                                  const std::vector<Toks> & prompts,
                                  bool want_last) {
    const int ns = (int) seqs.size();
    if ((int) prompts.size() != ns) throw std::runtime_error("prefill_multi: mismatched sizes");
    std::vector<Logits> out(ns);
    if (ns == 0) return out;

    std::vector<bool> got(ns, false);
    const int chunk = std::max(1, e.n_batch / std::max(1, ns));
    int off = 0;
    bool more = true;
    while (more) {
        more = false;
        llama_batch b = llama_batch_init(e.n_batch, 0, 1);
        b.n_tokens = 0;
        std::vector<int> want_idx(ns, -1);
        for (int i = 0; i < ns; ++i) {
            const int n = (int) prompts[i].size();
            const int hi = std::min(n, off + chunk);
            for (int k = off; k < hi; ++k) {
                const int bi = b.n_tokens++;
                b.token[bi]     = prompts[i][k];
                b.pos[bi]       = (llama_pos) k;
                b.n_seq_id[bi]  = 1;
                b.seq_id[bi][0] = seqs[i];
                const bool last = want_last && (k == n - 1) && !got[i];
                b.logits[bi]    = last ? 1 : 0;
                if (last) want_idx[i] = bi;
            }
            if (hi < n) more = true;
        }
        if (b.n_tokens > 0) {
            const int rc = llama_decode(e.ctx, b);
            if (rc != 0) {
                llama_batch_free(b);
                throw std::runtime_error("llama_decode during prefill failed rc=" + std::to_string(rc));
            }
            for (int i = 0; i < ns; ++i) {
                if (want_idx[i] < 0) continue;
                const float * l = llama_get_logits_ith(e.ctx, want_idx[i]);
                out[i].assign(l, l + e.n_vocab);
                got[i] = true;
            }
        }
        llama_batch_free(b);
        off += chunk;
    }
    llama_synchronize(e.ctx);
    return out;
}

int VramSampler::query() {
#ifdef _WIN32
    FILE * f = _popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", "r");
    if (!f) return -1;
    int v = -1;
    if (fscanf(f, "%d", &v) != 1) v = -1;
    _pclose(f);
    return v;
#else
    return -1;
#endif
}

void VramSampler::loop() {
    while (!stop_.load()) {
        const int v = query();
        if (v > peak_.load()) peak_.store(v);
        for (int i = 0; i < 10 && !stop_.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(75));
        }
    }
    const int v = query();
    if (v > peak_.load()) peak_.store(v);
}

VramSampler::~VramSampler() {
    stop();
}

void VramSampler::start() {
    stop_.store(false);
    peak_.store(0);
    th_ = std::thread([this] { loop(); });
}

void VramSampler::stop() {
    stop_.store(true);
    if (th_.joinable()) th_.join();
}

// ---------------------------------------------------------------------------------------------
// deterministic ledger contexts
// ---------------------------------------------------------------------------------------------
static const char * needle_word(int slot) {
    static const char * words[4] = {"BANANA", "ORCHID", "GRANITE", "TUNDRA"};
    return words[((slot % 4) + 4) % 4];
}

static std::string build_ledger_text(int slot, int entries) {
    static const char * ports[4] = {"Bergen", "Trondheim", "Aarhus", "Visby"};
    static const char * caps[4]  = {"Halvor", "Sigrid", "Leif", "Astrid"};
    std::string s;
    s.reserve((size_t) entries * 190 + 512);
    s += "Read the following shipping ledger carefully.\n\n";
    s += "ARCHIVE-NOTE: the verification word for this ledger is ";
    s += needle_word(slot);
    s += ".\n";
    for (int i = 0; i < entries; ++i) {
        char buf[512];
        const int code = 1000 + ((i + slot * 7 + 1) * 37) % 8999;
        const int wt   = 120 + ((i + slot * 11) * 19) % 400;
        const int bar  = 990 + ((i + slot * 5) * 7) % 35;
        std::snprintf(buf, sizeof buf,
            "Section %d: In archival records of northern shipping lanes, ledger entry %d "
            "records cargo weight %d tonnes departed port %s under captain %s with "
            "barometer %d hPa.\n",
            i + 2, code, wt, ports[(i + slot) % 4], caps[(i + slot * 3) % 4], bar);
        s += buf;
    }
    s += "\nQuestion: What is the verification word from the ARCHIVE-NOTE above? "
         "Reply with only that word.\nAnswer:";
    return s;
}

static std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

static bool contains_ci(const std::string & hay, const std::string & needle) {
    return to_lower_ascii(hay).find(to_lower_ascii(needle)) != std::string::npos;
}

// ---------------------------------------------------------------------------------------------
// self-spec: prompt-lookup / N-gram drafting
// ---------------------------------------------------------------------------------------------
static Toks ngram_draft(const Toks & ctx, int n, int k) {
    Toks out;
    const int len = (int) ctx.size();
    if (n <= 0 || k <= 0 || len < n + 1) return out;
    const int base = len - n;
    int match = -1;
    for (int j = base - 1; j >= 0; --j) {
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (ctx[j + i] != ctx[base + i]) { ok = false; break; }
        }
        if (ok) { match = j; break; }
    }
    if (match < 0) return out;
    const int start = match + n;
    const int take  = std::min(k, len - start);
    for (int i = 0; i < take; ++i) out.push_back(ctx[start + i]);
    return out;
}

struct Gen {
    Toks        toks;
    std::string text;
    double      wall = 0.0;
    int         decodes = 0;
    int         drafted = 0;
    int         accepted = 0;
    int         trims = 0;
    int         trim_failures = 0;
};

static Gen greedy_generate(Eng & e, int seq, llama_pos pos, Logits l, int n) {
    Gen g;
    const double t0 = now_s();
    for (int i = 0; i < n; ++i) {
        const llama_token t = (llama_token) argmax(l);
        g.toks.push_back(t);
        g.text += piece(e.vocab, t);
        if (llama_vocab_is_eog(e.vocab, t)) break;
        auto nx = decode_step(e, {seq}, {pos}, {t});
        ++g.decodes;
        ++pos;
        l = std::move(nx[0]);
    }
    llama_synchronize(e.ctx);
    g.wall = now_s() - t0;
    return g;
}

static Gen spec_generate(Eng & e, int seq, llama_pos pos, Logits l, Toks ctx,
                         int n, int ngram, int draft_max) {
    Gen g;
    const double t0 = now_s();
    while ((int) g.toks.size() < n) {
        const llama_token t = (llama_token) argmax(l);
        const int remain = n - (int) g.toks.size();

        if (llama_vocab_is_eog(e.vocab, t)) {
            g.toks.push_back(t);
            g.text += piece(e.vocab, t);
            break;
        }

        const Toks draft = ngram_draft(ctx, ngram, draft_max);
        int m = std::min((int) draft.size(), std::min(draft_max, remain));
        if (m >= 2 && draft[0] == t) {
            Toks f;
            f.reserve(m);
            f.push_back(t);
            for (int i = 1; i < m; ++i) f.push_back(draft[i]);

            std::vector<int>        seqs(m, seq);
            std::vector<llama_pos>  poss(m);
            for (int i = 0; i < m; ++i) poss[i] = pos + i;
            auto L = decode_step(e, seqs, poss, f);
            ++g.decodes;
            g.drafted += m;

            int a = 1;  // f[0] == t == argmax(l), always accepted
            for (int i = 2; i <= m; ++i) {
                if ((llama_token) argmax(L[i - 2]) == f[i - 1]) {
                    ++a;
                } else {
                    break;
                }
            }
            g.accepted += a;

            if (a < m) {
                ++g.trims;
                if (!llama_memory_seq_rm(e.mem, seq, pos + a, -1)) ++g.trim_failures;
            }

            bool stop = false;
            for (int i = 0; i < a; ++i) {
                g.toks.push_back(f[i]);
                g.text += piece(e.vocab, f[i]);
                ctx.push_back(f[i]);
                if (llama_vocab_is_eog(e.vocab, f[i])) { stop = true; break; }
            }
            // L[a-1] is the target distribution after the accepted prefix; its argmax
            // becomes the (free) next token on the following iteration.
            l = std::move(L[a - 1]);
            pos += a;
            if (stop) break;
            continue;
        }

        auto L = decode_step(e, {seq}, {pos}, {t});
        ++g.decodes;
        g.toks.push_back(t);
        g.text += piece(e.vocab, t);
        ctx.push_back(t);
        ++pos;
        l = std::move(L[0]);
    }
    llama_synchronize(e.ctx);
    g.wall = now_s() - t0;
    return g;
}

// Deterministic structured prompts: code, JSON and a shipping ledger.  Each ends at a point
// where repeating the preceding template is the natural greedy continuation, which is what
// prompt-lookup speculation feeds on.
static std::vector<std::pair<std::string, std::string>> structured_prompts() {
    std::vector<std::pair<std::string, std::string>> out;

    {
        // Code: a loop body made of identical fixed updates.  The prompt stops mid-line, so
        // the greedy continuation repeats the exact line the prompt lookup can draft.
        std::string s;
        s += "# Normalize every ledger row: each line applies the same fixed update.\n";
        s += "def normalize(rows):\n";
        s += "    for r in rows:\n";
        for (int i = 0; i < 48; ++i) {
            s += "        r.weight = r.weight * 2\n";
        }
        s += "        r.weight = ";
        out.emplace_back("code", std::move(s));
    }

    {
        // JSON: records differ only in the trailing id, so a draft from the previous record
        // matches the whole structural prefix of the next one.
        std::string s;
        s += "The ledger is serialized one record per line. Continue the JSON array with the "
             "next records, keeping the exact same key order and values.\n";
        s += "[\n";
        for (int i = 0; i < 48; ++i) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                "  {\"port\": \"Bergen\", \"weight\": 120, \"status\": \"ok\", \"id\": %d},\n",
                1000 + i);
            s += buf;
        }
        s += "  {\"port\": \"";
        out.emplace_back("json", std::move(s));
    }

    {
        // Ledger: every section has the same body, so the completion after "departed port "
        // is copied verbatim from the previous section.
        std::string s;
        s += "Continue the shipping ledger with the next sections in exactly the same form.\n\n";
        for (int i = 0; i < 48; ++i) {
            char buf[512];
            std::snprintf(buf, sizeof buf,
                "Section %d: In archival records of northern shipping lanes, ledger entry %d "
                "records cargo weight 120 tonnes departed port Bergen under captain Halvor "
                "with barometer 990 hPa.\n",
                i + 1, 1000 + i);
            s += buf;
        }
        s += "Section 49: In archival records of northern shipping lanes, ledger entry ";
        out.emplace_back("ledger", std::move(s));
    }

    return out;
}

// ---------------------------------------------------------------------------------------------
// envelope mode
// ---------------------------------------------------------------------------------------------
static json run_envelope(Eng & e, const Args & a) {
    const double wall0 = now_s();
    VramSampler sampler;
    sampler.start();

    const int slots = 4;
    std::vector<Toks>        prompts(slots);
    std::vector<std::string> needles(slots);
    for (int s = 0; s < slots; ++s) {
        int entries = 140;
        for (;;) {
            std::string text = build_ledger_text(s, entries);
            Toks t = tokenize(e.vocab, text, true, true);
            if ((int) t.size() > 2048 || entries > 900) {
                prompts[s] = std::move(t);
                needles[s] = needle_word(s);
                break;
            }
            entries += 40;
        }
        if ((int) prompts[s].size() <= 2048) {
            throw std::runtime_error("ledger slot " + std::to_string(s) +
                                     " did not exceed 2048 tokens");
        }
    }

    open_ctx(e, a, (unsigned) a.n_ctx, (unsigned) a.n_seq);

    std::vector<int> seqs(slots);
    for (int s = 0; s < slots; ++s) seqs[s] = s;

    // ---- concurrent prefill of the four slots in mixed batches
    const double tp0 = now_s();
    std::vector<Logits> cur = prefill_multi(e, seqs, prompts, true);
    llama_synchronize(e.ctx);
    const double tp1 = now_s();
    int prefill_tokens = 0;
    for (auto & p : prompts) prefill_tokens += (int) p.size();

    // ---- needle probe: every slot decodes concurrently from its own logits
    std::vector<Toks> out_toks(slots);
    std::vector<bool> active(slots, true);
    std::vector<llama_pos> pos(slots);
    for (int s = 0; s < slots; ++s) pos[s] = (llama_pos) prompts[s].size();

    for (int step = 0; step < a.needle_steps; ++step) {
        std::vector<int>       aseq;
        std::vector<llama_pos> apos;
        std::vector<llama_token> atok;
        for (int s = 0; s < slots; ++s) {
            if (!active[s]) continue;
            const llama_token t = (llama_token) argmax(cur[s]);
            out_toks[s].push_back(t);
            if (llama_vocab_is_eog(e.vocab, t)) {
                active[s] = false;
                continue;
            }
            aseq.push_back(s);
            apos.push_back(pos[s]);
            atok.push_back(t);
            ++pos[s];
        }
        if (aseq.empty()) break;
        auto nx = decode_step(e, aseq, apos, atok);
        for (size_t i = 0; i < aseq.size(); ++i) cur[aseq[i]] = std::move(nx[i]);
    }
    llama_synchronize(e.ctx);

    std::vector<std::string> needle_text(slots);
    std::vector<bool>        needle_hit(slots, false);
    for (int s = 0; s < slots; ++s) {
        for (llama_token t : out_toks[s]) needle_text[s] += piece(e.vocab, t);
        needle_hit[s] = contains_ci(needle_text[s], needles[s]);
    }

    // ---- one-slot decode throughput (seq 0 continues)
    const int steps = a.decode_steps;
    int dec1 = 0;
    const double t10 = now_s();
    for (int i = 0; i < steps; ++i) {
        const llama_token t = (llama_token) argmax(cur[0]);
        auto nx = decode_step(e, {0}, {pos[0]}, {t});
        ++pos[0];
        cur[0] = std::move(nx[0]);
        ++dec1;
    }
    llama_synchronize(e.ctx);
    const double t11 = now_s();

    // ---- four-slot aggregate decode throughput, one token per slot per step
    int dec4 = 0;
    const double t40 = now_s();
    for (int i = 0; i < steps; ++i) {
        std::vector<int>         aseq(slots);
        std::vector<llama_pos>   apos(slots);
        std::vector<llama_token> atok(slots);
        for (int s = 0; s < slots; ++s) {
            aseq[s] = s;
            apos[s] = pos[s];
            atok[s] = (llama_token) argmax(cur[s]);
        }
        auto nx = decode_step(e, aseq, apos, atok);
        for (int s = 0; s < slots; ++s) {
            cur[s] = std::move(nx[s]);
            ++pos[s];
        }
        dec4 += slots;
    }
    llama_synchronize(e.ctx);
    const double t41 = now_s();

    const double prefill_s = tp1 - tp0;
    const double decode1_s = t11 - t10;
    const double decode4_s = t41 - t40;
    const double prefill_tps = prefill_s > 0 ? prefill_tokens / prefill_s : 0.0;
    const double decode1_tps = decode1_s > 0 ? dec1 / decode1_s : 0.0;
    const double decode4_tps = decode4_s > 0 ? dec4 / decode4_s : 0.0;
    const double batch4_speedup = decode1_tps > 0 ? decode4_tps / decode1_tps : 0.0;

    int hits = 0;
    for (bool h : needle_hit) hits += h ? 1 : 0;

    sampler.stop();
    llama_synchronize(e.ctx);

    json r;
    r["mode"]            = "envelope";
    r["n_ctx"]           = a.n_ctx;
    r["n_ctx_opened"]    = (int) llama_n_ctx(e.ctx);
    r["n_ctx_seq"]       = (int) llama_n_ctx_seq(e.ctx);
    r["n_seq_max"]       = (int) llama_n_seq_max(e.ctx);
    r["slots"]           = slots;
    r["swa_full"]        = a.swa_full;
    r["kv_unified"]      = true;
    r["flash_attn"]      = "enabled";
    r["type_k"]          = a.ctk;
    r["type_v"]          = a.ctv;
    r["model_is_hybrid"] = llama_model_is_hybrid(e.model);
    r["n_swa"]           = (int) llama_model_n_swa(e.model);
    r["prompt_tokens"]   = json::array();
    for (auto & p : prompts) r["prompt_tokens"].push_back((int) p.size());
    r["prefill_tokens_total"] = prefill_tokens;
    r["prefill_s"]       = prefill_s;
    r["prefill_tps"]     = prefill_tps;
    r["needle_expected"] = json::array();
    r["needle_text"]     = json::array();
    r["needle_hits"]     = json::array();
    for (int s = 0; s < slots; ++s) {
        r["needle_expected"].push_back(needles[s]);
        r["needle_text"].push_back(needle_text[s]);
        r["needle_hits"].push_back(needle_hit[s]);
    }
    r["needle_accuracy"] = (double) hits / (double) slots;
    r["decode1_steps"]   = steps;
    r["decode1_tokens"]  = dec1;
    r["decode1_s"]       = decode1_s;
    r["decode1_tps"]     = decode1_tps;
    r["decode4_steps"]   = steps;
    r["decode4_tokens"]  = dec4;
    r["decode4_s"]       = decode4_s;
    r["decode4_tps"]     = decode4_tps;
    r["batch4_speedup"]  = batch4_speedup;
    r["peak_vram_mib"]   = sampler.peak();
    r["wall_s"]          = now_s() - wall0;
    return r;
}

// ---------------------------------------------------------------------------------------------
// self-spec mode
// ---------------------------------------------------------------------------------------------
static json run_self_spec(Eng & e, const Args & a) {
    const double wall0 = now_s();
    auto prompts = structured_prompts();

    std::vector<Toks> toks;
    toks.reserve(prompts.size());
    int max_prompt = 0;
    for (auto & p : prompts) {
        Toks t = tokenize(e.vocab, p.second, true, true);
        max_prompt = std::max(max_prompt, (int) t.size());
        toks.push_back(std::move(t));
    }

    int need = max_prompt + a.n_gen + a.spec_draft + 128;
    need = ((need + 4095) / 4096) * 4096;
    need = std::max(need, 8192);
    need = std::min(need, a.n_ctx);
    open_ctx(e, a, (unsigned) need, 1);

    auto reset = [&]() {
        if (!llama_memory_seq_rm(e.mem, 0, -1, -1)) {
            // A whole-sequence removal should always succeed; keep going if it does not.
            std::fprintf(stderr, "hive: warning: full seq_rm failed\n");
        }
    };

    // Warm the kernels once so baseline and spec see the same device state.
    {
        reset();
        auto wl = prefill_multi(e, {0}, {toks[0]}, true);
        greedy_generate(e, 0, (llama_pos) toks[0].size(), wl[0], 8);
    }

    json arr = json::array();
    double base_wall_total = 0.0;
    double spec_wall_total = 0.0;
    long base_tokens_total = 0;
    long spec_tokens_total = 0;
    long mismatch_total = 0;
    bool match_all = true;
    int  decodes_total = 0, drafted_total = 0, accepted_total = 0;
    int  trims_total = 0, trim_failures_total = 0;

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const std::string & name = prompts[pi].first;
        const Toks & P = toks[pi];

        reset();
        auto bl = prefill_multi(e, {0}, {P}, true);
        Gen base = greedy_generate(e, 0, (llama_pos) P.size(), bl[0], a.n_gen);

        reset();
        auto sl = prefill_multi(e, {0}, {P}, true);
        Gen spec = spec_generate(e, 0, (llama_pos) P.size(), sl[0], P,
                                 a.n_gen, a.spec_ngram, a.spec_draft);

        size_t nmin = std::min(base.toks.size(), spec.toks.size());
        long mismatch = (long) (std::max(base.toks.size(), spec.toks.size()) - nmin);
        for (size_t i = 0; i < nmin; ++i) {
            if (base.toks[i] != spec.toks[i]) ++mismatch;
        }
        const bool match = mismatch == 0 && base.toks.size() == spec.toks.size();
        match_all = match_all && match;
        mismatch_total += mismatch;
        base_wall_total += base.wall;
        spec_wall_total += spec.wall;
        base_tokens_total += (long) base.toks.size();
        spec_tokens_total += (long) spec.toks.size();
        decodes_total += spec.decodes;
        drafted_total += spec.drafted;
        accepted_total += spec.accepted;
        trims_total += spec.trims;
        trim_failures_total += spec.trim_failures;

        json j;
        j["name"]             = name;
        j["n_prompt"]         = (int) P.size();
        j["n_gen"]            = a.n_gen;
        j["baseline_tokens"]  = (int) base.toks.size();
        j["spec_tokens"]      = (int) spec.toks.size();
        j["tokens_match"]     = match;
        j["mismatch"]         = mismatch;
        j["baseline_s"]       = base.wall;
        j["spec_s"]           = spec.wall;
        j["speedup"]          = spec.wall > 0 ? base.wall / spec.wall : 0.0;
        j["baseline_tps"]     = base.wall > 0 ? (double) base.toks.size() / base.wall : 0.0;
        j["spec_tps"]         = spec.wall > 0 ? (double) spec.toks.size() / spec.wall : 0.0;
        j["spec_decodes"]     = spec.decodes;
        j["spec_drafted"]     = spec.drafted;
        j["spec_accepted"]    = spec.accepted;
        j["spec_trims"]       = spec.trims;
        j["spec_trim_failures"] = spec.trim_failures;
        j["baseline_text"]    = base.text;
        j["spec_text"]        = spec.text;
        arr.push_back(std::move(j));
    }

    const double speedup = spec_wall_total > 0 ? base_wall_total / spec_wall_total : 0.0;

    json r;
    r["mode"]             = "self-spec";
    r["n_ctx_opened"]     = (int) llama_n_ctx(e.ctx);
    r["n_seq_max"]        = (int) llama_n_seq_max(e.ctx);
    r["spec_ngram"]       = a.spec_ngram;
    r["spec_draft"]       = a.spec_draft;
    r["n_gen"]            = a.n_gen;
    r["prompts"]          = std::move(arr);
    r["baseline_tokens_total"] = base_tokens_total;
    r["spec_tokens_total"]     = spec_tokens_total;
    r["baseline_wall_total"]   = base_wall_total;
    r["spec_wall_total"]       = spec_wall_total;
    r["spec_exact_match"]      = match_all;
    r["spec_mismatch_total"]   = mismatch_total;
    r["spec_speedup"]          = speedup;
    r["spec_decodes_total"]    = decodes_total;
    r["spec_drafted_total"]    = drafted_total;
    r["spec_accepted_total"]   = accepted_total;
    r["spec_accept_rate"]      = drafted_total > 0 ? (double) accepted_total / (double) drafted_total : 0.0;
    r["spec_trims_total"]      = trims_total;
    r["spec_trim_failures_total"] = trim_failures_total;
    r["wall_s"]                = now_s() - wall0;
    return r;
}

// ---------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------
static void print_usage() {
    std::fprintf(stderr,
        "hive_swarm_cli --model M.gguf --mode envelope|self-spec [options]\n"
        "\n"
        "  --model PATH        GGUF model path (required)\n"
        "  --mode MODE         envelope | self-spec (default: envelope)\n"
        "  --out PATH          also write the JSON result to PATH\n"
        "  --n-ctx N           envelope context size (default 524288)\n"
        "  --n-seq N           n_seq_max (default 8)\n"
        "  --cold-moe-layers N prelude+coda MoE layers on CPU (-1 => 10 at >=256k, 0 => VRAM)\n"
        "  --ctk T --ctv T     KV type: q4_0 | q8_0 | f16 (default q4_0)\n"
        "  --swa-full          full-size SWA cache (default: false = iSWA ring)\n"
        "  --threads N         CPU threads (default 8)\n"
        "  --n-batch N         logical batch (default 2048)\n"
        "  --n-ubatch N        physical batch (default 512)\n"
        "  --decode-steps N    envelope decode timing steps (default 48)\n"
        "  --needle-steps N    envelope needle probe tokens (default 32)\n"
        "  --spec-ngram N      N-gram order for self-spec (default 3)\n"
        "  --spec-draft K      max draft tokens (default 6)\n"
        "  --n-gen N           tokens generated per self-spec prompt (default 96)\n"
        "  -h, --help          this text\n");
}

static Args parse_args(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + arg);
            }
            return argv[++i];
        };
        if (arg == "--model") a.model = nx();
        else if (arg == "--mode") a.mode = nx();
        else if (arg == "--out") a.out = nx();
        else if (arg == "--threads") a.threads = std::atoi(nx().c_str());
        else if (arg == "--n-batch") a.n_batch = std::atoi(nx().c_str());
        else if (arg == "--n-ubatch") a.n_ubatch = std::atoi(nx().c_str());
        else if (arg == "--n-ctx") a.n_ctx = std::atoi(nx().c_str());
        else if (arg == "--n-seq") a.n_seq = std::atoi(nx().c_str());
        else if (arg == "--cold-moe-layers") a.cold_moe_layers = std::atoi(nx().c_str());
        else if (arg == "--n-gen") a.n_gen = std::atoi(nx().c_str());
        else if (arg == "--spec-ngram") a.spec_ngram = std::atoi(nx().c_str());
        else if (arg == "--spec-draft") a.spec_draft = std::atoi(nx().c_str());
        else if (arg == "--decode-steps") a.decode_steps = std::atoi(nx().c_str());
        else if (arg == "--needle-steps") a.needle_steps = std::atoi(nx().c_str());
        else if (arg == "--ctk") a.ctk = nx();
        else if (arg == "--ctv") a.ctv = nx();
        else if (arg == "--swa-full") a.swa_full = true;
        else if (arg == "--help" || arg == "-h") a.help = true;
        else throw std::runtime_error("unknown argument " + arg);
    }
    return a;
}

} // namespace hive

int main(int argc, char ** argv) {
    using namespace hive;
    Args a;
    try {
        a = parse_args(argc, argv);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "hive: %s\n", ex.what());
        print_usage();
        return 2;
    }
    if (a.help) {
        print_usage();
        return 0;
    }
    if (a.model.empty()) {
        std::fprintf(stderr, "hive: --model is required\n");
        print_usage();
        return 2;
    }
    try {
        parse_kv_type(a.ctk);
        parse_kv_type(a.ctv);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "hive: %s\n", ex.what());
        return 2;
    }

    llama_backend_init();
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;                    // full offload for attention, conv, loop core, coda
    mp.load_mode    = LLAMA_LOAD_MODE_NONE;  // use_mmap = false
    mp.use_extra_bufts = false;              // no private weight repacking
    const int cold_moe = a.cold_moe_layers < 0
                             ? (a.n_ctx >= 262144 ? (a.n_seq <= 5 ? 6 : 10) : 0)
                             : std::max(0, a.cold_moe_layers);
    const std::vector<int> cold_layers = select_cold_moe_layers(cold_moe);
    std::vector<std::string> ov_patterns;
    std::vector<llama_model_tensor_buft_override> ov_list;
    if (!cold_layers.empty() && a.n_ctx >= 262144) {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_buffer_type_t cpu_buft = cpu_dev ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
        if (cpu_buft) {
            for (int il : cold_layers) {
                ov_patterns.push_back("blk\\." + std::to_string(il) + "\\.ffn_.*_exps\\.weight");
            }
            for (const auto & pat : ov_patterns) {
                ov_list.push_back({pat.c_str(), cpu_buft});
            }
            ov_list.push_back({nullptr, nullptr});
            mp.tensor_buft_overrides = ov_list.data();
        }
    }

    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "hive: model load failed: %s\n", a.model.c_str());
        llama_backend_free();
        return 1;
    }

    int rc = 0;
    json result;
    {
        Eng e;
        e.model = model;
        e.vocab = llama_model_get_vocab(model);
        e.n_vocab = llama_vocab_n_tokens(e.vocab);
        e.n_batch = a.n_batch;
        try {
            if (a.mode == "envelope") {
                result = run_envelope(e, a);
            } else if (a.mode == "self-spec") {
                result = run_self_spec(e, a);
            } else {
                throw std::runtime_error("unknown mode " + a.mode);
            }
            result["model"] = a.model;
            result["n_gpu_layers"] = 999;
            result["load_mode"] = "none";
            result["use_mmap"] = false;
            result["cold_moe_layers"] = cold_moe;
            result["cold_moe_layers_cpu"] = cold_layers;
        } catch (const std::exception & ex) {
            std::fprintf(stderr, "hive: %s\n", ex.what());
            result = json{{"mode", a.mode}, {"error", ex.what()}};
            rc = 1;
        }
        if (e.ctx) {
            llama_free(e.ctx);
            e.ctx = nullptr;
        }
    }

    const std::string text = result.dump(2);
    std::cout << text << "\n";
    std::cout.flush();
    if (!a.out.empty()) {
        std::ofstream f(a.out, std::ios::binary | std::ios::trunc);
        if (f) {
            f << text << "\n";
        } else {
            std::fprintf(stderr, "hive: could not write %s\n", a.out.c_str());
        }
    }

    llama_model_free(model);
    llama_backend_free();
    return rc;
}
