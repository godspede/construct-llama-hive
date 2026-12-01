// kvsplice: does splicing per-document KV caches into one context match a full sequential prefill?  Inkling 2 Mini on llama.cpp.
//
//   kvsplice --model M.gguf --mode gate|relocation|splice|template --in cases.jsonl --out result.jsonl [--threads N] [--n-batch N]
//            [--n-ubatch N] [--ngen N] [--no-swa-full] [--ctx-pad N] [--fa | --no-fa] [--ctk f16|q8_0|q4_0] [--ctv f16|q8_0|q4_0] [--no-mmap]
//
// Every input line is one JSON case, every output line one JSON result (see run.py for the case builders and the summary).
// Sequences: 0 is the joined/answering sequence; document j of a splice case is prefilled in sequence j+1.
// The mode functions are written for Inkling's hybrid memory (iSWA attention cells + one conv state per sequence); see NOTES in run.py's docstring.
#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using Toks = std::vector<llama_token>;
using Logits = std::vector<float>;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Args {
    std::string model, mode, in, out;
    int threads  = 8;
    int n_batch  = 2048;
    int n_ubatch = 512;
    int ngen     = 16;
    bool swa_full = true;
    int ctx_pad  = 256;
    int flash_attn = -1;
    std::string ctk = "f16";
    std::string ctv = "f16";
    bool no_mmap = false;
};

struct Eng {
    llama_model *       model = nullptr;
    llama_context *     ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t      mem   = nullptr;
    int n_vocab = 0;
    int n_batch = 0;
    ~Eng() {
        if (ctx) llama_free(ctx);
    }
};

static Args A;
static llama_model * g_model = nullptr;
static std::string g_tmpl;
static int g_ngl = 0;

static enum ggml_type parse_kv_type(const std::string & s) {
    if (s == "f16")  return GGML_TYPE_F16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    throw std::runtime_error("unknown kv type " + s + " (expected f16|q8_0|q4_0)");
}

static void open_ctx(Eng & e, int n_ctx, int n_seq) {
    if (e.ctx) { llama_free(e.ctx); e.ctx = nullptr; }
    llama_context_params cp = llama_context_default_params();
    n_ctx = ((n_ctx + A.ctx_pad - 1) / A.ctx_pad) * A.ctx_pad;
    cp.n_ctx = n_ctx;
    cp.n_batch = A.n_batch;
    cp.n_ubatch = A.n_ubatch;
    cp.n_seq_max = n_seq;
    cp.n_threads = A.threads;
    cp.n_threads_batch = A.threads;
    cp.swa_full = A.swa_full;
    cp.kv_unified = true;   // one buffer: a sequence copy shares cells instead of duplicating them
    const bool use_fa = (A.flash_attn == 1) || (A.flash_attn < 0 && g_ngl != 0);
    cp.flash_attn_type = use_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = parse_kv_type(A.ctk);
    cp.type_v = parse_kv_type(A.ctv);
    e.ctx = llama_init_from_model(g_model, cp);
    if (!e.ctx) throw std::runtime_error("llama_init_from_model failed");
    e.model = g_model;
    e.vocab = llama_model_get_vocab(g_model);
    e.mem = llama_get_memory(e.ctx);
    e.n_vocab = llama_vocab_n_tokens(e.vocab);
    e.n_batch = A.n_batch;
}

// one run of consecutive tokens of one sequence
struct Seg {
    int seq;
    int pos0;
    const llama_token * t;
    int n;
    bool want_last;   // return the logits of the last token of this segment
};

// Decode several segments in parallel: each batch holds the next slice of every segment (so one batch mixes sequences).
// Returns the logits of the last token of the first segment with want_last.
static Logits decode_segs(Eng & e, const std::vector<Seg> & segs) {
    Logits out;
    llama_batch b = llama_batch_init(e.n_batch, 0, 1);
    const int ns = (int) segs.size();
    const int slice = std::max(1, e.n_batch / std::max(1, ns));
    int off = 0;
    bool more = true;
    bool got = false;
    while (more) {
        more = false;
        b.n_tokens = 0;
        int want_idx = -1;
        for (int s = 0; s < ns; ++s) {
            const Seg & g = segs[s];
            const int hi = std::min(g.n, off + slice);
            for (int i = off; i < hi; ++i) {
                const int k = b.n_tokens++;
                b.token[k] = g.t[i];
                b.pos[k] = g.pos0 + i;
                b.n_seq_id[k] = 1;
                b.seq_id[k][0] = g.seq;
                const bool last = (i == g.n - 1) && g.want_last && !got;
                b.logits[k] = last ? 1 : 0;
                if (last) want_idx = k;
            }
            if (hi < g.n) more = true;
        }
        if (b.n_tokens > 0) {
            if (b.n_tokens > e.n_batch) { llama_batch_free(b); throw std::runtime_error("batch overflow"); }
            // a batch with no logits request still works; with one, the last-logits slot is want_idx
            const int rc = llama_decode(e.ctx, b);
            if (rc != 0) {
                llama_batch_free(b);
                throw std::runtime_error("llama_decode failed rc=" + std::to_string(rc));
            }
            if (want_idx >= 0) {
                const float * l = llama_get_logits_ith(e.ctx, want_idx);
                out.assign(l, l + e.n_vocab);
                got = true;
            }
        }
        off += slice;
    }
    llama_batch_free(b);
    llama_synchronize(e.ctx);
    return out;
}

static Logits decode_one(Eng & e, int seq, int pos0, const Toks & t, bool want = true) {
    return decode_segs(e, {Seg{seq, pos0, t.data(), (int) t.size(), want}});
}

static int argmax(const Logits & l) {
    return (int) (std::max_element(l.begin(), l.end()) - l.begin());
}

static std::vector<double> log_softmax(const Logits & l) {
    double m = *std::max_element(l.begin(), l.end());
    double s = 0;
    for (float x : l) s += std::exp((double) x - m);
    const double ls = m + std::log(s);
    std::vector<double> r(l.size());
    for (size_t i = 0; i < l.size(); ++i) r[i] = (double) l[i] - ls;
    return r;
}

// KL(p || q) of the softmax distributions, p the reference
static double kl_div(const Logits & p, const Logits & q) {
    const auto lp = log_softmax(p), lq = log_softmax(q);
    double kl = 0;
    for (size_t i = 0; i < lp.size(); ++i) kl += std::exp(lp[i]) * (lp[i] - lq[i]);
    return std::max(0.0, kl);
}

static double max_abs_diff(const Logits & p, const Logits & q) {
    double m = 0;
    for (size_t i = 0; i < p.size(); ++i) m = std::max(m, (double) std::fabs(p[i] - q[i]));
    return m;
}

static Toks tokenize(const llama_vocab * v, const std::string & s, bool add_special, bool parse_special) {
    Toks t(s.size() + 16);
    int n = llama_tokenize(v, s.c_str(), (int) s.size(), t.data(), (int) t.size(), add_special, parse_special);
    if (n < 0) {
        t.resize(-n);
        n = llama_tokenize(v, s.c_str(), (int) s.size(), t.data(), (int) t.size(), add_special, parse_special);
    }
    if (n < 0) throw std::runtime_error("tokenize failed");
    t.resize(n);
    return t;
}

static std::string piece(const llama_vocab * v, llama_token t) {
    char buf[256];
    int n = llama_token_to_piece(v, t, buf, sizeof buf, 0, false);
    if (n < 0) return "";
    return std::string(buf, n);
}

// The chat template as llama.cpp applies it: the user turn holds `\x01` where the documents go.  Returns head/tail text.
static void template_split(const std::string & question, std::string & head, std::string & tail) {
    const std::string marker = "[[DOCS]]";
    llama_chat_message msg{"user", nullptr};
    const std::string content = marker + question;
    msg.content = content.c_str();
    std::vector<char> buf(content.size() * 2 + 4096);
    int n = llama_chat_apply_template(g_tmpl.c_str(), &msg, 1, true, buf.data(), (int) buf.size());
    if (n > (int) buf.size()) {
        buf.resize(n + 16);
        n = llama_chat_apply_template(g_tmpl.c_str(), &msg, 1, true, buf.data(), (int) buf.size());
    }
    if (n < 0) throw std::runtime_error("llama_chat_apply_template rejected the model's template (rc=" + std::to_string(n) + ")");
    const std::string full(buf.data(), n);
    const size_t at = full.find(marker);
    if (at == std::string::npos) throw std::runtime_error("template lost the marker");
    head = full.substr(0, at);
    tail = full.substr(at + marker.size());
}

struct Prompt {
    Toks head;               // template prefix
    std::vector<Toks> docs;  // document tokens (head NOT included)
    Toks tail;               // question + template tail up to the assistant start
};

static Prompt build_prompt(const Eng & e, const json & c) {
    std::string h, t;
    if (c.contains("head_text")) {
        // the driver rendered the model's Jinja template (llama_chat_apply_template cannot: it only knows the built-in templates)
        h = c.at("head_text").get<std::string>();
        t = c.at("tail_text").get<std::string>();
    } else {
        template_split(c.at("question").get<std::string>(), h, t);
    }
    Prompt p;
    // the template text carries its own special tokens (BOS included), so parse them and add none
    p.head = tokenize(e.vocab, h, false, true);
    for (auto & d : c.at("docs")) p.docs.push_back(tokenize(e.vocab, d.get<std::string>(), false, false));
    p.tail = tokenize(e.vocab, t, false, true);
    return p;
}

static Toks cat(std::initializer_list<const Toks *> parts) {
    Toks r;
    for (auto * p : parts) r.insert(r.end(), p->begin(), p->end());
    return r;
}

struct Gen {
    Toks toks;
    std::string text;
    std::vector<Logits> logits;  // logits that chose each token (only when keep_all)
};

// greedy decode in sequence seq, starting at pos with the logits of the last prompt token
static Gen greedy(Eng & e, int seq, int pos, Logits l, int n, bool keep_all, bool stop_eog) {
    Gen g;
    for (int i = 0; i < n; ++i) {
        if (keep_all) g.logits.push_back(l);
        const llama_token t = argmax(l);
        if (stop_eog && llama_vocab_is_eog(e.vocab, t)) break;
        g.toks.push_back(t);
        g.text += piece(e.vocab, t);
        if (i + 1 < n) l = decode_one(e, seq, pos + i, {t});
    }
    return g;
}

static json toks_json(const Toks & t) {
    json j = json::array();
    for (auto x : t) j.push_back(x);
    return j;
}

// ---------------------------------------------------------------------------------------------------------------------
// splice: full sequential prefill, then documents prefilled apart (parallel, in their final positions) and joined
// ---------------------------------------------------------------------------------------------------------------------
static json run_splice(Eng & e, const json & c, bool gate) {
    const Prompt P = build_prompt(e, c);
    const int K = (int) P.docs.size();
    std::vector<int> Rs = c.value("R", std::vector<int>{0});
    const int ngen = gate ? 32 : A.ngen;

    // document segments, doc 0 carries the template head
    std::vector<Toks> segt(K);
    std::vector<int> off(K + 1, 0);
    for (int j = 0; j < K; ++j) {
        segt[j] = j == 0 ? cat({&P.head, &P.docs[0]}) : P.docs[j];
        off[j + 1] = off[j] + (int) segt[j].size();
    }
    const int total = off[K];
    json out;
    out["id"] = c.value("id", "");
    out["K"] = K;
    out["total_tokens"] = total;
    out["tail_tokens"] = (int) P.tail.size();
    out["seg_tokens"] = json(std::vector<int>(segt.size()));
    for (int j = 0; j < K; ++j) out["seg_tokens"][j] = (int) segt[j].size();
    const int max_r = Rs.empty() ? 0 : *std::max_element(Rs.begin(), Rs.end());
    const int repair_cells = std::max(0, K - 1) * std::max(0, max_r);
    open_ctx(e, total + repair_cells + (int) P.tail.size() + ngen + 64, K + 1);
    out["can_shift"] = llama_memory_can_shift(e.mem);

    // ---- full sequential prefill in sequence 0
    Toks all;
    for (int j = 0; j < K; ++j) all.insert(all.end(), segt[j].begin(), segt[j].end());
    double t0 = now_s();
    decode_one(e, 0, 0, all, false);
    const double t_full_docs = now_s() - t0;
    t0 = now_s();
    Logits fl = decode_one(e, 0, total, P.tail);
    const double t_full_tail = now_s() - t0;
    Gen fg = greedy(e, 0, total + (int) P.tail.size(), fl, ngen, gate, !gate);
    out["full"] = {{"text", fg.text}, {"tokens", toks_json(fg.toks)}, {"first_token", argmax(fl)},
                   {"t_prefill_s", t_full_docs}, {"t_tail_s", t_full_tail}};
    llama_memory_seq_rm(e.mem, 0, -1, -1);

    // ---- each document in its own sequence, at the positions it will finally occupy, all in one parallel batch
    std::vector<Seg> segs;
    for (int j = 0; j < K; ++j) segs.push_back(Seg{j + 1, off[j], segt[j].data(), (int) segt[j].size(), false});
    t0 = now_s();
    decode_segs(e, segs);
    const double t_docs = now_s() - t0;
    out["t_docs_parallel_s"] = t_docs;

    json runs = json::array();
    Logits first_logits;
    for (size_t ri = 0; ri < Rs.size(); ++ri) {
        const int R = Rs[ri];
        double t_cp = 0, t_rep = 0;
        llama_memory_seq_rm(e.mem, 0, -1, -1);
        // join in order.  A recurrent (conv) state is one per sequence, so the state seq 0 carries into document j is the one
        // copied from document j-1's own sequence; repair then re-reads the first R tokens of document j on top of it.
        for (int j = 0; j < K; ++j) {
            const int rr = j == 0 ? 0 : std::min(R, (int) segt[j].size());
            if (rr > 0) {
                const double a = now_s();
                decode_one(e, 0, off[j], Toks(segt[j].begin(), segt[j].begin() + rr), false);
                t_rep += now_s() - a;
            }
            const double a = now_s();
            llama_memory_seq_cp(e.mem, j + 1, 0, off[j] + rr, off[j + 1]);
            t_cp += now_s() - a;
        }
        const double a = now_s();
        Logits sl = decode_one(e, 0, total, P.tail);
        const double t_tail = now_s() - a;
        Gen sg = greedy(e, 0, total + (int) P.tail.size(), sl, ngen, gate, !gate);
        json r = {{"R", R}, {"text", sg.text}, {"tokens", toks_json(sg.toks)}, {"first_token", argmax(sl)},
                  {"kl_first", kl_div(fl, sl)}, {"top1_first", argmax(fl) == argmax(sl)},
                  {"max_logit_diff_first", max_abs_diff(fl, sl)},
                  {"t_copy_s", t_cp}, {"t_repair_s", t_rep}, {"t_tail_s", t_tail},
                  {"pos_max_seq0", llama_memory_seq_pos_max(e.mem, 0)}};
        if (gate) {
            double md = 0;
            const size_t n = std::min(fg.logits.size(), sg.logits.size());
            for (size_t i = 0; i < n; ++i) md = std::max(md, max_abs_diff(fg.logits[i], sg.logits[i]));
            r["max_logit_diff_all_steps"] = md;
            r["steps_compared"] = (int) n;
            r["identical_tokens"] = fg.toks == sg.toks;
        }
        if (ri == 0) first_logits = sl;
        runs.push_back(r);
    }
    // the joined run must not have disturbed the per-document sequences: redo the first R and compare
    if (Rs.size() > 1) {
        const int R = Rs[0];
        llama_memory_seq_rm(e.mem, 0, -1, -1);
        for (int j = 0; j < K; ++j) {
            const int rr = j == 0 ? 0 : std::min(R, (int) segt[j].size());
            if (rr > 0) decode_one(e, 0, off[j], Toks(segt[j].begin(), segt[j].begin() + rr), false);
            llama_memory_seq_cp(e.mem, j + 1, 0, off[j] + rr, off[j + 1]);
        }
        Logits again = decode_one(e, 0, total, P.tail);
        out["reuse_max_logit_diff"] = max_abs_diff(first_logits, again);
    }
    out["splice"] = runs;
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// relocation: one document, moved (seq_add) or re-prefilled at position p, against the same document after p tokens of filler
// ---------------------------------------------------------------------------------------------------------------------
static json run_relocation(Eng & e, const json & c) {
    const Prompt P = build_prompt(e, c);
    const Toks & D = P.docs.at(0);
    const int p = c.at("p").get<int>();
    auto filler = [&](const std::string & key) {
        Toks f = P.head;
        Toks body = tokenize(e.vocab, c.at(key).get<std::string>(), false, false);
        for (size_t i = 0; (int) f.size() < p && !body.empty(); ++i) f.push_back(body[i % body.size()]);
        f.resize(p);
        return f;
    };
    const Toks FA = filler("filler_a"), FB = filler("filler_b");
    const int nd = (int) D.size();
    open_ctx(e, p + nd + (int) P.tail.size() + 64, 3);
    json out = {{"id", c.value("id", "")}, {"p", p}, {"doc_tokens", nd}, {"tail_tokens", (int) P.tail.size()},
                {"can_shift", llama_memory_can_shift(e.mem)}};

    auto probe = [&]() { return decode_one(e, 0, p + nd, P.tail); };
    auto reset = [&]() { llama_memory_seq_rm(e.mem, 0, -1, -1); llama_memory_seq_rm(e.mem, 1, -1, -1); };

    // reference: the same filler kept in cache, document read after it
    reset();
    decode_one(e, 0, 0, FA, false);
    decode_one(e, 0, p, D, false);
    const Logits ref = probe();
    reset();
    decode_one(e, 0, 0, FA, false);
    decode_one(e, 0, p, D, false);
    const Logits ref2 = probe();
    out["ref_repeat_max_diff"] = max_abs_diff(ref, ref2);

    struct V { const char * name; Logits l; };
    std::vector<V> vs;

    // shifted: the document prefilled alone at 0, moved by p, joined behind the same filler
    reset();
    decode_one(e, 0, 0, FA, false);
    decode_one(e, 1, 0, D, false);
    llama_memory_seq_add(e.mem, 1, 0, -1, p);
    llama_memory_seq_cp(e.mem, 1, 0, p, p + nd);
    vs.push_back({"shifted_from_0", probe()});

    // alone at p: prefilled at position p with nothing before it (position without attention), joined behind the filler
    reset();
    decode_one(e, 0, 0, FA, false);
    decode_one(e, 1, p, D, false);
    llama_memory_seq_cp(e.mem, 1, 0, p, p + nd);
    vs.push_back({"alone_at_p", probe()});

    // unrelated filler: document read at p after other text
    reset();
    decode_one(e, 0, 0, FB, false);
    decode_one(e, 0, p, D, false);
    vs.push_back({"unrelated_filler", probe()});

    // no prefix at all: the document at 0, probe directly after it (positions differ; shown for scale)
    reset();
    decode_one(e, 0, 0, D, false);
    vs.push_back({"no_prefix_at_0", decode_one(e, 0, nd, P.tail)});

    json vj = json::array();
    for (auto & v : vs) {
        vj.push_back({{"variant", v.name}, {"kl", kl_div(ref, v.l)}, {"top1", argmax(ref) == argmax(v.l)},
                      {"max_logit_diff", max_abs_diff(ref, v.l)}, {"top1_token", argmax(v.l)}});
    }
    out["ref_top1_token"] = argmax(ref);
    out["variants"] = vj;
    return out;
}

static json run_template(Eng & e, const json & c) {
    std::string h, t;
    template_split(c.value("question", "QUESTION?"), h, t);
    Toks th = tokenize(e.vocab, h, false, true), tt = tokenize(e.vocab, t, false, true);
    return {{"template", g_tmpl}, {"head", h}, {"tail", t}, {"head_tokens", toks_json(th)}, {"tail_tokens", toks_json(tt)}};
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--model") A.model = nx();
        else if (a == "--mode") A.mode = nx();
        else if (a == "--in") A.in = nx();
        else if (a == "--out") A.out = nx();
        else if (a == "--threads") A.threads = atoi(nx().c_str());
        else if (a == "--n-batch") A.n_batch = atoi(nx().c_str());
        else if (a == "--n-ubatch") A.n_ubatch = atoi(nx().c_str());
        else if (a == "--ngen") A.ngen = atoi(nx().c_str());
        else if (a == "--ctx-pad") A.ctx_pad = atoi(nx().c_str());
        else if (a == "--no-swa-full") A.swa_full = false;
        else if (a == "--fa") A.flash_attn = 1;
        else if (a == "--no-fa") A.flash_attn = 0;
        else if (a == "--ctk") A.ctk = nx();
        else if (a == "--ctv") A.ctv = nx();
        else if (a == "--no-mmap") A.no_mmap = true;
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (A.model.empty() || A.mode.empty() || A.in.empty() || A.out.empty()) {
        fprintf(stderr, "usage: kvsplice --model M --mode gate|relocation|splice|template --in cases.jsonl --out out.jsonl\n");
        return 2;
    }
    try {
        parse_kv_type(A.ctk);
        parse_kv_type(A.ctv);
    } catch (const std::exception & ex) {
        fprintf(stderr, "%s\n", ex.what());
        return 2;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    g_ngl = getenv("KVSPLICE_NGL") ? atoi(getenv("KVSPLICE_NGL")) : 0;
    mp.n_gpu_layers = g_ngl;
    if (A.no_mmap) mp.load_mode = LLAMA_LOAD_MODE_NONE;
    // no weight repacking: it copies the whole 17.6 GB model into private memory instead of leaving it a file-backed mmap
    mp.use_extra_bufts = getenv("KVSPLICE_REPACK") != nullptr;
    g_model = llama_model_load_from_file(A.model.c_str(), mp);
    if (!g_model) { fprintf(stderr, "model load failed\n"); return 1; }
    const char * tp = llama_model_chat_template(g_model, nullptr);
    g_tmpl = tp ? tp : "";

    std::ifstream in(A.in);
    std::ofstream out(A.out, std::ios::app);
    std::string line;
    int rc = 0;
    Eng e;
    e.vocab = llama_model_get_vocab(g_model);
    e.n_vocab = llama_vocab_n_tokens(e.vocab);
    e.n_batch = A.n_batch;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        json res;
        const double t0 = now_s();
        try {
            const json c = json::parse(line);
            if (A.mode == "gate") res = run_splice(e, c, true);
            else if (A.mode == "splice") res = run_splice(e, c, false);
            else if (A.mode == "relocation") res = run_relocation(e, c);
            else if (A.mode == "template") {
                open_ctx(e, 256, 2);
                res = run_template(e, c);
            }
            else throw std::runtime_error("unknown mode " + A.mode);
        } catch (const std::exception & ex) {
            res = {{"error", ex.what()}};
            rc = 1;
        }
        res["mode"] = A.mode;
        try { res["meta"] = json::parse(line).value("meta", json::object()); } catch (...) {}
        res["wall_s"] = now_s() - t0;
        out << res.dump() << "\n";
        out.flush();
    }
    if (e.ctx) { llama_free(e.ctx); e.ctx = nullptr; }
    llama_model_free(g_model);
    llama_backend_free();
    return rc;
}
