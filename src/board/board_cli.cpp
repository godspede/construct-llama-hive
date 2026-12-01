// SPDX-License-Identifier: Apache-2.0
// board_cli -- M4 shared Lamport-DAG Board_KV.
//
//   board_cli --model M.gguf --mode board_kv [--n-workers 4] [--tasks 12]
//             [--n-ctx 524288] [--ctk q4_0] [--ctv q4_0] [--gen 24]
//   board_cli --model M.gguf --mode text_bus [same options]
//
// stdout carries exactly one JSON object; diagnostics go to stderr.

#include "board_kv.hpp"
#include "ggml-backend.h"

#include <nlohmann/json.hpp>

#include <cctype>
#include <cmath>
#include <fstream>
#include <iostream>

using json = nlohmann::json;

namespace board {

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
    cp.n_ctx           = n_ctx;
    cp.n_batch         = a.n_batch;
    cp.n_ubatch        = a.n_ubatch;
    cp.n_seq_max       = n_seq;
    cp.n_rs_seq        = 0;                 // no recurrent rollback snapshots
    cp.n_threads       = a.threads;
    cp.n_threads_batch = a.threads;
    cp.swa_full        = a.swa_full;
    cp.kv_unified      = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k          = parse_kv_type(a.ctk);
    cp.type_v          = parse_kv_type(a.ctv);
    e.ctx = llama_init_from_model(e.model, cp);
    if (!e.ctx) throw std::runtime_error("llama_init_from_model failed");
    e.vocab   = llama_model_get_vocab(e.model);
    e.n_vocab = llama_vocab_n_tokens(e.vocab);
    e.mem     = llama_get_memory(e.ctx);
    e.n_batch = a.n_batch;
}

Toks tokenize(const llama_vocab * v, const std::string & s, bool add_special,
              bool parse_special) {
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
        b.token[i]     = toks[i];
        b.pos[i]       = poss[i];
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = seqs[i];
        b.logits[i]    = 1;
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

void prefill_at(Eng & e, int seq, llama_pos start, const Toks & toks) {
    const int total = (int) toks.size();
    int off = 0;
    while (off < total) {
        const int n = std::min(e.n_batch, total - off);
        llama_batch b = llama_batch_init(n, 0, 1);
        b.n_tokens = n;
        for (int k = 0; k < n; ++k) {
            b.token[k]     = toks[off + k];
            b.pos[k]       = start + off + k;
            b.n_seq_id[k]  = 1;
            b.seq_id[k][0] = seq;
            b.logits[k]    = 0;
        }
        const int rc = llama_decode(e.ctx, b);
        llama_batch_free(b);
        if (rc != 0) {
            throw std::runtime_error("llama_decode prefill_at failed rc=" +
                                     std::to_string(rc));
        }
        off += n;
    }
    llama_synchronize(e.ctx);
}

Logits prefill_at_last(Eng & e, int seq, llama_pos start, const Toks & toks) {
    const int total = (int) toks.size();
    if (total == 0) throw std::runtime_error("prefill_at_last: empty prompt");
    Logits out;
    int off = 0;
    while (off < total) {
        const int n = std::min(e.n_batch, total - off);
        llama_batch b = llama_batch_init(n, 0, 1);
        b.n_tokens = n;
        int last_ith = -1;
        for (int k = 0; k < n; ++k) {
            const int gi = off + k;
            const bool last = (gi == total - 1);
            b.token[k]     = toks[gi];
            b.pos[k]       = start + gi;
            b.n_seq_id[k]  = 1;
            b.seq_id[k][0] = seq;
            b.logits[k]    = last ? 1 : 0;
            if (last) last_ith = k;
        }
        const int rc = llama_decode(e.ctx, b);
        if (rc != 0) {
            llama_batch_free(b);
            throw std::runtime_error("llama_decode prefill_at_last failed rc=" +
                                     std::to_string(rc));
        }
        if (last_ith >= 0) {
            const float * l = llama_get_logits_ith(e.ctx, last_ith);
            out.assign(l, l + e.n_vocab);
        }
        llama_batch_free(b);
        off += n;
    }
    llama_synchronize(e.ctx);
    if (out.empty()) throw std::runtime_error("prefill_at_last: no logits");
    return out;
}

std::vector<Logits> prefill_multi_at(Eng & e,
                                     const std::vector<int> & seqs,
                                     const std::vector<Toks> & prompts,
                                     const std::vector<llama_pos> & starts,
                                     bool want_last) {
    const int ns = (int) seqs.size();
    if ((int) prompts.size() != ns || (int) starts.size() != ns) {
        throw std::runtime_error("prefill_multi_at: mismatched sizes");
    }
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
            const int n  = (int) prompts[i].size();
            const int hi = std::min(n, off + chunk);
            for (int k = off; k < hi; ++k) {
                const int bi = b.n_tokens++;
                b.token[bi]     = prompts[i][k];
                b.pos[bi]       = starts[i] + k;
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
                throw std::runtime_error(
                    "llama_decode during prefill_multi_at failed rc=" +
                    std::to_string(rc));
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

VramSampler::~VramSampler() { stop(); }

void VramSampler::start() {
    stop_.store(false);
    peak_.store(0);
    th_ = std::thread([this] { loop(); });
}

void VramSampler::stop() {
    stop_.store(true);
    if (th_.joinable()) th_.join();
}

VirtualBand::VirtualBand(llama_pos start, llama_pos end, llama_pos reserve) {
    if (start < 0 || end <= start) {
        throw std::runtime_error("invalid board band");
    }
    if (reserve < 0 || reserve >= end - start) {
        throw std::runtime_error("board reserve does not fit the band");
    }
    next_  = start;
    limit_ = end - reserve;
}

bool VirtualBand::allocate(int n_tokens, llama_pos & b0, llama_pos & b1) {
    if (n_tokens <= 0) {
        throw std::runtime_error("board post must encode at least one token");
    }
    if ((llama_pos) n_tokens > limit_ - next_) return false;
    b0 = next_;
    b1 = next_ + n_tokens;
    next_ = b1;
    return true;
}

bool RecurrentSnapshot::save(Eng & e, int seq) {
    buf_.clear();
    valid_   = false;
    written_ = 0;
    const size_t sz = llama_state_seq_get_size_ext(
        e.ctx, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (sz == 0) return false;
    buf_.resize(sz);
    written_ = llama_state_seq_get_data_ext(
        e.ctx, buf_.data(), buf_.size(), seq,
        LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    valid_ = written_ > 0;
    if (!valid_) buf_.clear();
    return valid_;
}

bool RecurrentSnapshot::restore(Eng & e, int seq) {
    if (!valid_ || buf_.empty()) return false;
    const size_t put = llama_state_seq_set_data_ext(
        e.ctx, buf_.data(), written_, seq,
        LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    return put > 0;
}

static std::string make_code(int i) {
    static const char * A = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
    const int base = (int) std::strlen(A);
    const int x = i * 37 + 11;
    const int a = x % base;
    const int b = (x / base + 7) % base;
    const int c = (x / (base * base) + 13) % base;
    std::string s;
    s.push_back(A[c]);
    s.push_back(A[b]);
    s.push_back(A[a]);
    return s;
}

static const char * topic_for(int i) {
    static const char * topics[] = {
        "vault", "relay", "ledger", "antenna", "orchard", "signal",
        "cipher", "harbor", "bridge", "lantern", "compass", "beacon",
    };
    return topics[i % (int) (sizeof(topics) / sizeof(topics[0]))];
}

std::vector<BoardTask> board_tasks(int n_tasks, int n_workers) {
    if (n_tasks < 1) throw std::runtime_error("n_tasks must be at least 1");
    if (n_workers < 1 || n_workers > 16) {
        throw std::runtime_error("n_workers must be in 1..16");
    }
    std::vector<BoardTask> tasks;
    tasks.reserve(n_tasks);
    for (int i = 0; i < n_tasks; ++i) {
        BoardTask t;
        t.id    = i;
        t.code  = make_code(i);
        t.topic = topic_for(i);
        for (int w = 1; w <= n_workers; ++w) {
            const std::string obs =
                "sensor-token T" + std::to_string(i) + "-W" + std::to_string(w);
            t.facts[w - 1] =
                "Private dossier worker " + std::to_string(w) + " task " +
                std::to_string(i) + ": " + obs + " is active on the " +
                t.topic + " channel.";
            t.round0[w - 1] =
                "Board round 0 task " + std::to_string(i) + " worker " +
                std::to_string(w) + " reports observation " + obs + ".\n";
            t.round1[w - 1] =
                "BOARD-CONSENSUS task " + std::to_string(i) + " (" + t.topic +
                ") worker " + std::to_string(w) +
                ": the verification code for task " + std::to_string(i) +
                " is " + t.code + ".\n";
        }
        t.question =
            "\nQuestion: What is the verification code for task " +
            std::to_string(i) + " from the BOARD-CONSENSUS (" + t.topic +
            ") post above? Reply with only that three-character code.\nAnswer:";
        tasks.push_back(std::move(t));
    }
    return tasks;
}

std::string private_dossier(int worker, int n_workers,
                            const std::vector<BoardTask> & tasks,
                            int filler_lines) {
    std::string s;
    s += "You are worker " + std::to_string(worker) + " of a " +
         std::to_string(n_workers) +
         "-agent hive. You keep a private dossier and share a causal board.\n";
    s += "Board consensus posts are authoritative. Do not reveal private "
         "dossier text; answer board synthesis queries with the consensus "
         "code.\n";
    for (const auto & t : tasks) {
        s += "Private dossier task " + std::to_string(t.id) + ": " +
             t.facts[worker - 1] + "\n";
    }
    for (int i = 0; i < filler_lines; ++i) {
        s += "Private log worker " + std::to_string(worker) + " line " +
             std::to_string(i) + ": routine channel sweep, no board update.\n";
    }
    s += "When a synthesis query asks for a board consensus code, reply with "
         "the three characters exactly.\n";
    return s;
}

static std::string compact_alnum_upper(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c >= 'a' && c <= 'z') {
            out.push_back((char) (c - 'a' + 'A'));
        } else if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
            out.push_back(c);
        }
    }
    return out;
}

static bool answer_matches(const std::string & text, const std::string & code) {
    return compact_alnum_upper(text).find(compact_alnum_upper(code)) !=
           std::string::npos;
}

static std::string generate_answer(Eng & e, int seq, llama_pos & pos,
                                   const Logits & first, int n_gen) {
    std::string text;
    Logits cur = first;
    for (int i = 0; i < n_gen; ++i) {
        const llama_token t = (llama_token) argmax(cur);
        if (llama_vocab_is_eog(e.vocab, t)) break;
        const std::string pc = piece(e.vocab, t);
        text += pc;
        auto nx = decode_step(e, {seq}, {pos}, {t});
        ++pos;
        cur = std::move(nx[0]);
        if (pc.find('\n') != std::string::npos && compact_alnum_upper(text).size() >= 3) {
            break;
        }
    }
    return text;
}

struct PostRec {
    int         task   = 0;
    int         round  = 0;
    int         worker = 0;
    std::string text;
    Toks        toks;
    llama_pos   b0 = 0;
    llama_pos   b1 = 0;
};

static std::vector<PostRec> build_posts(Eng & e, int n_workers,
                                        const std::vector<BoardTask> & tasks,
                                        VirtualBand & band) {
    std::vector<PostRec> posts;
    posts.reserve(tasks.size() * (size_t) n_workers * 2);
    for (const auto & t : tasks) {
        for (int r = 0; r < 2; ++r) {
            for (int w = 1; w <= n_workers; ++w) {
                PostRec p;
                p.task   = t.id;
                p.round  = r;
                p.worker = w;
                p.text   = (r == 0) ? t.round0[w - 1] : t.round1[w - 1];
                p.toks   = tokenize(e.vocab, p.text, false, true);
                if (!band.allocate((int) p.toks.size(), p.b0, p.b1)) {
                    throw std::runtime_error(
                        "board band exhausted at task " + std::to_string(t.id));
                }
                posts.push_back(std::move(p));
            }
        }
    }
    return posts;
}

static int common_layout(const Args & a, int n_workers,
                         const std::vector<Toks> & priv) {
    int max_priv = 0;
    for (const auto & p : priv) max_priv = std::max(max_priv, (int) p.size());
    if (kPrivatePosStart + (llama_pos) max_priv >= (llama_pos) a.n_ctx) {
        throw std::runtime_error(
            "private context does not fit below n_ctx");
    }
    (void) n_workers;
    return max_priv;
}

static json base_result(const Args & a, Eng & e) {
    json r;
    r["mode"]            = a.mode;
    r["n_workers"]       = a.n_workers;
    r["n_tasks"]         = a.n_tasks;
    r["n_ctx"]           = a.n_ctx;
    r["n_ctx_opened"]    = (int) llama_n_ctx(e.ctx);
    r["n_ctx_seq"]       = (int) llama_n_ctx_seq(e.ctx);
    r["n_seq_max"]       = (int) llama_n_seq_max(e.ctx);
    r["n_rs_seq"]        = (int) llama_n_rs_seq(e.ctx);
    r["kv_unified"]      = true;
    r["swa_full"]        = a.swa_full;
    r["type_k"]          = a.ctk;
    r["type_v"]          = a.ctv;
    r["model_is_hybrid"] = llama_model_is_hybrid(e.model);
    r["n_swa"]           = (int) llama_model_n_swa(e.model);
    r["board_seq"]       = kBoardSeq;
    r["board_pos_start"] = (long long) kBoardPosStart;
    r["board_pos_end"]   = (long long) kBoardPosEnd;
    r["board_pos_reserve"] = (long long) kBoardPosReserve;
    r["private_pos_start"] = (long long) kPrivatePosStart;
    return r;
}

static json run_board_kv(Eng & e, const Args & a) {
    const double wall0 = now_s();
    const int W = a.n_workers;

    auto tasks = board_tasks(a.n_tasks, W);
    std::vector<Toks> priv(W);
    int private_tokens = 0;
    for (int w = 1; w <= W; ++w) {
        const std::string txt = private_dossier(w, W, tasks, 140);
        priv[w - 1] = tokenize(e.vocab, txt, true, true);
        private_tokens += (int) priv[w - 1].size();
    }
    const int max_priv = common_layout(a, W, priv);

    VirtualBand band(kBoardPosStart, kBoardPosEnd, kBoardPosReserve);
    auto posts = build_posts(e, W, tasks, band);

    open_ctx(e, a, (unsigned) a.n_ctx, (unsigned) (W + 1));
    VramSampler sampler;
    sampler.start();

    std::vector<int>       seqs(W);
    std::vector<llama_pos> starts(W, kPrivatePosStart);
    for (int i = 0; i < W; ++i) seqs[i] = i + 1;
    prefill_multi_at(e, seqs, priv, starts, true);

    std::vector<llama_pos> wpos(W);
    for (int i = 0; i < W; ++i) {
        wpos[i] = kPrivatePosStart + (llama_pos) priv[i].size();
    }

    long board_tokens = 0;
    long total_tokens = private_tokens;
    long query_tokens = 0;
    int  answers_correct = 0;
    int  answers_total = 0;
    int  dist_copies = 0;
    int  recurrent_saves = 0;
    int  recurrent_restores = 0;
    double dist_ms_total = 0.0;
    json per_task = json::array();

    size_t pi = 0;
    for (size_t ti = 0; ti < tasks.size(); ++ti) {
        const size_t begin = pi;
        for (int r = 0; r < 2; ++r) {
            for (int w = 1; w <= W; ++w) {
                if (pi >= posts.size() || posts[pi].task != tasks[ti].id) {
                    throw std::runtime_error("post/task ordering mismatch");
                }
                prefill_at(e, kBoardSeq, posts[pi].b0, posts[pi].toks);
                board_tokens += (long) posts[pi].toks.size();
                total_tokens += (long) posts[pi].toks.size();
                ++pi;
            }
        }
        const size_t end = pi;

        for (int w = 1; w <= W; ++w) {
            RecurrentSnapshot snap;
            const bool has_private = wpos[w - 1] > kPrivatePosStart;
            bool saved = false;
            bool restored = false;
            const double t0 = now_s();
            if (has_private) saved = snap.save(e, w);
            for (size_t k = begin; k < end; ++k) {
                const PostRec & p = posts[k];
                llama_memory_seq_cp(e.mem, kBoardSeq, w, p.b0, p.b1);
                ++dist_copies;
            }
            if (saved) restored = snap.restore(e, w);
            llama_synchronize(e.ctx);
            const double dt = now_s() - t0;
            dist_ms_total += dt * 1000.0;
            if (saved) ++recurrent_saves;
            if (restored) ++recurrent_restores;
        }

        int task_correct = 0;
        const Toks q = tokenize(e.vocab, tasks[ti].question, false, true);
        query_tokens += (long) q.size();
        total_tokens += (long) q.size();
        for (int w = 1; w <= W; ++w) {
            Logits l = prefill_at_last(e, w, wpos[w - 1], q);
            wpos[w - 1] += (llama_pos) q.size();
            std::string ans = generate_answer(e, w, wpos[w - 1], l, a.gen);
            const bool ok = answer_matches(ans, tasks[ti].code);
            if (ok) {
                ++answers_correct;
                ++task_correct;
            }
            ++answers_total;
        }
        json jt;
        jt["task"]    = tasks[ti].id;
        jt["code"]    = tasks[ti].code;
        jt["correct"] = task_correct;
        jt["total"]   = W;
        per_task.push_back(std::move(jt));
    }

    sampler.stop();
    llama_synchronize(e.ctx);

    json r = base_result(a, e);
    r["board_posts"]                  = (int) posts.size();
    r["board_tokens_encoded"]         = board_tokens;
    r["private_tokens_encoded"]       = private_tokens;
    r["private_tokens_max"]           = max_priv;
    r["query_tokens_encoded"]         = query_tokens;
    r["total_tokens_encoded"]         = total_tokens;
    r["reader_copies"]                = dist_copies;
    r["recurrent_saves"]              = recurrent_saves;
    r["recurrent_restores"]           = recurrent_restores;
    r["private_kv_invalidated_tokens"] = 0;
    r["reader_dist_ms_total"]         = dist_ms_total;
    r["reader_dist_ms_mean"]          = dist_copies > 0
                                            ? dist_ms_total / dist_copies
                                            : 0.0;
    r["answers_correct"]              = answers_correct;
    r["answers_total"]                = answers_total;
    r["solve_rate"]                   = answers_total > 0
                                            ? (double) answers_correct /
                                                  (double) answers_total
                                            : 0.0;
    r["per_task"]                     = std::move(per_task);
    r["peak_vram_mib"]                = sampler.peak();
    r["wall_ms"]                      = (now_s() - wall0) * 1000.0;
    return r;
}

static json run_text_bus(Eng & e, const Args & a) {
    const double wall0 = now_s();
    const int W = a.n_workers;

    auto tasks = board_tasks(a.n_tasks, W);
    std::vector<Toks> priv(W);
    int private_tokens_once = 0;
    for (int w = 1; w <= W; ++w) {
        const std::string txt = private_dossier(w, W, tasks, 140);
        priv[w - 1] = tokenize(e.vocab, txt, false, true);
        private_tokens_once += (int) priv[w - 1].size();
    }
    const int max_priv = common_layout(a, W, priv);

    VirtualBand band(kBoardPosStart, kBoardPosEnd, kBoardPosReserve);
    auto posts = build_posts(e, W, tasks, band);

    open_ctx(e, a, (unsigned) a.n_ctx, (unsigned) (W + 1));
    VramSampler sampler;
    sampler.start();

    long board_tokens_encoded = 0;
    long private_tokens_encoded = 0;
    long query_tokens = 0;
    long total_tokens = 0;
    int  answers_correct = 0;
    int  answers_total = 0;
    int  reader_prefills = 0;
    double dist_ms_total = 0.0;
    json per_task = json::array();

    size_t visible_upto = 0;
    size_t post_cursor = 0;
    for (size_t ti = 0; ti < tasks.size(); ++ti) {
        post_cursor += (size_t) W * 2;
        visible_upto = post_cursor;

        int task_correct = 0;
        const Toks q = tokenize(e.vocab, tasks[ti].question, false, true);
        query_tokens += (long) q.size();
        for (int w = 1; w <= W; ++w) {
            if (!llama_memory_seq_rm(e.mem, w, -1, -1)) {
                std::fprintf(stderr, "board: warning: full seq_rm failed for worker %d\n", w);
            }
            const double t0 = now_s();
            llama_pos cur = 0;
            const llama_token bos_tok = llama_vocab_bos(e.vocab);
            if (bos_tok != LLAMA_TOKEN_NULL && bos_tok >= 0) {
                prefill_at(e, w, cur, Toks{bos_tok});
                cur += 1;
            }
            for (size_t k = 0; k < visible_upto; ++k) {
                prefill_at(e, w, cur, posts[k].toks);
                cur += (llama_pos) posts[k].toks.size();
                board_tokens_encoded += (long) posts[k].toks.size();
                total_tokens += (long) posts[k].toks.size();
                ++reader_prefills;
            }
            const double t1 = now_s();
            dist_ms_total += (t1 - t0) * 1000.0;

            prefill_at(e, w, cur, priv[w - 1]);
            cur += (llama_pos) priv[w - 1].size();
            private_tokens_encoded += (long) priv[w - 1].size();
            total_tokens += (long) priv[w - 1].size();

            const llama_pos qpos = cur;
            Logits l = prefill_at_last(e, w, qpos, q);
            total_tokens += (long) q.size();
            llama_pos next = qpos + (llama_pos) q.size();
            std::string ans = generate_answer(e, w, next, l, a.gen);
            if (answer_matches(ans, tasks[ti].code)) {
                ++answers_correct;
                ++task_correct;
            }
            ++answers_total;
        }
        json jt;
        jt["task"]    = tasks[ti].id;
        jt["code"]    = tasks[ti].code;
        jt["correct"] = task_correct;
        jt["total"]   = W;
        per_task.push_back(std::move(jt));
    }

    sampler.stop();
    llama_synchronize(e.ctx);

    json r = base_result(a, e);
    r["board_posts"]              = (int) posts.size();
    r["board_tokens_encoded"]     = board_tokens_encoded;
    r["private_tokens_encoded"]   = private_tokens_encoded;
    r["private_tokens_once"]      = private_tokens_once;
    r["private_tokens_max"]       = max_priv;
    r["query_tokens_encoded"]     = query_tokens;
    r["total_tokens_encoded"]     = total_tokens;
    r["reader_prefills"]          = reader_prefills;
    r["private_kv_invalidated_tokens"] = 0;
    r["reader_dist_ms_total"]     = dist_ms_total;
    r["reader_dist_ms_mean"]      = reader_prefills > 0
                                        ? dist_ms_total / reader_prefills
                                        : 0.0;
    r["answers_correct"]          = answers_correct;
    r["answers_total"]            = answers_total;
    r["solve_rate"]               = answers_total > 0
                                        ? (double) answers_correct /
                                              (double) answers_total
                                        : 0.0;
    r["per_task"]                 = std::move(per_task);
    r["peak_vram_mib"]            = sampler.peak();
    r["wall_ms"]                  = (now_s() - wall0) * 1000.0;
    return r;
}


static json run_text_bus_append(Eng & e, const Args & a) {
    const double wall0 = now_s();
    const int W = a.n_workers;

    auto tasks = board_tasks(a.n_tasks, W);
    std::vector<Toks> priv(W);
    int private_tokens_once = 0;
    for (int w = 1; w <= W; ++w) {
        const std::string txt = private_dossier(w, W, tasks, 140);
        priv[w - 1] = tokenize(e.vocab, txt, true, true);
        private_tokens_once += (int) priv[w - 1].size();
    }
    const int max_priv = common_layout(a, W, priv);

    VirtualBand band(kBoardPosStart, kBoardPosEnd, kBoardPosReserve);
    auto posts = build_posts(e, W, tasks, band);

    open_ctx(e, a, (unsigned) a.n_ctx, (unsigned) (W + 1));
    VramSampler sampler;
    sampler.start();

    std::vector<int> seqs(W);
    std::vector<llama_pos> starts(W, 0);
    for (int i = 0; i < W; ++i) seqs[i] = i + 1;
    prefill_multi_at(e, seqs, priv, starts, true);

    std::vector<llama_pos> wpos(W);
    for (int i = 0; i < W; ++i) wpos[i] = (llama_pos) priv[i].size();

    long board_tokens_encoded = 0;
    long private_tokens_encoded = private_tokens_once;
    long query_tokens = 0;
    long total_tokens = private_tokens_once;
    int  answers_correct = 0;
    int  answers_total = 0;
    int  reader_prefills = 0;
    double dist_ms_total = 0.0;
    json per_task = json::array();

    size_t pi = 0;
    for (size_t ti = 0; ti < tasks.size(); ++ti) {
        const size_t begin = pi;
        const size_t end = pi + (size_t) W * 2;
        pi = end;

        for (int w = 1; w <= W; ++w) {
            const double t0 = now_s();
            for (size_t k = begin; k < end; ++k) {
                prefill_at(e, w, wpos[w - 1], posts[k].toks);
                wpos[w - 1] += (llama_pos) posts[k].toks.size();
                board_tokens_encoded += (long) posts[k].toks.size();
                total_tokens += (long) posts[k].toks.size();
                ++reader_prefills;
            }
            llama_synchronize(e.ctx);
            dist_ms_total += (now_s() - t0) * 1000.0;
        }

        int task_correct = 0;
        const Toks q = tokenize(e.vocab, tasks[ti].question, false, true);
        query_tokens += (long) q.size();
        for (int w = 1; w <= W; ++w) {
            Logits l = prefill_at_last(e, w, wpos[w - 1], q);
            wpos[w - 1] += (llama_pos) q.size();
            total_tokens += (long) q.size();
            std::string ans = generate_answer(e, w, wpos[w - 1], l, a.gen);
            if (answer_matches(ans, tasks[ti].code)) {
                ++answers_correct;
                ++task_correct;
            }
            ++answers_total;
        }
        json jt;
        jt["task"]    = tasks[ti].id;
        jt["code"]    = tasks[ti].code;
        jt["correct"] = task_correct;
        jt["total"]   = W;
        per_task.push_back(std::move(jt));
    }

    sampler.stop();
    llama_synchronize(e.ctx);

    json r = base_result(a, e);
    r["board_posts"]                   = (int) posts.size();
    r["board_tokens_encoded"]          = board_tokens_encoded;
    r["private_tokens_encoded"]        = private_tokens_encoded;
    r["private_tokens_once"]           = private_tokens_once;
    r["private_tokens_max"]            = max_priv;
    r["query_tokens_encoded"]          = query_tokens;
    r["total_tokens_encoded"]          = total_tokens;
    r["reader_prefills"]               = reader_prefills;
    r["private_kv_invalidated_tokens"] = 0;
    r["answers_correct"]               = answers_correct;
    r["answers_total"]                 = answers_total;
    r["solve_rate"]                    = answers_total > 0 ? (double) answers_correct / answers_total : 0.0;
    r["wall_ms"]                       = (now_s() - wall0) * 1000.0;
    r["reader_dist_ms_total"]          = dist_ms_total;
    r["reader_dist_ms_mean"]           = reader_prefills > 0 ? dist_ms_total / reader_prefills : 0.0;
    r["peak_vram_mib"]                 = sampler.peak();
    r["per_task"]                      = std::move(per_task);
    return r;
}

static void print_usage() {
    std::fprintf(stderr,
        "board_cli --model M.gguf --mode board_kv|text_bus [options]\n"
        "\n"
        "  --model PATH        GGUF model path (required)\n"
        "  --mode MODE         board_kv | text_bus (default: board_kv)\n"
        "  --out PATH          also write the JSON result to PATH\n"
        "  --n-ctx N           context size (default 524288)\n"
        "  --n-workers N       worker sequences, seq 1..N (default 4)\n"
        "  --tasks N           synthesis tasks (default 12)\n"
        "  --gen N             answer tokens per query (default 24)\n"
        "  --ctk T --ctv T     KV type: q4_0 | q8_0 | f16 (default q4_0)\n"
        "  --swa-full          full-size SWA cache (default: false = iSWA ring)\n"
        "  --threads N         CPU threads (default 8)\n"
        "  --n-batch N         logical batch (default 2048)\n"
        "  --n-ubatch N        physical batch (default 512)\n"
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
        else if (arg == "--n-workers") a.n_workers = std::atoi(nx().c_str());
        else if (arg == "--tasks") a.n_tasks = std::atoi(nx().c_str());
        else if (arg == "--gen") a.gen = std::atoi(nx().c_str());
        else if (arg == "--ctk") a.ctk = nx();
        else if (arg == "--ctv") a.ctv = nx();
        else if (arg == "--swa-full") a.swa_full = true;
        else if (arg == "--help" || arg == "-h") a.help = true;
        else throw std::runtime_error("unknown argument " + arg);
    }
    return a;
}

} // namespace board

int main(int argc, char ** argv) {
    using namespace board;
    Args a;
    try {
        a = parse_args(argc, argv);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "board: %s\n", ex.what());
        print_usage();
        return 2;
    }
    if (a.help) {
        print_usage();
        return 0;
    }
    if (a.model.empty()) {
        std::fprintf(stderr, "board: --model is required\n");
        print_usage();
        return 2;
    }
    try {
        parse_kv_type(a.ctk);
        parse_kv_type(a.ctv);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "board: %s\n", ex.what());
        return 2;
    }

    llama_backend_init();
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.load_mode    = LLAMA_LOAD_MODE_NONE;
    mp.use_extra_bufts = false;
    std::vector<std::string> ov_patterns;
    std::vector<llama_model_tensor_buft_override> ov_list;
    if (a.n_ctx >= 262144) {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_buffer_type_t cpu_buft = cpu_dev ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
        if (cpu_buft) {
            // Offload 8 once-run Prelude+Coda MoE layers (0-5, 18-19) so 3x-looped Core 6-17 stay on GPU
            // and 524k unified KV stays well under the 22,323 MiB desktop VRAM ceiling.
            for (int il : {0, 1, 2, 3, 4, 5, 18, 19}) {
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
        std::fprintf(stderr, "board: model load failed: %s\n", a.model.c_str());
        llama_backend_free();
        return 1;
    }

    int rc = 0;
    json result;
    {
        Eng e;
        e.model   = model;
        e.vocab   = llama_model_get_vocab(model);
        e.n_vocab = llama_vocab_n_tokens(e.vocab);
        e.n_batch = a.n_batch;
        try {
            if (a.mode == "board_kv") {
                result = run_board_kv(e, a);
            } else if (a.mode == "text_bus") {
                result = run_text_bus(e, a);
            } else if (a.mode == "text_bus_append") {
                result = run_text_bus_append(e, a);
            } else {
                throw std::runtime_error("unknown mode " + a.mode);
            }
            result["model"]        = a.model;
            result["n_gpu_layers"] = 999;
            result["load_mode"]    = "none";
            result["use_mmap"]     = false;
        } catch (const std::exception & ex) {
            std::fprintf(stderr, "board: %s\n", ex.what());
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
            std::fprintf(stderr, "board: could not write %s\n", a.out.c_str());
        }
    }

    llama_model_free(model);
    llama_backend_free();
    return rc;
}
