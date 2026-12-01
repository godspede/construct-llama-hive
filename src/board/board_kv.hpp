// SPDX-License-Identifier: Apache-2.0
#pragma once
// board_kv.hpp -- shared types and llama.cpp plumbing for the M4 Board_KV engine.
//
// One unified hybrid iSWA context holds a dedicated board sequence (seq 0) at
// virtual positions [0, 32768) and four or more worker sequences (seq 1..N) at
// [32768, 32768 + private_len).  A board post is tokenized and prefilled once
// on seq 0, then shared into every reader's attention mask with
// llama_memory_seq_cp.  The recurrent (shortconv) state the copy clobbers is
// saved and restored with LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY.
//
// Model loading matches the M1 engine: mmap-free (LLAMA_LOAD_MODE_NONE) and
// fully offloaded (n_gpu_layers = 999) against the prebuilt relay-fa tree.

#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace board {

using Toks = std::vector<llama_token>;
using Logits = std::vector<float>;

// Disjoint virtual position bands.
constexpr int         kBoardSeq        = 0;
constexpr llama_pos   kBoardPosStart   = 0;
constexpr llama_pos   kBoardPosEnd     = 32768;
constexpr llama_pos   kBoardPosReserve = 2048;   // keep posts clear of W=1024 SWA
constexpr llama_pos   kPrivatePosStart = 32768;

struct Args {
    std::string model;
    std::string mode = "board_kv";
    std::string out;
    std::string ctk = "q4_0";
    std::string ctv = "q4_0";
    int threads = 8;
    int n_batch = 128;
    int n_ubatch = 128;
    int n_ctx = 524288;
    int n_workers = 4;
    int n_tasks = 12;
    int gen = 12;
    bool swa_full = false;
    bool help = false;
};

struct Eng {
    llama_model *       model = nullptr;
    llama_context *     ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t      mem   = nullptr;
    int                 n_vocab = 0;
    int                 n_batch = 128;

    ~Eng() {
        if (ctx) {
            llama_free(ctx);
            ctx = nullptr;
        }
    }
};

inline double now_s() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

ggml_type parse_kv_type(const std::string & s);

void open_ctx(Eng & e, const Args & a, unsigned n_ctx, unsigned n_seq);

Toks tokenize(const llama_vocab * v, const std::string & s, bool add_special,
              bool parse_special);
std::string piece(const llama_vocab * v, llama_token t);
int argmax(const Logits & l);

// Decode one already-chosen token for each listed sequence in one mixed batch.
std::vector<Logits> decode_step(Eng & e,
                                const std::vector<int> & seqs,
                                const std::vector<llama_pos> & poss,
                                const std::vector<llama_token> & toks);

// Prefill tokens for one sequence at an explicit start position.  Logits are
// not requested.
void prefill_at(Eng & e, int seq, llama_pos start, const Toks & toks);

// Prefill tokens for one sequence at an explicit start position and return the
// logits at the final token.
Logits prefill_at_last(Eng & e, int seq, llama_pos start, const Toks & toks);

// Prefill several sequences concurrently, each starting at its own position.
std::vector<Logits> prefill_multi_at(Eng & e,
                                     const std::vector<int> & seqs,
                                     const std::vector<Toks> & prompts,
                                     const std::vector<llama_pos> & starts,
                                     bool want_last);

// Poll nvidia-smi while GPU work runs; keeps the maximum memory.used in MiB.
class VramSampler {
public:
    ~VramSampler();
    void start();
    void stop();
    int peak() const { return peak_.load(); }

private:
    static int query();
    void loop();

    std::atomic<bool> stop_{false};
    std::atomic<int>  peak_{0};
    std::thread       th_;
};

// Monotonic allocator for the board band [start, end - reserve).
class VirtualBand {
public:
    VirtualBand(llama_pos start, llama_pos end, llama_pos reserve);
    bool allocate(int n_tokens, llama_pos & b0, llama_pos & b1);
    llama_pos next() const { return next_; }
    llama_pos limit() const { return limit_; }

private:
    llama_pos next_;
    llama_pos limit_;
};

struct BoardTask {
    int         id = 0;
    std::string code;
    std::string topic;
    std::string facts[16];    // private per-worker dossier lines
    std::string round0[16];   // first board round: raw observation
    std::string round1[16];   // second round: synthesis referencing round 0
    std::string question;
};

std::vector<BoardTask> board_tasks(int n_tasks, int n_workers);

// Build a deterministic private dossier for one worker.  ``filler_lines`` keeps
// the private context comfortably above the M1 ledger size without changing
// the facts.
std::string private_dossier(int worker, int n_workers,
                            const std::vector<BoardTask> & tasks,
                            int filler_lines);

// Save/restore a worker's recurrent state around a zero-copy board share.
// PARTIAL_ONLY touches the recurrent memory (shortconv) and no attention KV.
class RecurrentSnapshot {
public:
    bool save(Eng & e, int seq);
    bool restore(Eng & e, int seq);
    bool valid() const { return valid_; }
    size_t bytes() const { return buf_.size(); }

private:
    std::vector<uint8_t> buf_;
    bool   valid_ = false;
    size_t written_ = 0;
};

} // namespace board
