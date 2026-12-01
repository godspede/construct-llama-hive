// SPDX-License-Identifier: Apache-2.0
#pragma once
// hive_core.hpp -- shared types and llama.cpp plumbing for the M1 seed-hive engine.
//
// The engine is one CLI process with two modes:
//   envelope  : one 512k unified hybrid iSWA context, four concurrent ledger slots.
//   self-spec : zero-VRAM prompt-lookup / N-gram speculative decoding, lossless vs greedy.
//
// Model loading is deliberately mmap-free (LLAMA_LOAD_MODE_NONE) and fully offloaded
// (n_gpu_layers = 999), matching the prebuilt relay-fa CUDA llama.cpp tree.

#include "llama.h"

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

namespace hive {

using Toks = std::vector<llama_token>;
using Logits = std::vector<float>;

struct Args {
    std::string model;
    std::string mode = "envelope";
    std::string out;                 // optional path for the JSON result
    std::string ctk = "q4_0";
    std::string ctv = "q4_0";
    int threads = 8;
    int n_batch = 128;
    int n_ubatch = 128;
    int n_ctx = 524288;              // envelope: 4 x 128k = 512k
    int n_seq = 4;
    int cold_moe_layers = -1;        // -1 => 10 at n_ctx >= 256k else 0; 0 => pure-VRAM
    int n_gen = 96;                  // self-spec tokens per prompt
    int spec_ngram = 3;              // N in the N-gram table
    int spec_draft = 6;              // K draft tokens
    int decode_steps = 48;           // envelope throughput timing steps
    int needle_steps = 32;           // envelope needle probe tokens
    bool swa_full = false;           // false => iSWA ring eviction on SWA layers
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

// Q8_0-first Coda+Prelude cold MoE selection.  In Inkling-2-Mini-IQ4_NL, Coda
// layers 20..23 store Q8_0 MoE experts (1,032.8 MiB/layer vs 546.8 MiB IQ4_NL on
// 0..19), freeing 1.89x more VRAM per offloaded single-pass layer (4,131 MiB = 4.03 GiB in 4
// layers).  Offload 20..23 first, then 18..19, then Prelude 0..5; the 3x-looped
// core (6..17) is only touched past 12 (note: ggml_backend_sched stages looped
// core weights back into CUDA compute, yielding ~0 MiB net VRAM savings).
inline std::vector<int> select_cold_moe_layers(int count) {
    std::vector<int> layers;
    if (count <= 0) return layers;
    static constexpr int kOrder[24] = {
        20, 21, 22, 23, 18, 19,
        0, 1, 2, 3, 4, 5,
        6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    };
    const int n = std::min(count, 24);
    layers.reserve(n);
    for (int i = 0; i < n; ++i) layers.push_back(kOrder[i]);
    return layers;
}

// Parse the --ctk / --ctv spellings accepted by the brief.
ggml_type parse_kv_type(const std::string & s);

// Open (or replace) e.ctx.  Always a unified, flash-attention, hybrid iSWA KV context.
void open_ctx(Eng & e, const Args & a, unsigned n_ctx, unsigned n_seq);

Toks tokenize(const llama_vocab * v, const std::string & s, bool add_special, bool parse_special);
std::string piece(const llama_vocab * v, llama_token t);
int argmax(const Logits & l);

// Decode one already-chosen token for each listed sequence in one mixed llama_batch.
// Returns the logits of the next token for each sequence, in the same order.
std::vector<Logits> decode_step(Eng & e,
                                const std::vector<int> & seqs,
                                const std::vector<llama_pos> & poss,
                                const std::vector<llama_token> & toks);

// Prefill several sequences concurrently: each batch mixes the next slice of every
// prompt.  Returns the logits at each sequence's final token.
std::vector<Logits> prefill_multi(Eng & e,
                                  const std::vector<int> & seqs,
                                  const std::vector<Toks> & prompts,
                                  bool want_last = true);

// Poll nvidia-smi while the GPU work runs; keeps the maximum memory.used in MiB.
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

} // namespace hive
