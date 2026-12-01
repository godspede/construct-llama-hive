// SPDX-License-Identifier: Apache-2.0
// kv_arena -- a JSONL script runner over llama_memory_t for a 256k-512k dynamic KV arena.
//
// One unified hybrid iSWA context is opened for the whole script; every line is one op:
//   create, append, slice, splice, clone, resize, swap_save, swap_load,
//   arena_stats, defrag, query.
//
// Positions are the contract: a host token vector mirrors what lives in the memory, so an
// op repairs a seam (R=64) or a SWA ring / recurrent-conv tail (W=1024) by re-decoding
// tokens.  The recurrent memory is used with n_rs_seq = 0; a partial seq_rm would fail, so
// every truncation clears the whole sequence and restores the retained prefix through one
// reserved scratch sequence (zero-copy in the unified KV buffer).
#pragma once

#include "llama.h"

#include <algorithm>
#include <string>
#include <vector>

namespace kv_arena {

// Seam and ring constants from the kvsplice L1 result (E46):
// global KV is repaired over R tokens; the SWA ring and the recurrent conv state need W.
constexpr int kSeamRepair    = 64;
constexpr int kSwaWindow     = 1024;
constexpr int kRecurrentTail = 4;      // shortconv kernel: after 4 tokens the state is exact
constexpr int kDefaultSeqMax = 8;
constexpr int kDefaultCtx    = 524288;
constexpr int kDefaultBatch  = 128;
constexpr int kDefaultUbatch = 128;

// M11 live counting allocator: the unified arena is one pool of kArenaCells cells.
// Budgets are variable-size, 32-cell aligned, and at least kMinBudgetTokens.
constexpr int kArenaCells       = 524288;
constexpr int kCellAlign       = 32;
constexpr int kMinBudgetTokens = 2048;
constexpr int kMaxBudgetTokens = 262144;

inline int align_cells_up(int n) {
    if (n <= 0) return 0;
    return ((n + kCellAlign - 1) / kCellAlign) * kCellAlign;
}

inline int align_cells_down(int n) {
    if (n <= 0) return 0;
    return (n / kCellAlign) * kCellAlign;
}

inline bool cell_aligned(int n) { return n > 0 && n % kCellAlign == 0; }

// The latent_scribe slice-compaction drop, mirrored in hive/specialists.py:
// d = 32 * floor((T - Pk - W) / 32), keeping a [1024, 1055]-token tail.
inline int scribe_drop_cells(int tokens, int pk, int w = kSwaWindow) {
    const int excess = tokens - pk - w;
    if (excess <= 0) return 0;
    return (excess / kCellAlign) * kCellAlign;
}

// M9 staged DRAM .ikv pool: pageable Tier-1 host DRAM plus one bounded pinned DMA ring.
constexpr int kDefaultRamCacheMib    = 6144;
constexpr int kMaxRamCacheMib        = 10240;
constexpr int kDefaultDmaStagingMib  = 512;
constexpr int kMaxDmaStagingMib      = 512;

struct Args {
    std::string model;
    std::string in;                    // JSONL script
    std::string out;                   // JSONL per-op results (optional)
    int n_ctx        = kDefaultCtx;
    int n_batch      = kDefaultBatch;
    int n_ubatch     = kDefaultUbatch;
    int n_seq_max    = kDefaultSeqMax;
    int threads      = 8;
    std::string ctk  = "q4_0";
    std::string ctv  = "q4_0";
    bool swa_full    = false;          // false => W=1024 iSWA ring eviction
    bool flash_attn  = true;
    bool no_mmap     = true;
    int cold_moe_layers = -1;
    bool legacy_cold_moe = false;          // -1 => 10 at n_ctx >= 256k else 0; 0 => pure-VRAM
    int ram_cache_mib   = kDefaultRamCacheMib;    // pageable Tier-1 DRAM; 0 disables, max 10240
    int dma_staging_mib = kDefaultDmaStagingMib;  // one pinned DMA ring; 0 disables, max 512
    std::string nvme_cache_dir;          // optional Tier-2 spill directory for evicted .ikv
};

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

ggml_type parse_kv_type(const std::string & s);

// ---- Pure position arithmetic, mirrored in hive/arena.py and the unit tests ----------

// M14 document infill keeps the agent's final W-token iSWA/shortconv tail live and
// inserts a Global-NoPE cartridge immediately before it.
inline int infill_split_position(int n_live, int keep_tail = kSwaWindow) {
    return std::max(0, n_live - std::max(0, keep_tail));
}

inline int slice_new_total(int n, int p0, int p1) { return n - (p1 - p0); }

inline int slice_suffix_tokens(int n, int p0, int p1) { return n - p1; }

inline bool slice_needs_scratch(int p0) { return p0 > 0; }

// Compaction keeps a head and a tail and drops the middle span [drop_p0, drop_p1).
struct ResizePlan {
    int head   = 0;
    int tail   = 0;
    int drop_p0 = 0;
    int drop_p1 = 0;
    int after  = 0;
};

inline ResizePlan plan_resize(int n, int cap) {
    ResizePlan p;
    if (cap <= 0) {
        p.drop_p0 = 0;
        p.drop_p1 = n;
        p.after   = 0;
        return p;
    }
    if (n <= cap) {
        p.head = n;
        p.after = n;
        return p;
    }
    int tail = std::min(cap / 2, kSwaWindow);
    if (tail < kRecurrentTail) tail = std::min(cap, kRecurrentTail);
    int head = cap - tail;
    p.head    = head;
    p.tail    = tail;
    p.drop_p0 = head;
    p.drop_p1 = n - tail;
    p.after   = cap;
    return p;
}

struct SplicePlan {
    std::vector<int> offsets;   // size = segments + 1, prefix sums
    std::vector<int> repair;    // first tokens re-decoded at each seam
    int total      = 0;
    int tail_start = 0;
    int tail_tokens = 0;
};

inline SplicePlan plan_splice(const std::vector<int> & lens, int R, int W) {
    SplicePlan p;
    p.offsets.assign(lens.size() + 1, 0);
    for (size_t i = 0; i < lens.size(); ++i) {
        p.offsets[i + 1] = p.offsets[i] + std::max(0, lens[i]);
    }
    p.total = p.offsets.back();
    p.repair.assign(lens.size(), 0);
    for (size_t i = 0; i < lens.size(); ++i) {
        p.repair[i] = (i == 0 || lens[i] <= 0) ? 0 : std::min(std::max(0, R), lens[i]);
    }
    p.tail_tokens = std::min(std::max(0, W), p.total);
    p.tail_start  = p.total - p.tail_tokens;
    return p;
}

// Run the JSONL script.  Returns 0 when every line ran, 1 when a line failed, 2 on bad args.
int run(const Args & args);

}  // namespace kv_arena
