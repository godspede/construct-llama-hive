// SPDX-License-Identifier: Apache-2.0
// kv_arena_cli -- Milestone M2: a scriptable 256k-512k dynamic KV arena over one unified
// hybrid iSWA context.  Input is JSONL, one op per line; output is JSONL, one result per
// line, plus a single JSON summary object on stdout.
//
//   kv_arena_cli --model M.gguf --in script.jsonl --out results.jsonl
//                [--n-ctx 524288] [--n-batch 1088] [--n-ubatch 512] [--n-seq-max 8]
//                [--ctk q4_0] [--ctv q4_0] [--threads 8] [--swa-full]
//
// Ops: create, append, slice, splice, clone, resize, swap_save, swap_load,
//      arena_stats, defrag, query.
//
// Model loading is deliberately mmap-free (LLAMA_LOAD_MODE_NONE) and fully offloaded
// (n_gpu_layers = 999), matching the M1 engine and the prebuilt relay-fa CUDA tree.

#include "kv_arena.hpp"
#include "ggml-backend.h"
#include "llama-io.h"
#include "llama-memory.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#endif
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

using json  = nlohmann::json;
using Toks  = std::vector<llama_token>;
using Logits = std::vector<float>;

namespace kv_arena {

// ---------------------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------------------
static double now_s() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static Toks tokenize(const llama_vocab * v, const std::string & s, bool add_special,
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

static std::string piece(const llama_vocab * v, llama_token t) {
    char buf[512];
    const int n = llama_token_to_piece(v, t, buf, sizeof buf, 0, false);
    if (n < 0) return "";
    return std::string(buf, n);
}

static int argmax(const Logits & l) {
    if (l.empty()) throw std::runtime_error("argmax on empty logits");
    return (int) (std::max_element(l.begin(), l.end()) - l.begin());
}

static double logits_kl(const Logits & p_ref, const Logits & q_test) {
    if (p_ref.empty() || p_ref.size() != q_test.size()) return 1.0;
    double mp = p_ref[0], mq = q_test[0];
    for (size_t i = 1; i < p_ref.size(); ++i) {
        if (p_ref[i] > mp) mp = p_ref[i];
        if (q_test[i] > mq) mq = q_test[i];
    }
    double sp = 0.0, sq = 0.0;
    for (size_t i = 0; i < p_ref.size(); ++i) {
        sp += std::exp((double) p_ref[i] - mp);
        sq += std::exp((double) q_test[i] - mq);
    }
    const double lzp = mp + std::log(sp);
    const double lzq = mq + std::log(sq);
    double kl = 0.0;
    for (size_t i = 0; i < p_ref.size(); ++i) {
        const double lp = (double) p_ref[i] - lzp;
        const double lq = (double) q_test[i] - lzq;
        const double p  = std::exp(lp);
        if (p > 1e-18) kl += p * (lp - lq);
    }
    return kl < 0.0 ? 0.0 : kl;
}

static Toks read_tokens(const json & c, const json & key, const llama_vocab * v) {
    if (!c.contains(key)) return {};
    const json & j = c.at(key);
    if (j.is_string()) {
        return tokenize(v, j.get<std::string>(), c.value("add_special", true),
                        c.value("parse_special", true));
    }
    if (j.is_array()) {
        Toks t;
        t.reserve(j.size());
        for (const auto & x : j) t.push_back((llama_token) x.get<int>());
        return t;
    }
    throw std::runtime_error("token field must be a string or an array");
}

static Toks op_tokens(const json & c, const llama_vocab * v) {
    if (c.contains("tokens"))    return read_tokens(c, "tokens", v);
    if (c.contains("token_ids")) return read_tokens(c, "token_ids", v);
    if (c.contains("text"))      return read_tokens(c, "text", v);
    return {};
}

// ---------------------------------------------------------------------------------------------
// engine
// ---------------------------------------------------------------------------------------------
// The bounded DMA ring is split into kDmaRingSlots equal pinned slots.  Small KV tensors pack
// into a slot until it is full, so ONE event covers up to slot_bytes of H2D traffic instead of
// one event per tensor.  After a full wrap the slot is only reused once its event has synced.
static constexpr int kDmaRingSlots = 16;

// parallel_copy() splits a wide copy between the calling thread and kParallelHelpers persistent
// workers; below kParallelCopyMinBytes the thread handoff costs more than it saves.
static constexpr int kParallelHelpers = 7;
static constexpr size_t kParallelCopyMinBytes = 2u << 20;

// One Tier-1 RAM cache entry.  The serialized sequence state lives in pageable host DRAM
// (std::vector<uint8_t>).  It is deliberately never a per-entry ggml host buffer: on Windows
// WDDM maps ggml_backend_dev_host_buffer_type allocations into GPU UVA, inflating
// nvidia-smi memory.used.  A single bounded pinned DMA ring (Eng::dma_*) stages copies.
//
struct RamEntry {
    std::vector<std::vector<uint8_t>> chunks;   // exactly one serialized state blob
    std::vector<uint8_t>              shortconv; // retained for NvmeHeader compatibility
    size_t                size = 0;
    Toks                  tokens;
    Logits                logits;
    bool                  logits_ok = false;
    int                   budget = 0;            // M11 counting-allocator cell budget
    uint64_t              stamp = 0;
};

struct Eng {
    llama_model *       model = nullptr;
    llama_context *     ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t      mem   = nullptr;
    int n_vocab   = 0;
    int n_ctx     = kDefaultCtx;
    int n_batch   = kDefaultBatch;
    int n_seq_max = kDefaultSeqMax;
    int scratch   = kDefaultSeqMax - 1;
    bool swa_full = false;

    std::map<int, Toks>   host;      // per-seq host token mirror
    std::map<int, Logits> logits;    // logits produced by the last forward of the last token
    std::map<int, bool>   logits_ok;
    std::map<int, int>    budget;    // M11 per-seq carved cell budget (32-aligned)

    // Tier-1 pageable-DRAM .ikv LRU cache.
    int                          ram_cache_mib = 0;
    ggml_backend_buffer_type_t   ram_buft = nullptr;   // host buffer type for the DMA ring
    bool                         ram_pinned_supported = false;
    std::map<std::string, RamEntry> ram;
    size_t   ram_used    = 0;
    uint64_t ram_clock   = 0;
    uint64_t ram_hits    = 0;
    uint64_t ram_misses  = 0;
    uint64_t ram_evictions = 0;

    // AT MOST ONE reusable bounded pinned DMA staging buffer, freed in ~Eng().
    int                   dma_staging_mib = 0;
    ggml_backend_buffer_t dma_buf = nullptr;
    std::vector<uint8_t>  dma_fallback;
    std::vector<uint8_t>  partial_scratch;
    uint8_t *             dma_ptr = nullptr;
    size_t                dma_bytes = 0;
    bool                  dma_pinned = false;

    ggml_backend_dev_t    dma_dev = nullptr;
    ggml_backend_t        dma_stream = nullptr;
    ggml_backend_event_t  dma_events[kDmaRingSlots] = {};

    // A tiny persistent copy pool: parallel_copy() hands kParallelHelpers slices of the range to
    // parked workers while the calling thread copies its own slice.  Zero thread-spawn overhead
    // even for 2-16 MiB chunks; a single issuer (the state io) is assumed.
    std::thread             copy_helper[kParallelHelpers];
    int                     copy_spawned = 0;
    std::mutex              copy_mutex;
    std::condition_variable copy_work_cv;
    std::condition_variable copy_done_cv;
    uint64_t                copy_epoch = 0;
    bool                    copy_stop = false;
    uint8_t *               copy_dst[kParallelHelpers] = {};
    const uint8_t *         copy_src[kParallelHelpers] = {};
    size_t                  copy_len[kParallelHelpers] = {};
    uint64_t                copy_done[kParallelHelpers] = {};

    static void stream_memcpy(uint8_t * dst, const uint8_t * src, size_t n) {
#if defined(_M_X64) || defined(__x86_64__)
        if (n >= 65536) {
            uintptr_t mis = (uintptr_t) dst & 15u;
            if (mis) {
                size_t head = 16u - mis;
                std::memcpy(dst, src, head);
                dst += head; src += head; n -= head;
            }
            size_t vecs = n >> 6; // 64 bytes per iteration
            for (size_t k = 0; k < vecs; ++k) {
                __m128i v0 = _mm_loadu_si128((const __m128i *) (src + 0));
                __m128i v1 = _mm_loadu_si128((const __m128i *) (src + 16));
                __m128i v2 = _mm_loadu_si128((const __m128i *) (src + 32));
                __m128i v3 = _mm_loadu_si128((const __m128i *) (src + 48));
                _mm_stream_si128((__m128i *) (dst + 0), v0);
                _mm_stream_si128((__m128i *) (dst + 16), v1);
                _mm_stream_si128((__m128i *) (dst + 32), v2);
                _mm_stream_si128((__m128i *) (dst + 48), v3);
                src += 64; dst += 64;
            }
            size_t rem = n & 63u;
            if (rem) std::memcpy(dst, src, rem);
            _mm_sfence();
            return;
        }
#endif
        std::memcpy(dst, src, n);
    }

    bool async_copy_active = false;

    void start_copy_pool() {
        for (int i = copy_spawned; i < kParallelHelpers; ++i) {
            try {
                copy_helper[i] = std::thread([this, i]() {
                    std::unique_lock<std::mutex> lock(copy_mutex);
                    for (;;) {
                        copy_work_cv.wait(lock, [this, i] { return copy_stop || copy_done[i] != copy_epoch; });
                        if (copy_done[i] == copy_epoch && copy_stop) return;
                        const uint64_t my_epoch = copy_epoch;
                        uint8_t * d = copy_dst[i];
                        const uint8_t * s = copy_src[i];
                        const size_t n = copy_len[i];
                        lock.unlock();
                        if (n) stream_memcpy(d, s, n);
                        lock.lock();
                        copy_done[i] = my_epoch;
                        copy_done_cv.notify_all();
                    }
                });
                ++copy_spawned;
            } catch (const std::system_error &) {
                break;   // run with the helpers that spawned; std::memcpy covers the rest
            }
        }
    }

    std::atomic<size_t> stream_copied{0};
    std::thread         stream_prod_thread;

    bool start_stream_copy(uint8_t * dst, const uint8_t * src, size_t n) {
        if (copy_spawned == 0 || n == 0) return false;
        stream_copied.store(0, std::memory_order_relaxed);
        async_copy_active = true;
        // Producer thread copies 16 MiB chunks sequentially using the persistent helper pool
        // and publishes monotonic stream_copied progress so read_tensor can issue H2D DMA
        // concurrently with both state_read() and subsequent host copies.
        stream_prod_thread = std::thread([this, dst, src, n]() {
            constexpr size_t kChunk = 16u << 20;
            for (size_t off = 0; off < n; off += kChunk) {
                const size_t len = std::min(kChunk, n - off);
                parallel_copy(dst + off, src + off, len);
                stream_copied.store(off + len, std::memory_order_release);
            }
        });
        return true;
    }

    void wait_stream_copied(size_t need) const {
        while (stream_copied.load(std::memory_order_acquire) < need) {
            std::this_thread::yield();
        }
    }

    void finish_stream_copy() {
        if (stream_prod_thread.joinable()) stream_prod_thread.join();
        async_copy_active = false;
    }

    void parallel_copy(uint8_t * dst, const uint8_t * src, size_t n) {
        if (n == 0) return;
        const int helpers = copy_spawned;
        if (n < kParallelCopyMinBytes || helpers == 0) {
            stream_memcpy(dst, src, n);
            return;
        }
        const size_t part = (n / (size_t) (helpers + 1)) & ~size_t(63);
        if (part == 0) {
            stream_memcpy(dst, src, n);
            return;
        }
        std::unique_lock<std::mutex> lock(copy_mutex);
        for (int i = 0; i < helpers; ++i) {
            copy_dst[i] = dst + (size_t) (i + 1) * part;
            copy_src[i] = src + (size_t) (i + 1) * part;
            copy_len[i] = (i == helpers - 1) ? n - (size_t) (i + 1) * part : part;
        }
        ++copy_epoch;
        copy_work_cv.notify_all();
        lock.unlock();
        stream_memcpy(dst, src, part);   // the calling thread takes slice 0 while helpers run
        lock.lock();
        copy_done_cv.wait(lock, [this, helpers] {
            for (int i = 0; i < helpers; ++i)
                if (copy_done[i] != copy_epoch) return false;
            return true;
        });
    }

    // Optional Tier-2 NVMe spill of evicted ram:// blobs.
    std::string nvme_cache_dir;
    uint64_t    nvme_spills = 0;
    uint64_t    nvme_hits   = 0;
    uint64_t    nvme_misses = 0;

    void shutdown() {
        ram.clear();
        ram_used = 0;
        if (copy_spawned > 0) {
            {
                std::lock_guard<std::mutex> lock(copy_mutex);
                copy_stop = true;
            }
            copy_work_cv.notify_all();
            for (auto & helper : copy_helper) {
                if (helper.joinable()) helper.join();
            }
            copy_spawned = 0;
            for (int i = 0; i < kParallelHelpers; ++i) {
                copy_helper[i] = std::thread();
                copy_src[i] = nullptr;
                copy_len[i] = 0;
                copy_done[i] = copy_epoch;
            }
        }
        for (auto & event : dma_events) {
            if (event) ggml_backend_event_free(event);
            event = nullptr;
        }
        if (dma_stream) {
            ggml_backend_free(dma_stream);
            dma_stream = nullptr;
        }
        if (dma_buf) {
            ggml_backend_buffer_free(dma_buf);
            dma_buf = nullptr;
        }
        dma_ptr = nullptr;
        dma_bytes = 0;
        dma_pinned = false;
        dma_fallback.clear();
        if (ctx) {
            llama_free(ctx);
            ctx = nullptr;
        }
    }

    ~Eng() {
        shutdown();
    }
};

ggml_type parse_kv_type(const std::string & s) {
    if (s == "f16")  return GGML_TYPE_F16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    throw std::runtime_error("unknown kv type " + s + " (expected f16|q8_0|q4_0)");
}

static void open_ctx(Eng & e, const Args & a) {
    if (e.ctx) {
        llama_free(e.ctx);
        e.ctx = nullptr;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = (uint32_t) std::max(1, a.n_ctx);
    cp.n_batch           = (uint32_t) std::max(1, a.n_batch);
    cp.n_ubatch          = (uint32_t) std::max(1, a.n_ubatch);
    cp.n_seq_max         = (uint32_t) std::max(2, a.n_seq_max);
    cp.n_rs_seq          = 0;                  // no recurrent rollback snapshots: never 1088!
    cp.n_threads         = a.threads;
    cp.n_threads_batch   = a.threads;
    cp.swa_full          = a.swa_full;         // false => W=1024 iSWA ring eviction
    cp.kv_unified        = true;               // one buffer: seq copies share physical cells
    cp.flash_attn_type   = a.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                        : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k            = parse_kv_type(a.ctk);
    cp.type_v            = parse_kv_type(a.ctv);
    e.ctx = llama_init_from_model(e.model, cp);
    if (!e.ctx) throw std::runtime_error("llama_init_from_model failed");
    e.vocab    = llama_model_get_vocab(e.model);
    e.n_vocab  = llama_vocab_n_tokens(e.vocab);
    e.mem      = llama_get_memory(e.ctx);
    e.n_ctx    = (int) llama_n_ctx(e.ctx);
    e.n_batch  = (int) cp.n_batch;
    e.n_seq_max = (int) cp.n_seq_max;
    e.scratch  = e.n_seq_max - 1;
    e.swa_full = a.swa_full;
    // Pre-commit reusable 64 MiB partial-tail staging buffer once at startup (avoids cold page faults on first inject_global_kv).
    e.partial_scratch.assign(64u << 20, 0);
}

// ---------------------------------------------------------------------------------------------
// decode
// ---------------------------------------------------------------------------------------------
static Logits decode_tokens(Eng & e, int seq, int pos0, const Toks & toks, bool want_last) {
    Logits out;
    if (toks.empty()) return out;
    const int n = (int) toks.size();
    int off = 0;
    while (off < n) {
        const int chunk = std::min(e.n_batch, n - off);
        llama_batch b = llama_batch_init(chunk, 0, 1);
        b.n_tokens = chunk;
        int want = -1;
        for (int i = 0; i < chunk; ++i) {
            const int k = off + i;
            b.token[k - off]     = toks[k];
            b.pos[k - off]       = (llama_pos) (pos0 + k);
            b.n_seq_id[k - off]  = 1;
            b.seq_id[k - off][0] = seq;
            const bool last = want_last && (k == n - 1);
            b.logits[k - off] = last ? 1 : 0;
            if (last) want = k - off;
        }
        const int rc = llama_decode(e.ctx, b);
        if (rc != 0) {
            llama_batch_free(b);
            throw std::runtime_error("llama_decode failed rc=" + std::to_string(rc) +
                                     " on seq " + std::to_string(seq));
        }
        if (want >= 0) {
            const float * l = llama_get_logits_ith(e.ctx, want);
            out.assign(l, l + e.n_vocab);
        }
        llama_batch_free(b);
        off += chunk;
    }
    llama_synchronize(e.ctx);
    return out;
}

static void clear_seq(Eng & e, int seq) {
    if (!llama_memory_seq_rm(e.mem, seq, -1, -1)) {
        throw std::runtime_error("full seq_rm failed on seq " + std::to_string(seq));
    }
    e.logits.erase(seq);
    e.logits_ok.erase(seq);
}

// ---------------------------------------------------------------------------------------------
// M11 counting allocator: per-sequence cell budgets inside the one unified arena
// ---------------------------------------------------------------------------------------------
static int seq_budget(const Eng & e, int seq) {
    auto bit = e.budget.find(seq);
    if (bit != e.budget.end() && bit->second > 0) return bit->second;
    auto it = e.host.find(seq);
    const int n = it == e.host.end() ? 0 : (int) it->second.size();
    return std::max(kMinBudgetTokens, align_cells_up(n));
}

static int wanted_budget(const Eng & e, int seq, int want) {
    auto it = e.host.find(seq);
    const int n = it == e.host.end() ? 0 : (int) it->second.size();
    int b = std::max(want, n);
    b = std::max(b, std::max(seq_budget(e, seq), kMinBudgetTokens));
    b = align_cells_up(b);
    return std::min(b, kMaxBudgetTokens);
}

static int active_budget_cells(const Eng & e, int except_seq) {
    int cells = 0;
    for (const auto & kv : e.host) {
        if (kv.first == e.scratch || kv.first == except_seq) continue;
        cells += seq_budget(e, kv.first);
    }
    return cells;
}

// Throws when the carved budget would overflow the unified arena.  The counting
// allocator never needs a contiguous span, so only the total cell count gates admission.
static void admit_budget(Eng & e, int seq, int want) {
    const int budget = wanted_budget(e, seq, want);
    const long long total = (long long) active_budget_cells(e, seq) + budget;
    if (total > (long long) e.n_ctx) {
        throw std::runtime_error(
            "arena OOM: budget " + std::to_string(budget) + " on seq " +
            std::to_string(seq) + " exceeds " + std::to_string(e.n_ctx) +
            " cells (" + std::to_string(active_budget_cells(e, seq)) + " used)");
    }
}

static void assign_budget(Eng & e, int seq, int want) {
    admit_budget(e, seq, want);
    e.budget[seq] = wanted_budget(e, seq, want);
}

// Shrink/expand to an explicit budget (resize and swap_load), clamped to the contract.
static void assign_budget_exact(Eng & e, int seq, int want) {
    auto it = e.host.find(seq);
    const int n = it == e.host.end() ? 0 : (int) it->second.size();
    int b = std::max(want, n);
    b = std::max(b, kMinBudgetTokens);
    b = align_cells_up(b);
    b = std::min(b, kMaxBudgetTokens);
    const long long total = (long long) active_budget_cells(e, seq) + b;
    if (total > (long long) e.n_ctx) {
        throw std::runtime_error(
            "arena OOM: exact budget " + std::to_string(b) + " on seq " +
            std::to_string(seq) + " exceeds " + std::to_string(e.n_ctx) + " cells");
    }
    e.budget[seq] = b;
}

static void release_budget(Eng & e, int seq) { e.budget.erase(seq); }

// ---------------------------------------------------------------------------------------------
// Tier-1 pageable-DRAM .ikv LRU cache, bounded DMA ring, and Tier-2 NVMe spill
// ---------------------------------------------------------------------------------------------
static size_t ram_cap_bytes(const Eng & e) {
    return (size_t) e.ram_cache_mib * 1048576ULL;
}

static constexpr uint32_t kNvmeMagic   = 0x4d39494bU;   // "M9IK"
static constexpr uint32_t kNvmeVersion = 2;

// A sequence state is split into 32-cell-aligned token chunks.  A tail shorter than
// kChunkTokens + kChunkCoalesceTokens is folded into the final chunk, which keeps the whole
// W=1024 SWA ring inside that chunk and leaves every earlier chunk free of SWA cells.
static constexpr int kChunkTokens          = 16384;
static constexpr int kChunkCoalesceTokens  = 2048;

static std::vector<std::pair<int, int>> chunk_token_ranges(int n_tok) {
    std::vector<std::pair<int, int>> ranges;
    if (n_tok <= 0) {
        ranges.emplace_back(0, 0);
        return ranges;
    }
    for (int c0 = 0; c0 < n_tok; ) {
        const int c1 = (n_tok - c0 < kChunkTokens + kChunkCoalesceTokens)
                           ? n_tok
                           : c0 + kChunkTokens;
        ranges.emplace_back(c0, c1);
        c0 = c1;
    }
    return ranges;
}

struct NvmeHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t total_bytes;      // sum of chunk bytes + shortconv bytes
    uint64_t n_tokens;
    uint32_t logits_ok;
    uint32_t n_chunks;
    uint32_t shortconv_bytes;
    uint32_t reserved;
};

// A stable, filesystem-safe name for a ram:// key.  A short hash keeps distinct keys apart
// even if sanitization maps them to the same readable stem.
static std::string sanitize_cache_key(const std::string & key) {
    std::string s;
    s.reserve(key.size() + 24);
    for (char c : key) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        s.push_back(ok ? c : '_');
    }
    char tail[24];
    std::snprintf(tail, sizeof tail, "_%016llx",
                  (unsigned long long) std::hash<std::string>{}(key));
    s += tail;
    return s;
}

static std::string nvme_path_for(const Eng & e, const std::string & key) {
    return (std::filesystem::path(e.nvme_cache_dir) /
            (sanitize_cache_key(key) + ".ikv")).string();
}

// Chunked sequential writer: every transfer passes through the one bounded DMA ring and is
// never larger than dma_bytes.  The ring is pageable-fallback if no host buffer type exists.
class StageWriter {
public:
    StageWriter(const Eng & e, const std::string & path)
        : e_(e), f_(std::filesystem::path(path), std::ios::binary | std::ios::trunc) {}
    bool ok() const { return f_.good(); }
    bool write(const void * p, size_t n) {
        const size_t chunk = e_.dma_bytes ? e_.dma_bytes : (1u << 20);
        const uint8_t * b = static_cast<const uint8_t *>(p);
        for (size_t off = 0; off < n; off += chunk) {
            const size_t c = std::min(chunk, n - off);
            if (e_.dma_ptr) {
                std::memcpy(e_.dma_ptr, b + off, c);
                f_.write(reinterpret_cast<const char *>(e_.dma_ptr), (std::streamsize) c);
            } else {
                f_.write(reinterpret_cast<const char *>(b + off), (std::streamsize) c);
            }
            if (!f_) return false;
        }
        return true;
    }
    void close() { f_.close(); }
private:
    const Eng &   e_;
    std::ofstream f_;
};

class StageReader {
public:
    StageReader(const Eng & e, const std::string & path)
        : e_(e), f_(std::filesystem::path(path), std::ios::binary) {}
    bool ok() const { return f_.good(); }
    bool read(void * p, size_t n) {
        const size_t chunk = e_.dma_bytes ? e_.dma_bytes : (1u << 20);
        uint8_t * b = static_cast<uint8_t *>(p);
        for (size_t off = 0; off < n; off += chunk) {
            const size_t c = std::min(chunk, n - off);
            if (e_.dma_ptr && b + off != e_.dma_ptr) {
                f_.read(reinterpret_cast<char *>(e_.dma_ptr), (std::streamsize) c);
                if (f_.gcount() != (std::streamsize) c) return false;
                std::memcpy(b + off, e_.dma_ptr, c);
            } else {
                f_.read(reinterpret_cast<char *>(b + off), (std::streamsize) c);
                if (f_.gcount() != (std::streamsize) c) return false;
            }
        }
        return true;
    }
private:
    const Eng &   e_;
    std::ifstream f_;
};

static void ram_drop(Eng & e, const std::string & key) {
    auto it = e.ram.find(key);
    if (it == e.ram.end()) return;
    if (e.ram_used >= it->second.size) {
        e.ram_used -= it->second.size;
    } else {
        e.ram_used = 0;
    }
    e.ram.erase(it);
}

// Best-effort spill of one evicted pageable blob into the Tier-2 directory.  The container
// carries the host token mirror, cached logits, every state chunk and the partial
// (SWA ring + shortconv) tail so a later swap_load is seamless.
static bool ram_spill(Eng & e, const std::string & key, const RamEntry & ent) {
    if (e.nvme_cache_dir.empty() || ent.size == 0) return false;
    std::error_code ec;
    std::filesystem::create_directories(e.nvme_cache_dir, ec);
    StageWriter w(e, nvme_path_for(e, key));
    if (!w.ok()) return false;
    const NvmeHeader h{kNvmeMagic, kNvmeVersion, (uint64_t) ent.size,
                       (uint64_t) ent.tokens.size(),
                       (uint32_t) (ent.logits_ok ? 1 : 0),
                       (uint32_t) ent.chunks.size(),
                       (uint32_t) ent.shortconv.size(),
                       (uint32_t) std::max(0, ent.budget)};
    if (!w.write(&h, sizeof h)) return false;
    if (!ent.tokens.empty()) {
        std::vector<int32_t> toks(ent.tokens.begin(), ent.tokens.end());
        if (!w.write(toks.data(), toks.size() * sizeof(int32_t))) return false;
    }
    if (ent.logits_ok && !ent.logits.empty()) {
        if (!w.write(ent.logits.data(), ent.logits.size() * sizeof(float))) return false;
    }
    std::vector<uint64_t> chunk_bytes;
    chunk_bytes.reserve(ent.chunks.size());
    for (const auto & chunk : ent.chunks) chunk_bytes.push_back((uint64_t) chunk.size());
    if (!chunk_bytes.empty() &&
        !w.write(chunk_bytes.data(), chunk_bytes.size() * sizeof(uint64_t))) {
        return false;
    }
    if (!ent.shortconv.empty() &&
        !w.write(ent.shortconv.data(), ent.shortconv.size())) {
        return false;
    }
    for (const auto & chunk : ent.chunks) {
        if (!chunk.empty() && !w.write(chunk.data(), chunk.size())) return false;
    }
    w.close();
    ++e.nvme_spills;
    return true;
}

static void ram_evict_for(Eng & e, size_t need) {
    const size_t cap = ram_cap_bytes(e);
    while (e.ram_used + need > cap && !e.ram.empty()) {
        auto victim = e.ram.begin();
        for (auto it = e.ram.begin(); it != e.ram.end(); ++it) {
            if (it->second.stamp < victim->second.stamp) victim = it;
        }
        const std::string key = victim->first;
        ram_spill(e, key, victim->second);   // best effort; NVMe Tier-2 is optional
        ram_drop(e, key);
        ++e.ram_evictions;
    }
}

class PipelinedStateWriteIo : public llama_io_write_i {
public:
    PipelinedStateWriteIo(Eng & e, std::vector<uint8_t> & blob) : e_(e), blob_(blob) {}
    void write(const void * src, size_t size) override {
        ensure(size);
        std::memcpy(blob_.data() + pos_, src, size);
        pos_ += size;
    }
    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        ensure(size);
        const auto * buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        const bool gpu = e_.dma_pinned && e_.dma_stream && buf &&
            ggml_backend_buffer_get_type(const_cast<ggml_backend_buffer_t>(buf)) == ggml_backend_dev_buffer_type(e_.dma_dev);
        const size_t slot_bytes = std::min<size_t>(16u << 20, (e_.dma_bytes / kDmaRingSlots) & ~size_t(4095));
        if (!gpu || slot_bytes == 0) {
            ggml_backend_tensor_get(tensor, blob_.data() + pos_, offset, size);
        } else {
            for (size_t off = 0; off < size; ) {
                const size_t n = std::min(slot_bytes, size - off);
                const int slot = (int) ((off / slot_bytes) % kDmaRingSlots);
                uint8_t * slot_ptr = e_.dma_ptr + (size_t) slot * slot_bytes;
                ggml_backend_tensor_get_async(e_.dma_stream, tensor,
                    slot_ptr, offset + off, n);
                ggml_backend_event_record(e_.dma_events[slot], e_.dma_stream);
                ggml_backend_event_synchronize(e_.dma_events[slot]);
                e_.parallel_copy(blob_.data() + pos_ + off, slot_ptr, n);
                off += n;
            }
        }
        pos_ += size;
    }
    size_t n_bytes() override { return pos_; }
private:
    void ensure(size_t n) { if (pos_ + n > blob_.size()) throw std::runtime_error("state write overflow"); }
    Eng & e_; std::vector<uint8_t> & blob_; size_t pos_ = 0;
};

class PipelinedStateReadIo : public llama_io_read_i {
public:
    PipelinedStateReadIo(Eng & e, const std::vector<uint8_t> & blob, bool streaming_copy = false)
        : e_(e), blob_(blob),
          slot_bytes_((e.dma_bytes / kDmaRingSlots) & ~size_t(4095)),
          streaming_copy_(streaming_copy) {}
    void read(void * dst, size_t size) override {
        ensure(size); std::memcpy(dst, blob_.data() + pos_, size); pos_ += size;
    }
    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        ensure(size);
        const size_t data_pos = pos_;
        pos_ += size;
        const auto * buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        const bool gpu = e_.dma_pinned && e_.dma_stream && buf &&
            ggml_backend_buffer_get_type(const_cast<ggml_backend_buffer_t>(buf)) == ggml_backend_dev_buffer_type(e_.dma_dev);
        if (!gpu || slot_bytes_ == 0) {
            ggml_backend_tensor_set(tensor, blob_.data() + data_pos, offset, size);
            return;
        }
        if (streaming_copy_) {
            e_.wait_stream_copied(data_pos + size);
            ggml_backend_tensor_set_async(e_.dma_stream, tensor,
                e_.dma_ptr + data_pos, offset, size);
            return;
        }
        for (size_t off = 0; off < size; ) {
            const size_t n = std::min(slot_bytes_ - cur_off_, size - off);
            uint8_t * slot_ptr = e_.dma_ptr + (size_t) slot_ * slot_bytes_;
            e_.parallel_copy(slot_ptr + cur_off_, blob_.data() + data_pos + off, n);
            ggml_backend_tensor_set_async(e_.dma_stream, tensor,
                slot_ptr + cur_off_, offset + off, n);
            off += n;
            cur_off_ += n;
            if (cur_off_ == slot_bytes_) {
                advance_slot();
            }
        }
    }
    void discard() override {
        if (e_.dma_stream) ggml_backend_synchronize(e_.dma_stream);
        cur_off_ = 0;
    }
    size_t n_bytes() override { return pos_; }
    void flush() {
        if (cur_off_ > 0) advance_slot();
        if (e_.dma_stream) ggml_backend_synchronize(e_.dma_stream);
    }
private:
    void advance_slot() {
        if (cur_off_ > 0) ggml_backend_event_record(e_.dma_events[slot_], e_.dma_stream);
        ++ring_idx_;
        slot_ = (int) (ring_idx_ % kDmaRingSlots);
        cur_off_ = 0;
        if (ring_idx_ >= (size_t) kDmaRingSlots) {
            ggml_backend_event_synchronize(e_.dma_events[slot_]);
        }
    }
    void ensure(size_t n) { if (pos_ + n > blob_.size()) throw std::runtime_error("state read overflow"); }
    Eng & e_;
    const std::vector<uint8_t> & blob_;
    size_t slot_bytes_ = 0;
    size_t pos_ = 0;
    size_t ring_idx_ = 0;
    int slot_ = 0;
    size_t cur_off_ = 0;
    bool streaming_copy_ = false;
};

static long long ram_save_seq(Eng & e, const std::string & key, int seq,
                              const Toks & tokens, const Logits & logits, bool logits_ok,
                              int budget, double * ms_out, bool * pinned_out) {
    if (e.ram_cache_mib <= 0) {
        throw std::runtime_error("ram_save: --ram-cache-mib is 0 (tier-1 disabled)");
    }
    const size_t cap = ram_cap_bytes(e);
    const size_t full = llama_state_seq_get_size(e.ctx, seq);
    if (full == 0) {
        throw std::runtime_error("ram_save: llama_state_seq_get_size returned 0");
    }
    const bool direct_nvme = full > cap && !e.nvme_cache_dir.empty();
    if (full > cap && !direct_nvme) {
        throw std::runtime_error("ram_save: state " + std::to_string(full) +
                                 " bytes exceeds ram cap " + std::to_string(cap));
    }
    ram_drop(e, key);
    ram_evict_for(e, direct_nvme ? cap : full);   // free Tier-1 DRAM before staging

    if (direct_nvme) {
        // Zero-extra-RAM streaming spill: write GPU tensors straight through the bounded
        // DMA staging buffer to the Tier-2 NVMe file without allocating a multi-GB vector.
        std::error_code ec;
        std::filesystem::create_directories(e.nvme_cache_dir, ec);
        std::fstream f(std::filesystem::path(nvme_path_for(e, key)),
                       std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
        if (!f.good()) {
            throw std::runtime_error("ram_save: cannot open direct nvme spill file");
        }
        const int eff_budget = budget > 0 ? budget : seq_budget(e, seq);
        NvmeHeader h{kNvmeMagic, kNvmeVersion, 0ULL,
                     (uint64_t) tokens.size(),
                     (uint32_t) (logits_ok ? 1 : 0),
                     1u, 0u, (uint32_t) std::max(0, eff_budget)};
        f.write(reinterpret_cast<const char *>(&h), sizeof h);
        if (!tokens.empty()) {
            std::vector<int32_t> toks(tokens.begin(), tokens.end());
            f.write(reinterpret_cast<const char *>(toks.data()),
                    (std::streamsize) (toks.size() * sizeof(int32_t)));
        }
        if (logits_ok && !logits.empty()) {
            f.write(reinterpret_cast<const char *>(logits.data()),
                    (std::streamsize) (logits.size() * sizeof(float)));
        }
        const std::streampos chunk_len_pos = f.tellp();
        uint64_t chunk_len = 0;
        f.write(reinterpret_cast<const char *>(&chunk_len), sizeof chunk_len);
        if (!f) throw std::runtime_error("ram_save: nvme header write failed");

        class NvmeStreamWriteIo : public llama_io_write_i {
        public:
            NvmeStreamWriteIo(Eng & e, std::fstream & f) : e_(e), f_(f) {}
            void write(const void * src, size_t size) override {
                f_.write(reinterpret_cast<const char *>(src), (std::streamsize) size);
                if (!f_) throw std::runtime_error("nvme stream write failed");
                pos_ += size;
            }
            void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
                const size_t chunk = e_.dma_bytes ? std::min<size_t>(16u << 20, e_.dma_bytes) : (4u << 20);
                std::vector<uint8_t> tmp;
                uint8_t * buf = e_.dma_ptr;
                if (!buf) {
                    tmp.resize(chunk);
                    buf = tmp.data();
                }
                const auto * tbuf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
                const bool gpu = e_.dma_pinned && e_.dma_stream && tbuf &&
                    ggml_backend_buffer_get_type(const_cast<ggml_backend_buffer_t>(tbuf)) ==
                        ggml_backend_dev_buffer_type(e_.dma_dev);
                for (size_t off = 0; off < size; off += chunk) {
                    const size_t n = std::min(chunk, size - off);
                    if (gpu) {
                        ggml_backend_tensor_get_async(e_.dma_stream, tensor, buf, offset + off, n);
                        ggml_backend_synchronize(e_.dma_stream);
                    } else {
                        ggml_backend_tensor_get(tensor, buf, offset + off, n);
                    }
                    f_.write(reinterpret_cast<const char *>(buf), (std::streamsize) n);
                    if (!f_) throw std::runtime_error("nvme stream tensor write failed");
                }
                pos_ += size;
            }
            size_t n_bytes() override { return pos_; }
        private:
            Eng & e_;
            std::fstream & f_;
            size_t pos_ = 0;
        };

        const double t0 = now_s();
        NvmeStreamWriteIo io(e, f);
        const uint32_t magic = 0xaf143cd8u;
        const int32_t sequence = seq;
        io.write(&magic, sizeof magic);
        io.write(&sequence, sizeof sequence);
        e.mem->state_write(io, seq, 0);
        if (ms_out) *ms_out = (now_s() - t0) * 1000.0;
        if (pinned_out) *pinned_out = false;
        chunk_len = (uint64_t) io.n_bytes();
        h.total_bytes = chunk_len;
        f.seekp(0);
        f.write(reinterpret_cast<const char *>(&h), sizeof h);
        f.seekp(chunk_len_pos);
        f.write(reinterpret_cast<const char *>(&chunk_len), sizeof chunk_len);
        f.close();
        if (!f) throw std::runtime_error("ram_save: nvme header patch failed");
        ++e.nvme_spills;
        ++e.ram_evictions;
        return (long long) chunk_len;
    }

    RamEntry ent;
    ent.tokens    = tokens;
    ent.logits    = logits;
    ent.logits_ok = logits_ok;
    ent.budget    = budget > 0 ? budget : seq_budget(e, seq);
    ent.chunks.resize(1);

    const double t0 = now_s();

    const size_t state_size = llama_state_seq_get_size(e.ctx, seq);
    ent.chunks[0].resize(8 + state_size);
    PipelinedStateWriteIo io(e, ent.chunks[0]);
    const uint32_t magic = 0xaf143cd8u;
    const int32_t sequence = seq;
    io.write(&magic, sizeof magic); io.write(&sequence, sizeof sequence);
    e.mem->state_write(io, seq, 0);
    ent.chunks[0].resize(io.n_bytes());
    if (ms_out) *ms_out = (now_s() - t0) * 1000.0;

    size_t total = ent.chunks[0].size();
    ent.size  = total;
    ent.stamp = ++e.ram_clock;
    if (pinned_out) *pinned_out = false;   // entries are pageable by design

    if (total > cap) {
        if (!e.nvme_cache_dir.empty() && ram_spill(e, key, ent)) {
            ++e.ram_evictions;
            return (long long) total;
        }
        throw std::runtime_error("ram_save: chunked state " + std::to_string(total) +
                                 " bytes exceeds ram cap " + std::to_string(cap));
    }

    ram_evict_for(e, total);
    e.ram_used += ent.size;
    e.ram[key] = std::move(ent);
    return (long long) total;
}

static void restore_entry(Eng & e, int seq, const RamEntry & ent) {
    if (ent.chunks.size() != 1 || ent.chunks[0].size() < 8) throw std::runtime_error("ram_load: invalid state blob");
    const auto & blob = ent.chunks[0];
    uint32_t magic = 0; int32_t stored_seq = 0;
    std::memcpy(&magic, blob.data(), sizeof magic);
    std::memcpy(&stored_seq, blob.data() + sizeof magic, sizeof stored_seq);
    // Cross-sequence restore is intentional: only the magic guards the blob.  The
    // stored sequence id is diagnostic and must not gate a defrag reload or swap.
    (void) stored_seq;
    if (magic != 0xaf143cd8u) throw std::runtime_error("ram_load: invalid state header");
    e.budget[seq] = ent.budget > 0
                        ? ent.budget
                        : std::max(kMinBudgetTokens, align_cells_up((int) ent.tokens.size()));
    clear_seq(e, seq);
    const bool streaming = e.dma_pinned && e.dma_stream && blob.size() <= e.dma_bytes &&
        e.start_stream_copy(e.dma_ptr, blob.data(), blob.size());
    PipelinedStateReadIo io(e, blob, streaming);
    uint32_t ignored_magic = 0; int32_t ignored_seq = 0;
    io.read(&ignored_magic, sizeof ignored_magic); io.read(&ignored_seq, sizeof ignored_seq);
    try {
        e.mem->state_read(io, seq, 0);
        if (streaming) e.finish_stream_copy();
        io.flush();
    } catch (...) {
        if (streaming) e.finish_stream_copy();
        io.discard();
        throw;
    }
}

// Restore a cached sequence state into seq; returns false on an LRU miss.
static bool ram_load_seq(Eng & e, const std::string & key, int seq, double * ms_out,
                         bool * logits_restored) {
    auto it = e.ram.find(key);
    if (it == e.ram.end()) {
        ++e.ram_misses;
        return false;
    }
    RamEntry & ent = it->second;
    const double t0 = now_s();
    restore_entry(e, seq, ent);
    if (ms_out) *ms_out = (now_s() - t0) * 1000.0;
    e.host[seq] = ent.tokens;
    const bool restored = ent.logits_ok && !ent.logits.empty();
    if (restored) {
        e.logits[seq]    = ent.logits;
        e.logits_ok[seq] = true;
    } else {
        e.logits.erase(seq);
        e.logits_ok[seq] = false;
    }
    if (logits_restored) *logits_restored = restored;
    ent.stamp = ++e.ram_clock;
    ++e.ram_hits;
    return true;
}

// Restore a serialized state blob from the Tier-2 NVMe directory.
static bool nvme_load_seq(Eng & e, const std::string & key, int seq, double * ms_out,
                          bool * logits_restored) {
    if (e.nvme_cache_dir.empty()) {
        ++e.nvme_misses;
        return false;
    }
    const std::string path = nvme_path_for(e, key);
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        ++e.nvme_misses;
        return false;
    }
    StageReader r(e, path);
    if (!r.ok()) {
        ++e.nvme_misses;
        return false;
    }
    NvmeHeader h{};
    if (!r.read(&h, sizeof h) || h.magic != kNvmeMagic || h.version != kNvmeVersion) {
        ++e.nvme_misses;
        return false;
    }
    if (h.total_bytes == 0 || h.total_bytes > (8ULL << 30) ||
        h.n_tokens > (1ULL << 24) || h.n_chunks == 0 ||
        h.n_chunks != 1 || h.shortconv_bytes != 0) {
        ++e.nvme_misses;
        return false;
    }
    std::vector<int32_t> toks((size_t) h.n_tokens);
    if (!toks.empty() && !r.read(toks.data(), toks.size() * sizeof(int32_t))) {
        ++e.nvme_misses;
        return false;
    }
    Logits lg;
    if (h.logits_ok) {
        lg.resize((size_t) e.n_vocab);
        if (!r.read(lg.data(), lg.size() * sizeof(float))) {
            ++e.nvme_misses;
            return false;
        }
    }
    std::vector<uint64_t> chunk_bytes((size_t) h.n_chunks);
    if (!r.read(chunk_bytes.data(), chunk_bytes.size() * sizeof(uint64_t))) {
        ++e.nvme_misses;
        return false;
    }
    uint64_t total = (uint64_t) h.shortconv_bytes;
    for (uint64_t n : chunk_bytes) {
        if (n == 0 || n > (8ULL << 30)) {
            ++e.nvme_misses;
            return false;
        }
        total += n;
    }
    if (total != h.total_bytes) {
        ++e.nvme_misses;
        return false;
    }

    class NvmeStreamReadIo : public llama_io_read_i {
    public:
        NvmeStreamReadIo(Eng & e, StageReader & r, size_t limit)
            : e_(e), r_(r), limit_(limit) {}
        void read(void * dst, size_t size) override {
            if (pos_ + size > limit_ || !r_.read(dst, size)) {
                throw std::runtime_error("nvme stream read failed");
            }
            pos_ += size;
        }
        void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
            if (pos_ + size > limit_) throw std::runtime_error("nvme stream read overflow");
            const size_t slot_bytes = e_.dma_bytes ? std::min<size_t>(16u << 20, e_.dma_bytes) : (4u << 20);
            std::vector<uint8_t> tmp;
            uint8_t * buf = e_.dma_ptr;
            if (!buf) {
                tmp.resize(slot_bytes);
                buf = tmp.data();
            }
            const auto * tbuf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
            const bool gpu = e_.dma_pinned && e_.dma_stream && tbuf &&
                ggml_backend_buffer_get_type(const_cast<ggml_backend_buffer_t>(tbuf)) ==
                    ggml_backend_dev_buffer_type(e_.dma_dev);
            for (size_t off = 0; off < size; off += slot_bytes) {
                const size_t n = std::min(slot_bytes, size - off);
                if (!r_.read(buf, n)) throw std::runtime_error("nvme stream tensor read failed");
                if (gpu) {
                    ggml_backend_tensor_set_async(e_.dma_stream, tensor, buf, offset + off, n);
                    ggml_backend_synchronize(e_.dma_stream);
                } else {
                    ggml_backend_tensor_set(tensor, buf, offset + off, n);
                }
            }
            pos_ += size;
        }
        void discard() override {
            if (e_.dma_stream) ggml_backend_synchronize(e_.dma_stream);
        }
        size_t n_bytes() override { return pos_; }
    private:
        Eng & e_;
        StageReader & r_;
        size_t limit_ = 0;
        size_t pos_ = 0;
    };

    const Toks loaded_toks(toks.begin(), toks.end());
    e.budget[seq] = h.reserved > 0
                        ? (int) h.reserved
                        : std::max(kMinBudgetTokens, align_cells_up((int) loaded_toks.size()));
    clear_seq(e, seq);

    const double t0 = now_s();
    NvmeStreamReadIo io(e, r, (size_t) chunk_bytes[0]);
    uint32_t magic = 0;
    int32_t stored_seq = 0;
    io.read(&magic, sizeof magic);
    io.read(&stored_seq, sizeof stored_seq);
    (void) stored_seq;
    if (magic != 0xaf143cd8u) {
        ++e.nvme_misses;
        return false;
    }
    e.mem->state_read(io, seq, 0);
    if (e.dma_stream) ggml_backend_synchronize(e.dma_stream);
    if (ms_out) *ms_out = (now_s() - t0) * 1000.0;
    e.host[seq] = loaded_toks;
    const bool restored = (h.logits_ok != 0) && !lg.empty();
    RamEntry ent;
    ent.logits = std::move(lg);
    if (restored) {
        e.logits[seq]    = ent.logits;
        e.logits_ok[seq] = true;
    } else {
        e.logits.erase(seq);
        e.logits_ok[seq] = false;
    }
    if (logits_restored) *logits_restored = restored;
    ++e.nvme_hits;
    return true;
}

// Truncate/repair [start, total): keep [0, start) through the scratch sequence, clear the
// whole sequence, restore the prefix, then re-decode the suffix.  With n_rs_seq = 0 the
// full seq_rm is the only removal that always succeeds, and the scratch copy is zero-copy
// in the unified attention buffer.  If start <= 0 this is a full re-prefill.
// Reset a sequence's recurrent (shortconv) tail without touching its attention KV cells:
// copying [0, 0) from an empty scratch sequence is a no-op on mem_attn and clears tail_dst
// in mem_recr so the next llama_decode can begin cleanly at any position.
static void reset_recurrent(Eng & e, int seq) {
    clear_seq(e, e.scratch);
    llama_memory_seq_cp(e.mem, e.scratch, seq, 0, 0);
}

static Logits rebuild_suffix(Eng & e, int seq, const Toks & toks, int start, bool want_last,
                             bool exact_start = false) {
    start = std::max(0, std::min(start, (int) toks.size()));
    const int keep = exact_start
                         ? start
                         : (e.swa_full ? std::max(0, start - kRecurrentTail)
                                       : std::max(0, start - kSwaWindow));
    if (keep > 0) {
        if (seq == e.scratch) throw std::runtime_error("scratch sequence cannot be rebuilt");
        clear_seq(e, e.scratch);
        llama_memory_seq_cp(e.mem, seq, e.scratch, 0, keep);
    }
    clear_seq(e, seq);
    if (keep > 0) {
        llama_memory_seq_cp(e.mem, e.scratch, seq, 0, keep);
        clear_seq(e, e.scratch);
        llama_memory_seq_cp(e.mem, e.scratch, seq, 0, 0);
    }
    const Toks tail(toks.begin() + keep, toks.end());
    return decode_tokens(e, seq, keep, tail, want_last);
}

static Toks slice_of(const Toks & t, int p0, int p1) {
    p0 = std::max(0, std::min(p0, (int) t.size()));
    p1 = std::max(p0, std::min(p1, (int) t.size()));
    return Toks(t.begin() + p0, t.begin() + p1);
}

static void add_state(Eng & e, int seq, json & r) {
    r["n_tokens"] = (int) e.host[seq].size();
    r["pos_min"]  = (int) llama_memory_seq_pos_min(e.mem, seq);
    r["pos_max"]  = (int) llama_memory_seq_pos_max(e.mem, seq);
    r["logits_cached"] = e.logits_ok[seq] && !e.logits[seq].empty();
}

// Purge masked zombie cells from the W=1024 iSWA ring buffer after long decodes without
// touching kv_base (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY is a strict no-op on non-SWA KV).
static void compact_swa_ring(Eng & e, int seq) {
    if (e.swa_full) return;
    auto it = e.host.find(seq);
    if (it == e.host.end() || (int) it->second.size() <= kSwaWindow) return;
    const size_t sz = llama_state_seq_get_size_ext(e.ctx, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (sz == 0) return;
    std::vector<uint8_t> buf(sz);
    const size_t nw = llama_state_seq_get_data_ext(e.ctx, buf.data(), buf.size(), seq,
                                                   LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (nw == 0) return;
    if (llama_state_seq_set_data_ext(e.ctx, buf.data(), nw, seq,
                                     LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        throw std::runtime_error("compact_swa_ring failed on seq " + std::to_string(seq));
    }
}

// ---------------------------------------------------------------------------------------------
// ops
// ---------------------------------------------------------------------------------------------
static json op_swap_save(Eng & e, const json & c);
static json op_swap_load(Eng & e, const json & c);

// Prepend K sacrificial newline/space tokens, decode K+N, shift [K, K+N) -> [0, N) in the
// unified buffer via the scratch sequence, then refresh the W=1024 tail so kv_swa,
// shortconv and the logits are exact for [0, N).  Returns the number of sacrificial tokens.
static int create_with_bos_strip(Eng & e, int seq, const Toks & toks, int K, Logits & out) {
    K = std::max(0, K);
    if (K == 0 || toks.empty()) {
        out = decode_tokens(e, seq, 0, toks, true);
        return 0;
    }
    clear_seq(e, seq);
    Toks pad = tokenize(e.vocab, " \n \n \n \n \n \n \n \n", false, false);
    if ((int) pad.size() >= K) {
        pad.resize((size_t) K);
    } else {
        if (pad.empty()) pad.push_back(0);
        while ((int) pad.size() < K) pad.push_back(pad.back());
    }
    Toks all = pad;
    all.insert(all.end(), toks.begin(), toks.end());
    const int N = (int) toks.size();
    decode_tokens(e, seq, 0, all, false);

    // Keep [K, K + keep_n) where keep_n = max(0, N - kRecurrentTail), shift down by -K
    // so both kv_base and kv_swa preserve the BOS-stripped KV without duplicate cells,
    // then decode only the final min(N, kRecurrentTail) tokens at [keep_n, N) to prime
    // shortconv (l_cache = 4) and produce exact final logits.
    const int tail = std::min(kRecurrentTail, N);
    const int keep_n = N - tail;
    if (keep_n > 0) {
        clear_seq(e, e.scratch);
        llama_memory_seq_cp(e.mem, seq, e.scratch, K, K + keep_n);
        clear_seq(e, seq);
        llama_memory_seq_cp(e.mem, e.scratch, seq, 0, -1);
        clear_seq(e, e.scratch);
        llama_memory_seq_add(e.mem, seq, K, K + keep_n, -K);
        reset_recurrent(e, seq);
    } else {
        clear_seq(e, seq);
    }
    out = decode_tokens(e, seq, keep_n, slice_of(toks, keep_n, N), true);
    return K;
}

static json op_create(Eng & e, const json & c) {
    const int seq = c.value("seq", 0);
    if (seq == e.scratch) throw std::runtime_error("seq is the reserved scratch sequence");
    const Toks toks = op_tokens(c, e.vocab);
    const int K = std::max(0, c.value("bos_strip", 0));
    clear_seq(e, seq);
    const double t0 = now_s();
    Logits l;
    const int stripped = create_with_bos_strip(e, seq, toks, K, l);
    const double prefill_ms = (now_s() - t0) * 1000.0;
    e.host[seq] = toks;
    assign_budget(e, seq, c.value("budget", 0));
    e.logits[seq] = std::move(l);
    e.logits_ok[seq] = !toks.empty();
    compact_swa_ring(e, seq);
    json r{{"op", "create"}, {"prefill_ms", prefill_ms}};
    if (K > 0 && stripped > 0) r["bos_strip"] = stripped;
    add_state(e, seq, r);
    return r;
}

// One-shot cartridge compile: create with a stripped BOS prefix and, when a path is
// given, persist the result (ram:// paths go to the Tier-1 cache).
static json op_compile_cartridge(Eng & e, const json & c) {
    const int seq = c.value("seq", 0);
    const std::string path = c.value("path", std::string{});
    json create = c;
    create["op"] = "create";
    json r = op_create(e, create);
    r["op"] = "compile_cartridge";
    if (!path.empty()) {
        json save{{"op", "swap_save"}, {"seq", seq}, {"path", path}};
        if (c.contains("cache_ram")) save["cache_ram"] = c.at("cache_ram");
        if (c.contains("tier"))      save["tier"]      = c.at("tier");
        r["swap"] = op_swap_save(e, save);
        r["path"] = path;
    }
    return r;
}

static json op_append(Eng & e, const json & c) {
    const int seq = c.value("seq", 0);
    if (seq == e.scratch) throw std::runtime_error("seq is the reserved scratch sequence");
    auto it = e.host.find(seq);
    if (it == e.host.end()) throw std::runtime_error("append: unknown seq " + std::to_string(seq));
    const Toks add = op_tokens(c, e.vocab);
    const int pos0 = (int) it->second.size();
    admit_budget(e, seq, pos0 + (int) add.size());
    Logits l = decode_tokens(e, seq, pos0, add, true);
    it->second.insert(it->second.end(), add.begin(), add.end());
    assign_budget(e, seq, c.value("budget", 0));
    if (!add.empty()) {
        e.logits[seq] = std::move(l);
        e.logits_ok[seq] = true;
    }
    compact_swa_ring(e, seq);
    json r{{"op", "append"}};
    add_state(e, seq, r);
    return r;
}

static json op_slice(Eng & e, const json & c) {
    const int seq = c.value("seq", 0);
    if (seq == e.scratch) throw std::runtime_error("seq is the reserved scratch sequence");
    auto it = e.host.find(seq);
    if (it == e.host.end()) throw std::runtime_error("slice: unknown seq " + std::to_string(seq));
    const Toks & old = it->second;
    const int n = (int) old.size();
    int p0 = c.value("p0", 0);
    int p1 = c.value("p1", n);
    const int keep_tail = c.value("keep_tail", 0);
    if (keep_tail > 0 && p0 >= 0 && p0 <= n) {
        const int avail = std::max(0, n - p0 - keep_tail);
        p1 = p0 + (avail - (avail % kCellAlign));
    }
    if (p0 < 0 || p1 < p0 || p1 > n) {
        throw std::runtime_error("slice: bad span [" + std::to_string(p0) + ", " +
                                 std::to_string(p1) + ") for n=" + std::to_string(n));
    }
    if (p0 == p1) {
        json r{{"op", "slice"}, {"dropped", 0}};
        add_state(e, seq, r);
        return r;
    }
    Toks nt = slice_of(old, 0, p0);
    const Toks suf = slice_of(old, p1, n);
    nt.insert(nt.end(), suf.begin(), suf.end());
    Logits l = rebuild_suffix(e, seq, nt, p0, true);
    e.host[seq] = nt;
    if (c.contains("budget")) assign_budget_exact(e, seq, c.value("budget", 0));
    else                      assign_budget(e, seq, 0);
    e.logits[seq] = std::move(l);
    e.logits_ok[seq] = !nt.empty();
    compact_swa_ring(e, seq);
    json r{{"op", "slice"},
           {"p0", p0},
           {"p1", p1},
           {"dropped", p1 - p0},
           {"new_total", (int) nt.size()},
           {"redecode_tokens", (int) nt.size() - p0}};
    add_state(e, seq, r);
    return r;
}

static json op_splice(Eng & e, const json & c) {
    const int dst = c.value("dst", 0);
    if (dst == e.scratch) throw std::runtime_error("dst is the reserved scratch sequence");
    if (!c.contains("segments") || !c.at("segments").is_array() ||
        c.at("segments").empty()) {
        throw std::runtime_error("splice: segments must be a non-empty array");
    }
    const int R = c.value("R", kSeamRepair);
    const int W = c.value("W", kSwaWindow);

    struct Seg {
        int seq;
        int p0;
        int p1;
        Toks toks;
    };
    std::vector<Seg> segs;
    std::vector<int> lens;
    for (const auto & s : c.at("segments")) {
        const int src = s.value("seq", 0);
        if (src == e.scratch) throw std::runtime_error("splice: source is the scratch sequence");
        auto it = e.host.find(src);
        if (it == e.host.end()) throw std::runtime_error("splice: unknown seq " + std::to_string(src));
        const int n = (int) it->second.size();
        int p0 = s.value("p0", 0);
        int p1 = s.value("p1", n);
        if (p0 < 0 || p1 < p0 || p1 > n) {
            throw std::runtime_error("splice: bad span [" + std::to_string(p0) + ", " +
                                     std::to_string(p1) + ") on seq " + std::to_string(src));
        }
        segs.push_back(Seg{src, p0, p1, slice_of(it->second, p0, p1)});
        lens.push_back(p1 - p0);
    }

    const SplicePlan plan = plan_splice(lens, R, W);
    Toks out;
    out.reserve(plan.total);
    for (const auto & s : segs) out.insert(out.end(), s.toks.begin(), s.toks.end());

    // Build the destination from the source KV cells.  A segment whose destination offset
    // equals its source position can be copied zero-copy; otherwise it is decoded.
    clear_seq(e, dst);
    for (size_t j = 0; j < segs.size(); ++j) {
        const Seg & s = segs[j];
        const int off = plan.offsets[j];
        const int len = (int) s.toks.size();
        const int seg_end = off + len;
        if (off >= plan.tail_start) {
            // Entire segment falls inside the W=1024 tail refresh below.
            continue;
        }
        const int copy_end_global = std::min(seg_end, plan.tail_start);
        const int keep_len = copy_end_global - off;
        const bool same_layout = (s.seq != dst) && (off == s.p0);
        const int rr = (j > 0) ? std::min(plan.repair[j], keep_len) : 0;
        if (same_layout) {
            if (rr > 0) {
                reset_recurrent(e, dst);
                decode_tokens(e, dst, off, slice_of(s.toks, 0, rr), false);
            }
            if (s.p0 + rr < s.p0 + keep_len) {
                llama_memory_seq_cp(e.mem, s.seq, dst, s.p0 + rr, s.p0 + keep_len);
            }
        } else {
            reset_recurrent(e, dst);
            decode_tokens(e, dst, off, slice_of(s.toks, 0, keep_len), false);
        }
    }

    // W=1024 tail refresh: re-decode the last ring window on top of the joined prefix,
    // which also lands the exact 4-token recurrent state at the new tail.
    reset_recurrent(e, dst);
    Logits l = decode_tokens(e, dst, plan.tail_start,
                             slice_of(out, plan.tail_start, (int) out.size()), true);
    e.host[dst] = out;
    e.logits[dst] = std::move(l);
    e.logits_ok[dst] = !out.empty();
    compact_swa_ring(e, dst);

    json r{{"op", "splice"},
           {"dst", dst},
           {"segments", (int) segs.size()},
           {"R", R},
           {"W", W},
           {"total", plan.total},
           {"offsets", plan.offsets},
           {"repair", plan.repair},
           {"tail_start", plan.tail_start},
           {"tail_tokens", plan.tail_tokens}};
    add_state(e, dst, r);
    return r;
}

static json op_clone(Eng & e, const json & c) {
    const int src = c.value("src", 0);
    const int dst = c.value("dst", 1);
    if (src == e.scratch || dst == e.scratch) {
        throw std::runtime_error("clone: the scratch sequence cannot be a session");
    }
    auto it = e.host.find(src);
    if (it == e.host.end()) throw std::runtime_error("clone: unknown src seq " + std::to_string(src));
    if (src == dst) {
        json r{{"op", "clone"}, {"src", src}, {"dst", dst}, {"bytes_copied", 0}};
        add_state(e, dst, r);
        return r;
    }
    const Toks tokens = it->second;
    const bool   has_l  = e.logits_ok[src] && !e.logits[src].empty();
    const Logits l      = has_l ? e.logits[src] : Logits{};

    clear_seq(e, dst);
    llama_memory_seq_cp(e.mem, src, dst, 0, -1);
    e.host[dst] = tokens;
    assign_budget_exact(e, dst, seq_budget(e, src));
    if (has_l) {
        e.logits[dst] = l;
        e.logits_ok[dst] = true;
    }
    json r{{"op", "clone"}, {"src", src}, {"dst", dst}, {"copied_tokens", (int) tokens.size()}};
    add_state(e, dst, r);
    return r;
}

static json op_resize(Eng & e, const json & c) {
    const int seq = c.value("seq", 0);
    if (seq == e.scratch) throw std::runtime_error("seq is the reserved scratch sequence");
    auto it = e.host.find(seq);
    if (it == e.host.end()) throw std::runtime_error("resize: unknown seq " + std::to_string(seq));
    const int cap = c.value("cap", c.value("cap_tokens", 0));
    const Toks & old = it->second;
    const int n = (int) old.size();
    const ResizePlan p = plan_resize(n, cap);
    if (n <= cap && cap > 0) {
        assign_budget_exact(e, seq, cap);
        json r{{"op", "resize"}, {"cap", cap}, {"before", n}, {"after", n}, {"compacted", false}};
        add_state(e, seq, r);
        return r;
    }
    Toks nt = slice_of(old, 0, p.head);
    const Toks tail = slice_of(old, p.drop_p1, n);
    nt.insert(nt.end(), tail.begin(), tail.end());
    Logits l = rebuild_suffix(e, seq, nt, p.head, true);
    e.host[seq] = nt;
    assign_budget_exact(e, seq, cap);
    e.logits[seq] = std::move(l);
    e.logits_ok[seq] = !nt.empty();
    compact_swa_ring(e, seq);
    json r{{"op", "resize"},
           {"cap", cap},
           {"before", n},
           {"after", (int) nt.size()},
           {"head", p.head},
           {"tail", p.tail},
           {"drop_p0", p.drop_p0},
           {"drop_p1", p.drop_p1},
           {"compacted", true}};
    add_state(e, seq, r);
    return r;
}

static json op_swap_save(Eng & e, const json & c) {
    const int seq = c.value("seq", 0);
    const std::string path = c.value("path", std::string{});
    if (path.empty()) throw std::runtime_error("swap_save: path is required");
    auto it = e.host.find(seq);
    if (it == e.host.end()) throw std::runtime_error("swap_save: unknown seq " + std::to_string(seq));

    const bool to_ram = path.rfind("ram://", 0) == 0 ||
                        c.value("tier", std::string{}) == "ram";
    const bool has_l  = e.logits_ok[seq] && !e.logits[seq].empty();
    const Logits saved = has_l ? e.logits[seq] : Logits{};

    if (to_ram) {
        double ms = 0.0;
        bool pinned = false;
        const long long bytes = ram_save_seq(e, path, seq, it->second, saved, has_l, seq_budget(e, seq), &ms, &pinned);
        json r{{"op", "swap_save"},
               {"path", path},
               {"tier", "ram"},
               {"pinned", pinned},
               {"tokens", (int) it->second.size()},
               {"bytes", bytes},
               {"swap_save_ms", ms},
               {"ram_used_bytes", (long long) e.ram_used}};
        add_state(e, seq, r);
        return r;
    }

    const double t0 = now_s();
    const size_t rc = llama_state_seq_save_file(e.ctx, path.c_str(), seq, it->second.data(),
                                                it->second.size());
    const double ms = (now_s() - t0) * 1000.0;
    if (rc == 0) throw std::runtime_error("swap_save: llama_state_seq_save_file failed");
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(path, ec);
    json r{{"op", "swap_save"},
           {"path", path},
           {"tier", "disk"},
           {"tokens", (int) it->second.size()},
           {"bytes", ec ? 0 : (long long) bytes},
           {"swap_save_ms", ms}};
    if (e.ram_cache_mib > 0 && c.value("cache_ram", false)) {
        double rms = 0.0;
        bool pinned = false;
        try {
            r["ram_bytes"] = ram_save_seq(e, path, seq, it->second, saved, has_l, seq_budget(e, seq), &rms, &pinned);
            r["ram_cached"] = true;
            r["pinned"] = pinned;
            r["ram_used_bytes"] = (long long) e.ram_used;
        } catch (const std::exception & ex) {
            r["ram_cached"] = false;
            r["ram_cache_error"] = ex.what();
        }
    }
    add_state(e, seq, r);
    return r;
}

static json op_swap_load(Eng & e, const json & c) {
    const int seq = c.value("seq", 0);
    const std::string path = c.value("path", std::string{});
    if (path.empty()) throw std::runtime_error("swap_load: path is required");

    const bool from_ram = path.rfind("ram://", 0) == 0;
    double ram_ms = 0.0;
    bool ram_logits = false;
    if (e.ram.find(path) != e.ram.end() || from_ram) {
        if (ram_load_seq(e, path, seq, &ram_ms, &ram_logits)) {
            auto it = e.host.find(seq);
            json r{{"op", "swap_load"},
                   {"path", path},
                   {"tier", "ram"},
                   {"cache_hit", true},
                   {"tokens", it == e.host.end() ? 0 : (int) it->second.size()},
                   {"swap_load_ms", ram_ms},
                   {"logits_restored", ram_logits},
                   {"hits", (long long) e.ram_hits},
                   {"ram_used_bytes", (long long) e.ram_used}};
            add_state(e, seq, r);
            return r;
        }
        if (from_ram && nvme_load_seq(e, path, seq, &ram_ms, &ram_logits)) {
            auto it = e.host.find(seq);
            json r{{"op", "swap_load"},
                   {"path", path},
                   {"tier", "nvme"},
                   {"cache_hit", false},
                   {"tokens", it == e.host.end() ? 0 : (int) it->second.size()},
                   {"swap_load_ms", ram_ms},
                   {"logits_restored", ram_logits},
                   {"nvme_hits", (long long) e.nvme_hits},
                   {"ram_used_bytes", (long long) e.ram_used}};
            add_state(e, seq, r);
            return r;
        }
        throw std::runtime_error("swap_load: ram cache miss for '" + path + "'");
    }

    auto it = e.host.find(seq);
    const int saved_n = it == e.host.end() ? 0 : (int) it->second.size();
    const bool  has_l  = e.logits_ok[seq] && !e.logits[seq].empty();
    const Logits saved  = has_l ? e.logits[seq] : Logits{};

    clear_seq(e, seq);
    std::vector<llama_token> buf((size_t) llama_n_ctx(e.ctx) + 16);
    size_t got = 0;
    const double t0 = now_s();
    const size_t rc = llama_state_seq_load_file(e.ctx, path.c_str(), seq, buf.data(),
                                                buf.size(), &got);
    const double ms = (now_s() - t0) * 1000.0;
    if (rc == 0 || got == 0) throw std::runtime_error("swap_load: llama_state_seq_load_file failed");
    buf.resize(got);
    e.host[seq] = Toks(buf.begin(), buf.end());
    assign_budget_exact(e, seq, 0);
    const bool restored = has_l && saved_n == (int) got;
    if (restored) {
        e.logits[seq] = saved;
        e.logits_ok[seq] = true;
    }
    json r{{"op", "swap_load"},
           {"path", path},
           {"tier", "disk"},
           {"cache_hit", false},
           {"tokens", (int) got},
           {"swap_load_ms", ms},
           {"logits_restored", restored}};
    add_state(e, seq, r);
    return r;
}

// A GKV1 cartridge is loaded only into an empty worker sequence.  The public
// llama state ABI serializes attention streams together; injection therefore
// restores the destination PARTIAL_ONLY stream after copying the document base.
// No decode occurs on the destination sequence.
struct BaseKvProbe {
    int cell_count = 0;
    int pos_min    = -1;
    int pos_max    = -1;
};
static BaseKvProbe probe_base_kv(const Eng & e, int seq);
static int base_cell_count(const Eng & e, int seq);
static int base_pos_min(const Eng & e, int seq);
static int base_pos_max(const Eng & e, int seq);


static long long nvme_stream_save_path(Eng & e, const std::string & path, int seq,
                                       const Toks & tokens, const Logits & logits,
                                       bool logits_ok, int budget, double * ms_out) {
    std::error_code ec;
    auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    std::fstream f(std::filesystem::path(path),
                   std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
    if (!f.good()) {
        throw std::runtime_error("gkv stream save: cannot open " + path);
    }
    const int eff_budget = budget > 0 ? budget : seq_budget(e, seq);
    NvmeHeader h{kNvmeMagic, kNvmeVersion, 0ULL,
                 (uint64_t) tokens.size(),
                 (uint32_t) (logits_ok ? 1 : 0),
                 1u, 0u, (uint32_t) std::max(0, eff_budget)};
    f.write(reinterpret_cast<const char *>(&h), sizeof h);
    if (!tokens.empty()) {
        std::vector<int32_t> toks(tokens.begin(), tokens.end());
        f.write(reinterpret_cast<const char *>(toks.data()),
                (std::streamsize) (toks.size() * sizeof(int32_t)));
    }
    if (logits_ok && !logits.empty()) {
        f.write(reinterpret_cast<const char *>(logits.data()),
                (std::streamsize) (logits.size() * sizeof(float)));
    }
    const std::streampos chunk_len_pos = f.tellp();
    uint64_t chunk_len = 0;
    f.write(reinterpret_cast<const char *>(&chunk_len), sizeof chunk_len);
    if (!f) throw std::runtime_error("gkv stream save: header write failed");

    class GkvStreamWriteIo : public llama_io_write_i {
    public:
        GkvStreamWriteIo(Eng & e, std::fstream & f) : e_(e), f_(f) {}
        void write(const void * src, size_t size) override {
            f_.write(reinterpret_cast<const char *>(src), (std::streamsize) size);
            if (!f_) throw std::runtime_error("gkv stream write failed");
            pos_ += size;
        }
        void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
            const size_t chunk = e_.dma_bytes ? std::min<size_t>(16u << 20, e_.dma_bytes) : (4u << 20);
            std::vector<uint8_t> tmp;
            uint8_t * buf = e_.dma_ptr;
            if (!buf) {
                tmp.resize(chunk);
                buf = tmp.data();
            }
            const auto * tbuf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
            const bool gpu = e_.dma_pinned && e_.dma_stream && tbuf &&
                ggml_backend_buffer_get_type(const_cast<ggml_backend_buffer_t>(tbuf)) ==
                    ggml_backend_dev_buffer_type(e_.dma_dev);
            for (size_t off = 0; off < size; off += chunk) {
                const size_t n = std::min(chunk, size - off);
                if (gpu) {
                    ggml_backend_tensor_get_async(e_.dma_stream, tensor, buf, offset + off, n);
                    ggml_backend_synchronize(e_.dma_stream);
                } else {
                    ggml_backend_tensor_get(tensor, buf, offset + off, n);
                }
                f_.write(reinterpret_cast<const char *>(buf), (std::streamsize) n);
                if (!f_) throw std::runtime_error("gkv stream tensor write failed");
            }
            pos_ += size;
        }
        size_t n_bytes() override { return pos_; }
    private:
        Eng & e_;
        std::fstream & f_;
        size_t pos_ = 0;
    };

    const double t0 = now_s();
    GkvStreamWriteIo io(e, f);
    const uint32_t magic = 0xaf143cd8u;
    const int32_t sequence = seq;
    io.write(&magic, sizeof magic);
    io.write(&sequence, sizeof sequence);
    e.mem->state_write(io, seq, 0);
    if (ms_out) *ms_out = (now_s() - t0) * 1000.0;
    chunk_len = (uint64_t) io.n_bytes();
    h.total_bytes = chunk_len;
    f.seekp(0);
    f.write(reinterpret_cast<const char *>(&h), sizeof h);
    f.seekp(chunk_len_pos);
    f.write(reinterpret_cast<const char *>(&chunk_len), sizeof chunk_len);
    f.close();
    if (!f) throw std::runtime_error("gkv stream save: header patch failed");
    std::error_code sz_ec;
    auto fsz = std::filesystem::file_size(path, sz_ec);
    return sz_ec ? (long long) chunk_len : (long long) fsz;
}

static bool nvme_stream_load_path(Eng & e, const std::string & path, int seq,
                                  double * ms_out, long long * bytes_out) {
    StageReader r(e, path);
    if (!r.ok()) return false;
    NvmeHeader h{};
    if (!r.read(&h, sizeof h) || h.magic != kNvmeMagic || h.version != kNvmeVersion) {
        return false;
    }
    if (h.total_bytes == 0 || h.total_bytes > (8ULL << 30) ||
        h.n_tokens > (1ULL << 24) || h.n_chunks != 1 || h.shortconv_bytes != 0) {
        return false;
    }
    std::vector<int32_t> toks((size_t) h.n_tokens);
    if (!toks.empty() && !r.read(toks.data(), toks.size() * sizeof(int32_t))) {
        return false;
    }
    Logits lg;
    if (h.logits_ok) {
        lg.resize((size_t) e.n_vocab);
        if (!r.read(lg.data(), lg.size() * sizeof(float))) {
            return false;
        }
    }
    uint64_t chunk_len = 0;
    if (!r.read(&chunk_len, sizeof chunk_len) || chunk_len != h.total_bytes) {
        return false;
    }

    class GkvStreamReadIo : public llama_io_read_i {
    public:
        GkvStreamReadIo(Eng & e, StageReader & r, size_t limit)
            : e_(e), r_(r), limit_(limit) {}
        void read(void * dst, size_t size) override {
            if (pos_ + size > limit_ || !r_.read(dst, size)) {
                throw std::runtime_error("gkv stream read failed");
            }
            pos_ += size;
        }
        void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
            if (pos_ + size > limit_) throw std::runtime_error("gkv stream read overflow");
            const size_t slot_bytes = e_.dma_bytes
                ? std::min<size_t>(16u << 20, (e_.dma_bytes / kDmaRingSlots) & ~size_t(4095))
                : (4u << 20);
            std::vector<uint8_t> tmp;
            const auto * tbuf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
            const bool gpu = e_.dma_pinned && e_.dma_stream && slot_bytes > 0 && tbuf &&
                ggml_backend_buffer_get_type(const_cast<ggml_backend_buffer_t>(tbuf)) ==
                    ggml_backend_dev_buffer_type(e_.dma_dev);
            for (size_t off = 0; off < size; off += (gpu ? slot_bytes : (4u << 20))) {
                const size_t n = std::min(gpu ? slot_bytes : (4u << 20), size - off);
                if (gpu) {
                    const int slot = (int) (ring_idx_ % kDmaRingSlots);
                    if (ring_idx_ >= (size_t) kDmaRingSlots) {
                        ggml_backend_event_synchronize(e_.dma_events[slot]);
                    }
                    uint8_t * buf = e_.dma_ptr + (size_t) slot * slot_bytes;
                    if (!r_.read(buf, n)) throw std::runtime_error("gkv stream tensor read failed");
                    ggml_backend_tensor_set_async(e_.dma_stream, tensor, buf, offset + off, n);
                    ggml_backend_event_record(e_.dma_events[slot], e_.dma_stream);
                    ++ring_idx_;
                } else {
                    if (tmp.size() < n) tmp.resize(n);
                    if (!r_.read(tmp.data(), n)) throw std::runtime_error("gkv stream tensor read failed");
                    ggml_backend_tensor_set(tensor, tmp.data(), offset + off, n);
                }
            }
            pos_ += size;
        }
        void discard() override {
            if (e_.dma_stream) ggml_backend_synchronize(e_.dma_stream);
        }
        size_t n_bytes() override { return pos_; }
    private:
        Eng & e_;
        StageReader & r_;
        size_t limit_ = 0;
        size_t pos_ = 0;
        size_t ring_idx_ = 0;
    };

    const Toks loaded_toks(toks.begin(), toks.end());
    e.budget[seq] = h.reserved > 0
                        ? (int) h.reserved
                        : std::max(kMinBudgetTokens, align_cells_up((int) loaded_toks.size()));
    clear_seq(e, seq);

    const double t0 = now_s();
    GkvStreamReadIo io(e, r, (size_t) chunk_len);
    uint32_t magic = 0;
    int32_t stored_seq = 0;
    io.read(&magic, sizeof magic);
    io.read(&stored_seq, sizeof stored_seq);
    (void) stored_seq;
    if (magic != 0xaf143cd8u) return false;
    e.mem->state_read(io, seq, 0);
    if (e.dma_stream) ggml_backend_synchronize(e.dma_stream);
    if (ms_out) *ms_out = (now_s() - t0) * 1000.0;
    e.host[seq] = loaded_toks;
    e.logits.erase(seq);
    e.logits_ok[seq] = false;
    if (bytes_out) {
        std::error_code sz_ec;
        auto fsz = std::filesystem::file_size(path, sz_ec);
        *bytes_out = sz_ec ? (long long) chunk_len : (long long) fsz;
    }
    return true;
}

static json op_save_global_kv(Eng & e, const json & c) {
    const int seq = c.value("seq_id", c.value("seq", 0));
    const std::string path = c.value("path", std::string{});
    if (path.empty()) throw std::runtime_error("save_global_kv: path is required");
    auto it = e.host.find(seq);
    if (it == e.host.end()) throw std::runtime_error("save_global_kv: unknown seq " + std::to_string(seq));
    const int strip = std::max(0, c.value("bos_strip_tokens", 8));
    if (strip > 0 && (int) it->second.size() >= strip) {
        if (!llama_memory_seq_rm(e.mem, seq, 0, strip)) {
            throw std::runtime_error("save_global_kv: BOS seq_rm failed");
        }
        llama_memory_seq_add(e.mem, seq, strip, -1, -strip);
        it->second.erase(it->second.begin(), it->second.begin() + strip);
    }
    const bool to_ram = path.rfind("ram://", 0) == 0 ||
                        c.value("tier", std::string{}) == "ram";
    long long saved_bytes = 0;
    double elapsed_ms = 0.0;
    std::string tier_str = to_ram ? "dram" : "nvme";
    if (to_ram) {
        json save{{"op", "swap_save"}, {"seq", seq}, {"path", path}};
        json stored = op_swap_save(e, save);
        saved_bytes = stored.value("bytes", 0LL);
        elapsed_ms = stored.value("swap_save_ms", 0.0);
        tier_str = stored.value("tier", std::string("ram"));
    } else {
        saved_bytes = nvme_stream_save_path(e, path, seq, it->second, Logits{}, false,
                                            seq_budget(e, seq), &elapsed_ms);
    }
    return json{{"op", "save_global_kv"}, {"path", path},
                {"bytes", saved_bytes}, {"n_cells", base_cell_count(e, seq)},
                {"elapsed_ms", elapsed_ms}, {"bos_strip_tokens", strip},
                {"tier", tier_str},
                {"format", "GKV1"}, {"global_nope_only", true}};
}

static json op_inject_global_kv(Eng & e, const json & c) {
    const int dst = c.value("dst_seq", 0);
    const int scratch = c.value("scratch_seq", e.scratch);
    const std::string path = c.value("path", std::string{});
    const int keep_tail = std::max(0, c.value("keep_tail", kSwaWindow));
    if (path.empty()) throw std::runtime_error("inject_global_kv: path is required");
    if (scratch == dst) throw std::runtime_error("inject_global_kv: scratch_seq must differ from dst_seq");
    auto live = e.host.find(dst);
    if (live == e.host.end()) throw std::runtime_error("inject_global_kv: unknown dst_seq " + std::to_string(dst));
    const int n_live = (int) live->second.size();
    const int split = infill_split_position(n_live, keep_tail);
    const double t0 = now_s();
    clear_seq(e, scratch);

    double dma_ms = 0.0;
    long long cart_bytes = 0;
    std::string norm_tier = "nvme";
    const bool from_ram = path.rfind("ram://", 0) == 0 || e.ram.find(path) != e.ram.end();
    if (from_ram) {
        json load{{"op", "swap_load"}, {"seq", scratch}, {"path", path}};
        json loaded = op_swap_load(e, load);
        dma_ms = loaded.value("swap_load_ms", 0.0);
        std::string raw_tier = loaded.value("tier", std::string("ram"));
        norm_tier = (raw_tier == "ram" || raw_tier == "dram") ? "dram" : "nvme";
        auto ram_it = e.ram.find(path);
        if (ram_it != e.ram.end()) cart_bytes = (long long) ram_it->second.size;
    } else {
        if (!nvme_stream_load_path(e, path, scratch, &dma_ms, &cart_bytes)) {
            json load{{"op", "swap_load"}, {"seq", scratch}, {"path", path}};
            json loaded = op_swap_load(e, load);
            dma_ms = loaded.value("swap_load_ms", 0.0);
            std::error_code ec;
            auto sz = std::filesystem::file_size(path, ec);
            if (!ec) cart_bytes = (long long) sz;
        }
        norm_tier = "nvme";
    }

    const Toks document = e.host[scratch];
    const int n_doc = (int) document.size();
    llama_memory_seq_add(e.mem, dst, split, -1, n_doc);

    // Save dst's live W=1024 SWA + shortconv tail via our pinned DMA ring (avoids unpinned cudaHostRegister).
    const size_t partial_cap = llama_state_seq_get_size_ext(e.ctx, dst, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    size_t partial_written = 0;
    if (partial_cap > 0) {
        if (e.partial_scratch.size() < partial_cap + 64) {
            e.partial_scratch.resize(partial_cap + 64);
        }
        PipelinedStateWriteIo wio(e, e.partial_scratch);
        e.mem->state_write(wio, dst, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        partial_written = wio.n_bytes();
    }

    llama_memory_seq_add(e.mem, scratch, 0, n_doc, split);
    llama_memory_seq_cp(e.mem, scratch, dst, split, split + n_doc);
    clear_seq(e, scratch);

    if (partial_written > 0) {
        const bool streaming = e.dma_pinned && e.dma_stream && partial_written <= e.dma_bytes &&
            e.start_stream_copy(e.dma_ptr, e.partial_scratch.data(), partial_written);
        PipelinedStateReadIo rio(e, e.partial_scratch, streaming);
        try {
            e.mem->state_read(rio, dst, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            if (streaming) e.finish_stream_copy();
            rio.flush();
        } catch (...) {
            if (streaming) e.finish_stream_copy();
            rio.discard();
            throw;
        }
    }

    Toks joined = live->second;
    joined.insert(joined.begin() + split, document.begin(), document.end());
    e.host[dst] = std::move(joined);
    e.host.erase(scratch);
    e.logits_ok[dst] = false;
    assign_budget(e, dst, std::max(seq_budget(e, dst), n_live + n_doc));
    const double total_ms = (now_s() - t0) * 1000.0;
    const BaseKvProbe bp = probe_base_kv(e, dst);
    return json{{"op", "inject_global_kv"}, {"dst_seq", dst}, {"n_live_before", n_live},
                {"n_doc", n_doc}, {"n_live_after", n_live + n_doc}, {"split_pos", split},
                {"dma_ms", dma_ms}, {"total_ms", total_ms},
                {"tier", norm_tier}, {"bytes", cart_bytes},
                {"pos_min", bp.pos_min}, {"pos_max", bp.pos_max}, {"base_cells", bp.cell_count},
                {"zero_document_prefill", true}};
}

static json op_ram_stats(Eng & e) {
    return json{{"op", "ram_stats"},
                {"used_bytes", (long long) e.ram_used},
                {"cap_bytes", (long long) ram_cap_bytes(e)},
                {"entries", (int) e.ram.size()},
                {"hits", (long long) e.ram_hits},
                {"misses", (long long) e.ram_misses},
                {"evictions", (long long) e.ram_evictions},
                {"pinned_supported", e.dma_pinned},
                {"pageable_entries", true},
                {"dma_staging_bytes", (long long) e.dma_bytes},
                {"dma_staging_pinned", e.dma_pinned},
                {"nvme_cache_dir", e.nvme_cache_dir},
                {"nvme_spills", (long long) e.nvme_spills},
                {"nvme_hits", (long long) e.nvme_hits},
                {"nvme_misses", (long long) e.nvme_misses}};
}

// Zero-GPU-transfer probe of kv_base cell metadata via virtual state_write().
// On hybrid iSWA models, llama_memory_seq_pos_min() returns max(mem_attn, mem_recr)
// which collapses to the last recurrent token position (N-1); reading kv_base metadata
// directly yields the authentic global KV [pos_min, pos_max] and physical cell count.
static BaseKvProbe probe_base_kv(const Eng & e, int seq) {
    struct Done {};
    class ProbeIo : public llama_io_write_i {
    public:
        BaseKvProbe out;
        void write(const void * src, size_t size) override {
            const uint8_t * p = static_cast<const uint8_t *>(src);
            buf_.insert(buf_.end(), p, p + size);
            bytes_ += size;
            parse();
        }
        void write_tensor(ggml_tensor *, size_t, size_t) override {
            throw Done{};
        }
        size_t n_bytes() override { return bytes_; }
    private:
        bool pull_u32(uint32_t & v) {
            if (cur_ + 4 > buf_.size()) return false;
            std::memcpy(&v, buf_.data() + cur_, 4);
            cur_ += 4;
            return true;
        }
        bool pull_i32(int32_t & v) {
            if (cur_ + 4 > buf_.size()) return false;
            std::memcpy(&v, buf_.data() + cur_, 4);
            cur_ += 4;
            return true;
        }
        void parse() {
            while (true) {
                if (state_ == 0) {
                    if (!pull_u32(n_stream_)) return;
                    state_ = 1;
                } else if (state_ == 1) {
                    if (stream_idx_ >= n_stream_) throw Done{};
                    if (!pull_u32(cell_count_)) return;
                    out.cell_count += (int) cell_count_;
                    cells_left_ = cell_count_;
                    state_ = (cells_left_ == 0) ? 4 : 2;
                } else if (state_ == 2) {
                    if (cells_left_ == 0) {
                        throw Done{};
                    }
                    if (cur_ + 8 > buf_.size()) return;
                    int32_t pos = 0;
                    uint32_t n_seq = 0;
                    pull_i32(pos);
                    pull_u32(n_seq);
                    if (out.pos_min < 0 || pos < out.pos_min) out.pos_min = pos;
                    if (pos > out.pos_max) out.pos_max = pos;
                    seq_ids_left_ = n_seq;
                    state_ = 3;
                } else if (state_ == 3) {
                    if (cur_ + (size_t) seq_ids_left_ * 4 > buf_.size()) return;
                    cur_ += (size_t) seq_ids_left_ * 4;
                    --cells_left_;
                    state_ = 2;
                    if (cells_left_ == 0) throw Done{};
                } else {
                    ++stream_idx_;
                    state_ = 1;
                }
            }
        }
        std::vector<uint8_t> buf_;
        size_t cur_ = 0;
        size_t bytes_ = 0;
        int state_ = 0;
        uint32_t n_stream_ = 0;
        uint32_t stream_idx_ = 0;
        uint32_t cell_count_ = 0;
        uint32_t cells_left_ = 0;
        uint32_t seq_ids_left_ = 0;
    };

    ProbeIo io;
    try {
        e.mem->state_write(io, seq, 0);
    } catch (const Done &) {
    }
    return io.out;
}

static int base_cell_count(const Eng & e, int seq) { return probe_base_kv(e, seq).cell_count; }
static int base_pos_min(const Eng & e, int seq) { return probe_base_kv(e, seq).pos_min; }
static int base_pos_max(const Eng & e, int seq) { return probe_base_kv(e, seq).pos_max; }

// M11 live counting-allocator stats: active sequences, per-seq tokens/positions/budget,
// physical cells used/free, iSWA slots and a leak estimate from kv_base cells/spans.
static json op_arena_stats(Eng & e) {
    json ids = json::array();
    json seqs = json::object();
    long long cells_used = 0;
    long long swa_slots = 0;
    long long leaked = 0;
    for (const auto & kv : e.host) {
        const int seq = kv.first;
        if (seq == e.scratch) continue;
        const int n    = (int) kv.second.size();
        const int b    = seq_budget(e, seq);
        const BaseKvProbe bp = probe_base_kv(e, seq);
        const int pmin = bp.cell_count > 0 ? bp.pos_min : (int) llama_memory_seq_pos_min(e.mem, seq);
        const int pmax = bp.cell_count > 0 ? bp.pos_max : (int) llama_memory_seq_pos_max(e.mem, seq);
        long long seq_leaked = 0;
        if (bp.cell_count > n) seq_leaked = std::max(seq_leaked, (long long) bp.cell_count - n);
        if (n > 0 && pmin >= 0) {
            const long long span = (long long) pmax - pmin + 1;
            if (span > n) seq_leaked = std::max(seq_leaked, span - n);
        }
        leaked += seq_leaked;
        cells_used += b;
        swa_slots  += std::min(kSwaWindow, n);
        ids.push_back(seq);
        seqs[std::to_string(seq)] = json{{"tokens", n},
                                        {"base_cells", bp.cell_count},
                                        {"pos_min", pmin},
                                        {"pos_max", pmax},
                                        {"budget_cells", b}};
    }
    const long long capacity = (long long) e.n_ctx;
    json ram = op_ram_stats(e);
    ram.erase("op");
    return json{{"op", "arena_stats"},
                {"active_seq_ids", ids},
                {"seqs", seqs},
                {"capacity_cells", capacity},
                {"cells_used", cells_used},
                {"cells_free", std::max(0LL, capacity - cells_used)},
                {"swa_slots_used", swa_slots},
                {"swa_window", kSwaWindow},
                {"ram_stats", ram},
                {"leaked_cells", leaked},
                {"scratch_seq", e.scratch}};
}

// M11 defragmentation: snapshot every active sequence to Tier-1 DRAM, clear the unified
// arena, then reload each sequence at its 32-cell-aligned boundary and compact the iSWA
// ring with PARTIAL_ONLY.  The cross-sequence restore is magic-only (0xaf143cd8u).
static json op_defrag(Eng & e, const json & c) {
    const int align = std::max(kCellAlign, c.value("align", kCellAlign));
    const double t0 = now_s();
    std::vector<int> order;
    for (const auto & kv : e.host) {
        if (kv.first != e.scratch) order.push_back(kv.first);
    }
    std::vector<std::string> keys;
    keys.reserve(order.size());
    for (int seq : order) {
        const std::string key = "ram://__defrag_" + std::to_string(seq);
        const bool has_l = e.logits_ok[seq] && !e.logits[seq].empty();
        const Logits saved = has_l ? e.logits[seq] : Logits{};
        double ms = 0.0;
        bool pinned = false;
        ram_save_seq(e, key, seq, e.host[seq], saved, has_l, seq_budget(e, seq),
                     &ms, &pinned);
        keys.push_back(key);
    }
    llama_memory_clear(e.mem, true);
    e.logits.clear();
    e.logits_ok.clear();
    json restored = json::array();
    json boundaries = json::array();
    for (size_t i = 0; i < order.size(); ++i) {
        const int seq = order[i];
        double ms = 0.0;
        bool logits_restored = false;
        const bool ok_load = ram_load_seq(e, keys[i], seq, &ms, &logits_restored) ||
                             nvme_load_seq(e, keys[i], seq, &ms, &logits_restored);
        if (!ok_load) {
            throw std::runtime_error("defrag: restore failed for seq " + std::to_string(seq));
        }
        compact_swa_ring(e, seq);
        const int n = (int) e.host[seq].size();
        const int boundary = n - (n % align);
        const BaseKvProbe bp = probe_base_kv(e, seq);
        boundaries.push_back(boundary);
        restored.push_back(json{{"seq", seq},
                                {"tokens", n},
                                {"pos_min", bp.cell_count > 0 ? bp.pos_min : (int) llama_memory_seq_pos_min(e.mem, seq)},
                                {"pos_max", bp.cell_count > 0 ? bp.pos_max : (int) llama_memory_seq_pos_max(e.mem, seq)},
                                {"aligned_boundary", boundary},
                                {"swap_load_ms", ms},
                                {"logits_restored", logits_restored}});
        ram_drop(e, keys[i]);
        if (!e.nvme_cache_dir.empty()) {
            std::error_code ec;
            std::filesystem::remove(nvme_path_for(e, keys[i]), ec);
        }
    }
    json arena = op_arena_stats(e);
    arena.erase("op");
    return json{{"op", "defrag"},
                {"align", align},
                {"seqs", order},
                {"snapshot_keys", keys},
                {"restored", restored},
                {"aligned_boundaries", boundaries},
                {"cleared", true},
                {"cells_used", arena["cells_used"]},
                {"cells_free", arena["cells_free"]},
                {"leaked_cells", arena["leaked_cells"]},
                {"defrag_ms", (now_s() - t0) * 1000.0},
                {"arena", arena}};
}

struct Gen {
    Toks        toks;
    std::string text;
};

// Greedy generate n tokens on a sequence.  When keep is true the chosen tokens are decoded
// into the sequence (so the live KV arena advances); when false this is a probe.
static Gen greedy(Eng & e, int seq, int pos0, Logits l, int n, bool stop_eog, bool keep,
                  bool * eog_seen) {
    Gen g;
    for (int i = 0; i < n; ++i) {
        const llama_token t = (llama_token) argmax(l);
        g.toks.push_back(t);
        g.text += piece(e.vocab, t);
        if (stop_eog && llama_vocab_is_eog(e.vocab, t)) {
            if (eog_seen) *eog_seen = true;
            break;
        }
        if (i + 1 < n || keep) {
            l = decode_tokens(e, seq, pos0 + i, Toks{t}, true);
        }
    }
    return g;
}

static json op_query(Eng & e, const json & c) {
    const int seq = c.value("seq", 0);
    if (seq == e.scratch) throw std::runtime_error("query: the scratch sequence cannot be a session");
    auto it = e.host.find(seq);
    if (it == e.host.end()) throw std::runtime_error("query: unknown seq " + std::to_string(seq));
    if (it->second.empty()) throw std::runtime_error("query: empty sequence");
    const int n = std::max(0, c.value("n", 1));
    const int np = (int) it->second.size();

    // Logits for the next token are the logits produced by the forward pass of the last
    // prompt token.  They are cached by every mutating op; only a state loaded in a fresh
    // process lacks them, and then a scratch clone re-decodes the last token (flagged).
    const double t0 = now_s();
    bool from_cache = e.logits_ok[seq] && !e.logits[seq].empty();
    Logits l;
    if (from_cache) {
        l = e.logits[seq];
    } else {
        clear_seq(e, e.scratch);
        llama_memory_seq_cp(e.mem, seq, e.scratch, 0, -1);
        l = decode_tokens(e, e.scratch, np - 1, Toks{it->second.back()}, true);
        clear_seq(e, e.scratch);
    }

    const Logits l0 = l;
    const int top1 = (int) argmax(l);   // top-1 token at the current state
    Toks gen;
    std::string text;
    bool eog = false;
    double ttft_ms = 0.0;
    for (int i = 0; i < n; ++i) {
        const llama_token t = (llama_token) argmax(l);
        gen.push_back(t);
        text += piece(e.vocab, t);
        if (i == 0) ttft_ms = (now_s() - t0) * 1000.0;
        if (llama_vocab_is_eog(e.vocab, t)) {
            e.logits_ok[seq] = false;
            eog = true;
            break;
        }
        Logits nx = decode_tokens(e, seq, np + i, Toks{t}, true);
        it->second.push_back(t);
        e.logits[seq] = std::move(nx);
        e.logits_ok[seq] = true;
        l = e.logits[seq];
    }
    const double latency_ms = (now_s() - t0) * 1000.0;
    const int first = gen.empty() ? -1 : (int) gen.front();

    json r{{"op", "query"},
           {"top1", top1},
           {"top1_text", top1 >= 0 ? piece(e.vocab, top1) : ""},
           {"first_token", first},
           {"first_text", first >= 0 ? piece(e.vocab, first) : ""},
           {"text", text},
           {"tokens", gen},
           {"n_requested", n},
           {"n_generated", (int) gen.size()},
           {"prompt_tokens", np},
           {"latency_ms", latency_ms},
           {"ttft_ms", ttft_ms},
           {"eog", eog},
           {"logits_cached", from_cache}};

    if (c.value("control", false)) {
        const Toks prompt = it->second;   // after generation; generation is appended
        // Control must use the prompt alone, not the generated suffix.
        Toks base(prompt.begin(), prompt.begin() + np);
        const bool align_zero = c.value("control_align_zero", false);
        const std::string tmp_key = "ram://__ctrl_align_" + std::to_string(seq);
        bool saved_tmp = false;
        if (align_zero && e.ram_cache_mib > 0) {
            const bool had_l = e.logits_ok[seq] && !e.logits[seq].empty();
            const Logits saved_l = had_l ? e.logits[seq] : Logits{};
            ram_save_seq(e, tmp_key, seq, it->second, saved_l, had_l, seq_budget(e, seq), nullptr, nullptr);
            saved_tmp = true;
            clear_seq(e, seq);
        }
        clear_seq(e, e.scratch);
        Logits cl = decode_tokens(e, e.scratch, 0, base, true);
        const int ctrl_top1 = (int) argmax(cl);
        const double c0 = now_s();
        bool ctrl_eog = false;
        Gen cg = greedy(e, e.scratch, np, cl, n, true, false, &ctrl_eog);
        const double ctrl_ms = (now_s() - c0) * 1000.0;
        clear_seq(e, e.scratch);
        if (saved_tmp) {
            ram_load_seq(e, tmp_key, seq, nullptr, nullptr);
            ram_drop(e, tmp_key);
        }
        const bool match_top1 = ctrl_top1 == top1;
        const bool match_tokens = cg.toks == gen;
        const bool match_text = cg.text == text;
        const double kl = logits_kl(cl, l0);
        r["control"] = {{"top1", ctrl_top1},
                        {"kl", kl},
                        {"top1_text", piece(e.vocab, ctrl_top1)},
                        {"text", cg.text},
                        {"tokens", cg.toks},
                        {"latency_ms", ctrl_ms},
                        {"eog", ctrl_eog},
                        {"match_top1", match_top1},
                        {"match_tokens", match_tokens},
                        {"match_text", match_text},
                        {"match", match_top1 && match_tokens && match_text}};
    }

    add_state(e, seq, r);
    return r;
}

// ---------------------------------------------------------------------------------------------
// dispatch
// ---------------------------------------------------------------------------------------------
static json op_drop(Eng & e, const json & c) {
    const int seq = c.value("seq", 0);
    if (seq == e.scratch) throw std::runtime_error("seq is the reserved scratch sequence");
    clear_seq(e, seq);
    // M11 recycle invariant: the recurrent (shortconv) tail must be reset too, so a
    // reused id can never inherit a stale conv state.  Copying [0, 0) from the empty
    // scratch sequence is a no-op on mem_attn and clears tail_dst in mem_recr.
    reset_recurrent(e, seq);
    e.host.erase(seq);
    release_budget(e, seq);
    if (llama_memory_seq_pos_min(e.mem, seq) != -1 || llama_memory_seq_pos_max(e.mem, seq) != -1) {
        throw std::runtime_error("drop: seq " + std::to_string(seq) + " left positions behind");
    }
    return json{{"op", "drop"}, {"seq", seq}, {"n_tokens", 0}, {"pos_min", -1}};
}

static json dispatch(Eng & e, const json & c) {
    const std::string op = c.value("op", std::string{});
    if (op == "drop")      return op_drop(e, c);
    if (op == "create")    return op_create(e, c);
    if (op == "append")    return op_append(e, c);
    if (op == "slice")     return op_slice(e, c);
    if (op == "splice")    return op_splice(e, c);
    if (op == "clone")     return op_clone(e, c);
    if (op == "resize")    return op_resize(e, c);
    if (op == "swap_save")        return op_swap_save(e, c);
    if (op == "swap_load")        return op_swap_load(e, c);
    if (op == "save_global_kv")   return op_save_global_kv(e, c);
    if (op == "inject_global_kv") return op_inject_global_kv(e, c);
    if (op == "ram_stats")        return op_ram_stats(e);
    if (op == "arena_stats")      return op_arena_stats(e);
    if (op == "defrag")           return op_defrag(e, c);
    if (op == "compile_cartridge") return op_compile_cartridge(e, c);
    if (op == "query")            return op_query(e, c);
    throw std::runtime_error("unknown op '" + op + "'");
}

static void print_usage() {
    std::fprintf(stderr,
        "kv_arena_cli --model M.gguf --in script.jsonl [--out results.jsonl]\n"
        "\n"
        "  --model PATH        GGUF model path (required)\n"
        "  --in PATH           JSONL script (required)\n"
        "  --out PATH          JSONL per-op results (default: embed in the stdout summary)\n"
        "  --n-ctx N           unified context size (default 524288)\n"
        "  --n-batch N         logical batch (default 128)\n"
        "  --n-ubatch N        physical batch (default 128)\n"
        "  --n-seq-max N       n_seq_max, last seq reserved as scratch (default 8)\n"
        "  --threads N         CPU threads (default 8)\n"
        "  --ctk T --ctv T     KV type: q4_0 | q8_0 | f16 (default q4_0)\n"
        "  --swa-full          full-size SWA cache (default: false = iSWA ring)\n"
        "  --no-flash-attn     disable flash attention\n"
        "  --cold-moe-layers N prelude+coda MoE layers on CPU (-1 => 10 at >=256k, 0 => VRAM)\n"
        "  --ram-cache-mib N   Tier-1 pageable-DRAM .ikv cache (default 6144, max 10240, 0 off)\n"
        "  --dma-staging-mib N one pinned DMA ring, split into two halves (default 512, max 512, 0 off)\n"
        "  --nvme-cache-dir P  Tier-2 directory for evicted ram:// .ikv blobs\n"
        "\n"
        "Ops include create/append/slice/resize/clone/drop plus arena_stats and defrag.\n"
        "A create/append may carry a 32-cell-aligned \"budget\" for the counting allocator.\n"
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
        if (arg == "--model")        a.model = nx();
        else if (arg == "--in")      a.in = nx();
        else if (arg == "--script")  a.in = nx();
        else if (arg == "--out")     a.out = nx();
        else if (arg == "--threads") a.threads = std::atoi(nx().c_str());
        else if (arg == "--n-batch") a.n_batch = std::atoi(nx().c_str());
        else if (arg == "--n-ubatch") a.n_ubatch = std::atoi(nx().c_str());
        else if (arg == "--n-ctx")   a.n_ctx = std::atoi(nx().c_str());
        else if (arg == "--n-seq-max" || arg == "--n-seq") a.n_seq_max = std::atoi(nx().c_str());
        else if (arg == "--ctk")     a.ctk = nx();
        else if (arg == "--ctv")     a.ctv = nx();
        else if (arg == "--cold-moe-layers") a.cold_moe_layers = std::atoi(nx().c_str());
        else if (arg == "--legacy-cold-moe") a.legacy_cold_moe = true;
        else if (arg == "--ram-cache-mib") {
            a.ram_cache_mib = std::atoi(nx().c_str());
            a.ram_cache_mib = std::max(0, std::min(a.ram_cache_mib, kMaxRamCacheMib));
        }
        else if (arg == "--dma-staging-mib") {
            a.dma_staging_mib = std::atoi(nx().c_str());
            a.dma_staging_mib = std::max(0, std::min(a.dma_staging_mib, kMaxDmaStagingMib));
        }
        else if (arg == "--nvme-cache-dir") a.nvme_cache_dir = nx();
        else if (arg == "--swa-full") a.swa_full = true;
        else if (arg == "--no-flash-attn") a.flash_attn = false;
        else if (arg == "--help" || arg == "-h") {
            print_usage();
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument " + arg);
        }
    }
    return a;
}

int run(const Args & a) {
    if (a.model.empty()) throw std::runtime_error("--model is required");
    if (a.in.empty())    throw std::runtime_error("--in is required");
    if (a.n_seq_max < 2) throw std::runtime_error("--n-seq-max must be at least 2 (one scratch)");
    parse_kv_type(a.ctk);
    parse_kv_type(a.ctv);

    llama_backend_init();
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers    = 999;                    // full offload
    mp.load_mode       = a.no_mmap ? LLAMA_LOAD_MODE_NONE : LLAMA_LOAD_MODE_AUTO;
    mp.use_extra_bufts = false;                 // no private weight repacking
    const int cold_moe = a.cold_moe_layers < 0
                             ? (a.n_ctx >= 262144 ? (a.n_seq_max <= 6 ? 11 : 12) : 0)
                             : std::max(0, a.cold_moe_layers);
    std::vector<int> cold_layers;
    if (a.legacy_cold_moe) {
        for (int il = 0; il < cold_moe && il < 24; ++il) cold_layers.push_back(il);
    } else {
        cold_layers = select_cold_moe_layers(cold_moe);
    }
    std::vector<std::string> ov_patterns;
    std::vector<llama_model_tensor_buft_override> ov_list;
    if (a.n_ctx >= 262144 && !cold_layers.empty()) {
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

    Eng e;
    e.model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!e.model) {
        llama_backend_free();
        throw std::runtime_error("model load failed: " + a.model);
    }
    e.n_batch = a.n_batch;
    e.ram_cache_mib = std::max(0, std::min(a.ram_cache_mib, kMaxRamCacheMib));
    e.nvme_cache_dir = a.nvme_cache_dir;
    if (!e.nvme_cache_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(e.nvme_cache_dir, ec);
    }
    // AT MOST ONE reusable bounded pinned DMA staging buffer (pageable fallback).
    e.dma_staging_mib = std::max(0, std::min(a.dma_staging_mib, kMaxDmaStagingMib));
    if (e.dma_staging_mib > 0) {
        const size_t want = (size_t) e.dma_staging_mib * 1048576ULL;
        ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (gpu_dev) e.ram_buft = ggml_backend_dev_host_buffer_type(gpu_dev);
        if (e.ram_buft) {
            e.dma_buf = ggml_backend_buft_alloc_buffer(e.ram_buft, want);
            if (e.dma_buf) {
                e.dma_ptr = (uint8_t *) ggml_backend_buffer_get_base(e.dma_buf);
                if (e.dma_ptr) {
                    e.dma_bytes  = want;
                    e.dma_pinned = true;
                    e.dma_dev = gpu_dev;
                    e.dma_stream = ggml_backend_dev_init(gpu_dev, nullptr);
                    std::memset(e.dma_ptr, 0, e.dma_bytes);
                    if (e.dma_stream) {
                        for (auto & event : e.dma_events) event = ggml_backend_event_new(gpu_dev);
                        ggml_backend_event_record(e.dma_events[0], e.dma_stream);
                        ggml_backend_synchronize(e.dma_stream);
                        e.start_copy_pool();
                    }
                } else {
                    ggml_backend_buffer_free(e.dma_buf);
                    e.dma_buf = nullptr;
                }
            }
        }
        if (!e.dma_ptr) {
            try {
                e.dma_fallback.resize(want);
                e.dma_ptr    = e.dma_fallback.data();
                e.dma_bytes  = want;
                e.dma_pinned = false;
            } catch (const std::bad_alloc &) {
                e.dma_ptr   = nullptr;
                e.dma_bytes = 0;
            }
        }
        e.ram_pinned_supported = e.dma_pinned;
    }
    open_ctx(e, a);
    // Warm up the n_tokens=1 CUDA compute graph on scratch so swap TTFT measures steady-state decode.
    decode_tokens(e, e.scratch, 0, Toks{1}, true);
    clear_seq(e, e.scratch);

    std::ifstream in(a.in);
    if (!in) {
        llama_model_free(e.model);
        llama_backend_free();
        throw std::runtime_error("cannot open script " + a.in);
    }
    std::ofstream out;
    if (!a.out.empty()) {
        out.open(a.out, std::ios::binary | std::ios::trunc);
        if (!out) {
            llama_model_free(e.model);
            llama_backend_free();
            throw std::runtime_error("cannot write " + a.out);
        }
    }

    const double wall0 = now_s();
    int ops = 0, ok = 0, failed = 0;
    json embedded = json::array();
    json errors = json::array();
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        ++ops;
        json res;
        try {
            const json c = json::parse(line);
            res = dispatch(e, c);
            res["ok"] = true;
            ++ok;
        } catch (const std::exception & ex) {
            res = json{{"op", "error"}, {"ok", false}, {"error", ex.what()}};
            ++failed;
            if (errors.size() < 32) errors.push_back(ex.what());
        }
        if (out) {
            out << res.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
            out.flush();
        } else {
            embedded.push_back(res);
        }
    }

    json summary{{"schema", "m2_kv_arena/v1"},
                 {"ops", ops},
                 {"ok", ok},
                 {"failed", failed},
                 {"model", std::filesystem::path(a.model).filename().string()},
                 {"n_ctx", a.n_ctx},
                 {"n_ctx_opened", (int) llama_n_ctx(e.ctx)},
                 {"n_ctx_seq", (int) llama_n_ctx_seq(e.ctx)},
                 {"n_seq_max", (int) llama_n_seq_max(e.ctx)},
                 {"scratch_seq", e.scratch},
                 {"n_rs_seq", (int) llama_n_rs_seq(e.ctx)},
                 {"n_batch", a.n_batch},
                 {"n_ubatch", a.n_ubatch},
                 {"swa_full", a.swa_full},
                 {"cold_moe_layers", cold_moe},
                 {"cold_moe_layers_cpu", cold_layers},
                 {"ram_cache_mib", e.ram_cache_mib},
                 {"ram_pinned_supported", e.ram_pinned_supported},
                 {"pageable_entries", true},
                 {"dma_staging_mib", e.dma_staging_mib},
                 {"dma_staging_bytes", (long long) e.dma_bytes},
                 {"dma_staging_pinned", e.dma_pinned},
                 {"nvme_cache_dir", e.nvme_cache_dir},
                 {"kv_unified", true},
                 {"flash_attn", a.flash_attn ? "enabled" : "disabled"},
                 {"type_k", a.ctk},
                 {"type_v", a.ctv},
                 {"model_is_hybrid", llama_model_is_hybrid(e.model)},
                 {"n_swa", (int) llama_model_n_swa(e.model)},
                 {"use_mmap", !a.no_mmap},
                 {"errors", errors},
                 {"wall_s", now_s() - wall0}};
    if (!out) summary["results"] = std::move(embedded);

    const std::string text = summary.dump(2, ' ', false, json::error_handler_t::replace);
    std::cout << text << "\n";
    std::cout.flush();

    if (out) out.close();
    e.shutdown();
    llama_model_free(e.model);
    e.model = nullptr;
    llama_backend_free();
    return failed == 0 ? 0 : 1;
}

}  // namespace kv_arena

int main(int argc, char ** argv) {
    kv_arena::Args a;
    try {
        a = kv_arena::parse_args(argc, argv);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "kv_arena: %s\n", ex.what());
        kv_arena::print_usage();
        return 2;
    }
    try {
        return kv_arena::run(a);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "kv_arena: %s\n", ex.what());
        return 1;
    }
}
