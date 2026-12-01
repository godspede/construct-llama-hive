// SPDX-License-Identifier: Apache-2.0
//
// state_swap_cli: GPU <-> host-RAM session hot-swap latency for Inkling-2-Mini.
//
//   --mode raw   : raw PCIe copies, no model.  For each --bytes size, one device buffer (ggml CUDA buffer type)
//                  and one pinned host buffer (ggml CUDA host buffer type, i.e. cudaMallocHost) plus one pageable
//                  host buffer; times H2D (ggml_backend_tensor_set) and D2H (ggml_backend_tensor_get), each a
//                  cudaMemcpyAsync followed by a stream sync, so the host wall clock is the transfer time.
//   --mode state : loads the model all-GPU, fills one sequence of --seq-cells cells with --fill-tokens tokens,
//                  then times llama_state_seq_get_data (GPU -> RAM) and llama_state_seq_set_data (RAM -> GPU)
//                  into pinned and pageable host buffers, --iters times each, entirely in memory (no disk).
//                  A restored sequence must give the same next-token argmax as the original one.
//   --mode sysinfo : no model, no GPU work; writes llama_print_system_info() (the CPU backend's compiled ISA
//                  features as loaded from ggml-cpu.dll) to the JSON, since envelope_cli never prints it.
//
// Every figure in the JSON output is measured in this process.

#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

std::string num(double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%.6g", v);
    return b;
}

std::string arr(const std::vector<double> & v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + num(v[i]);
    return s + "]";
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Returns a JSON object holding the raw samples (samples_ms), their median and minimum in ms,
// and the median throughput gb_per_s_median: bytes over the median time, in units of 1e9 B/s.
std::string timing(const std::vector<double> & ms, size_t bytes) {
    const double med = median(ms);
    const double mn = *std::min_element(ms.begin(), ms.end());
    return "{\"samples_ms\": " + arr(ms) + ", \"median_ms\": " + num(med) + ", \"min_ms\": " + num(mn) +
           ", \"gb_per_s_median\": " + num(bytes / (med * 1e-3) / 1e9) +
           ", \"gib_per_s_median\": " + num(bytes / (med * 1e-3) / 1073741824.0) + "}";
}

struct Args {
    std::string mode, model, out, ctk = "q4_0", ctv = "q4_0";
    std::vector<size_t> bytes;
    long long seq_cells = 0, fill_tokens = 0;
    int iters = 5, threads = 8, n_batch = 512;
    bool mmap = true;
    double budget_s = 400;
};

ggml_type kv_type(const std::string & s) {
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "f16") return GGML_TYPE_F16;
    throw std::runtime_error("unknown kv type " + s);
}

// A pinned (cudaMallocHost) host allocation owned through a ggml buffer.
struct Pinned {
    ggml_backend_buffer_t buf = nullptr;
    uint8_t * p = nullptr;
    explicit Pinned(size_t n) {
        buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), n);
        if (!buf) throw std::runtime_error("pinned host alloc failed for " + std::to_string(n) + " B");
        p = (uint8_t *) ggml_backend_buffer_get_base(buf);
    }
    ~Pinned() { ggml_backend_buffer_free(buf); }
};

std::string run_raw(const Args & a) {
    std::string res = "[";
    for (size_t k = 0; k < a.bytes.size(); ++k) {
        const size_t n = a.bytes[k];
        ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) n);
        ggml_backend_buffer_t dev = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cuda_buffer_type(0));
        if (!dev) throw std::runtime_error("device alloc failed for " + std::to_string(n) + " B");
        Pinned pin(n);
        std::vector<uint8_t> page(n);
        for (size_t i = 0; i < n; i += 4096) {
            pin.p[i] = (uint8_t) (i * 2654435761u >> 24);
        }
        std::memcpy(page.data(), pin.p, n);  // also touches every pageable page once
        // warm-up both directions, then check one round trip byte for byte
        ggml_backend_tensor_set(t, pin.p, 0, n);
        ggml_backend_tensor_get(t, page.data(), 0, n);
        const bool ok = std::memcmp(pin.p, page.data(), n) == 0;
        std::vector<double> h2d_pin, d2h_pin, h2d_page, d2h_page;
        for (int it = 0; it < a.iters; ++it) {
            auto t0 = clk::now();
            ggml_backend_tensor_get(t, pin.p, 0, n);
            d2h_pin.push_back(ms_since(t0));
            t0 = clk::now();
            ggml_backend_tensor_set(t, pin.p, 0, n);
            h2d_pin.push_back(ms_since(t0));
            t0 = clk::now();
            ggml_backend_tensor_get(t, page.data(), 0, n);
            d2h_page.push_back(ms_since(t0));
            t0 = clk::now();
            ggml_backend_tensor_set(t, page.data(), 0, n);
            h2d_page.push_back(ms_since(t0));
        }
        res += std::string(k ? ", " : "") + "{\"bytes\": " + std::to_string(n) +
               ", \"roundtrip_bytes_equal\": " + (ok ? "true" : "false") +
               ", \"pinned_d2h\": " + timing(d2h_pin, n) + ", \"pinned_h2d\": " + timing(h2d_pin, n) +
               ", \"pageable_d2h\": " + timing(d2h_page, n) + ", \"pageable_h2d\": " + timing(h2d_page, n) + "}";
        std::fprintf(stderr, "raw %zu B: pinned d2h %.2f ms h2d %.2f ms\n", n, median(d2h_pin), median(h2d_pin));
        ggml_backend_buffer_free(dev);
        ggml_free(ctx);
    }
    return "\"raw\": " + res + "]";
}

std::vector<llama_token> make_tokens(const llama_vocab * v) {
    // Varied maintenance-log prose from a xorshift stream, so the token run is not periodic over short spans.
    static const char * site[] = {"pump house", "east span", "signal box", "cold store", "boiler room",
                                  "water tower", "rail yard", "sub-station"};
    static const char * act[] = {"flushed", "greased", "tested", "replaced", "tightened", "painted", "checked"};
    std::string text;
    uint32_t x = 88172645u;
    for (int i = 0; i < 6000; ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        text += "Ticket " + std::to_string(20000 + x % 70000) + " at the " + site[x % 8] + ": valve " +
                std::to_string((x >> 5) % 613) + " " + act[(x >> 9) % 7] + ", pressure " +
                std::to_string(40 + (x >> 13) % 160) + " kPa, next visit in " + std::to_string(1 + (x >> 3) % 29) +
                " days near the " + site[(x >> 17) % 8] + ". ";
    }
    std::vector<llama_token> t(text.size() + 16);
    const int n = llama_tokenize(v, text.c_str(), (int32_t) text.size(), t.data(), (int32_t) t.size(), false, false);
    if (n <= 0) throw std::runtime_error("tokenize failed");
    t.resize(n);
    return t;
}

llama_token argmax(const float * l, int n) {
    return (llama_token) (std::max_element(l, l + n) - l);
}

// Decode toks at positions [pos, pos + n) of seq 0; returns the argmax after the last one.
llama_token feed(llama_context * ctx, const llama_token * toks, int n, int pos, int n_vocab) {
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; ++i) {
        b.token[i] = toks[i];
        b.pos[i] = pos + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = i == n - 1;
    }
    b.n_tokens = n;
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    if (rc != 0) throw std::runtime_error("llama_decode rc=" + std::to_string(rc));
    return argmax(llama_get_logits_ith(ctx, n - 1), n_vocab);
}

std::string run_state(const Args & a) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.load_mode = a.mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    mp.use_extra_bufts = false;
    auto t0 = clk::now();
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) throw std::runtime_error("model load failed");
    const double load_ms = ms_since(t0);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) a.seq_cells;
    cp.n_batch = a.n_batch;
    cp.n_ubatch = a.n_batch;
    cp.n_seq_max = 1;
    cp.n_threads = a.threads;
    cp.n_threads_batch = a.threads;
    cp.swa_full = false;
    cp.kv_unified = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = kv_type(a.ctk);
    cp.type_v = kv_type(a.ctv);
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("context init failed");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const std::vector<llama_token> src = make_tokens(vocab);

    // ---- fill seq 0 -------------------------------------------------------------------------------------------
    const auto tf = clk::now();
    const long long target = std::min(a.fill_tokens, a.seq_cells - 8);
    long long pos = 0;
    llama_token next = 0;
    std::vector<llama_token> chunk(a.n_batch);
    bool budget_stop = false;
    while (pos < target) {
        const int m = (int) std::min<long long>(a.n_batch, target - pos);
        for (int i = 0; i < m; ++i) chunk[i] = src[(size_t) (pos + i) % src.size()];
        next = feed(ctx, chunk.data(), m, (int) pos, n_vocab);
        pos += m;
        if (ms_since(tf) > a.budget_s * 1e3) {
            budget_stop = true;
            break;
        }
    }
    const double fill_ms = ms_since(tf);
    std::fprintf(stderr, "filled %lld tokens in %.1f s\n", pos, fill_ms / 1e3);

    // ---- one in-memory swap with a correctness check -----------------------------------------------------------
    llama_memory_t mem = llama_get_memory(ctx);
    t0 = clk::now();
    const size_t sz = llama_state_seq_get_size(ctx, 0);
    const double size_ms = ms_since(t0);
    Pinned pin(sz);
    std::vector<uint8_t> page(sz);
    std::memset(page.data(), 0, sz);  // touch every pageable page before timing
    t0 = clk::now();
    const size_t got0 = llama_state_seq_get_data(ctx, pin.p, sz, 0);
    const double first_get_ms = ms_since(t0);
    const llama_token ref_next = feed(ctx, &next, 1, (int) pos, n_vocab);
    llama_memory_seq_rm(mem, 0, -1, -1);
    t0 = clk::now();
    const size_t set0 = llama_state_seq_set_data(ctx, pin.p, got0, 0);
    const double first_set_ms = ms_since(t0);
    const llama_token swap_next = feed(ctx, &next, 1, (int) pos, n_vocab);
    llama_memory_seq_rm(mem, 0, (llama_pos) pos, -1);

    // ---- timed swaps: pinned, then pageable ---------------------------------------------------------------------
    std::vector<double> get_pin, set_pin, get_page, set_page, rm_ms;
    size_t bad = 0;
    for (int it = 0; it < a.iters; ++it) {
        t0 = clk::now();
        bad += llama_state_seq_get_data(ctx, pin.p, sz, 0) != got0;
        get_pin.push_back(ms_since(t0));
        t0 = clk::now();
        llama_memory_seq_rm(mem, 0, -1, -1);
        rm_ms.push_back(ms_since(t0));
        t0 = clk::now();
        bad += llama_state_seq_set_data(ctx, pin.p, got0, 0) != set0;
        set_pin.push_back(ms_since(t0));
    }
    for (int it = 0; it < a.iters; ++it) {
        t0 = clk::now();
        bad += llama_state_seq_get_data(ctx, page.data(), sz, 0) != got0;
        get_page.push_back(ms_since(t0));
        llama_memory_seq_rm(mem, 0, -1, -1);
        t0 = clk::now();
        bad += llama_state_seq_set_data(ctx, page.data(), got0, 0) != set0;
        set_page.push_back(ms_since(t0));
    }
    const llama_token final_next = feed(ctx, &next, 1, (int) pos, n_vocab);
    const bool bytes_equal = std::memcmp(pin.p, page.data(), got0) == 0;

    std::string r = "\"model_load_ms\": " + num(load_ms) + ", \"seq_cells\": " + std::to_string(a.seq_cells) +
                    ", \"ctk\": \"" + a.ctk + "\", \"ctv\": \"" + a.ctv + "\"" +
                    ", \"fill_target_tokens\": " + std::to_string(target) + ", \"filled_tokens\": " +
                    std::to_string(pos) + ", \"fill_budget_stop\": " + (budget_stop ? "true" : "false") +
                    ", \"fill_wall_ms\": " + num(fill_ms) + ", \"fill_tok_per_s\": " + num(pos / (fill_ms / 1e3)) +
                    ", \"state_size_bytes\": " + std::to_string(sz) + ", \"state_bytes_per_token\": " +
                    num((double) sz / (double) pos) + ", \"get_size_ms\": " + num(size_ms) +
                    ", \"first_get_ms\": " + num(first_get_ms) + ", \"first_set_ms\": " + num(first_set_ms) +
                    ", \"get_bytes\": " + std::to_string(got0) + ", \"set_bytes\": " + std::to_string(set0) +
                    ", \"next_token_before_swap\": " + std::to_string(ref_next) +
                    ", \"next_token_after_swap\": " + std::to_string(swap_next) +
                    ", \"next_token_after_timed_swaps\": " + std::to_string(final_next) +
                    ", \"restore_matches\": " + (ref_next == swap_next && swap_next == final_next ? "true" : "false") +
                    ", \"size_mismatches\": " + std::to_string(bad) +
                    ", \"pinned_pageable_states_equal\": " + (bytes_equal ? "true" : "false") +
                    ", \"seq_rm_ms\": " + arr(rm_ms) +
                    ", \"get_pinned\": " + timing(get_pin, got0) + ", \"set_pinned\": " + timing(set_pin, got0) +
                    ", \"get_pageable\": " + timing(get_page, got0) + ", \"set_pageable\": " + timing(set_page, got0);
    llama_free(ctx);
    llama_model_free(model);
    return r;
}

}  // namespace

int main(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
            return argv[++i];
        };
        try {
            if (k == "--mode") a.mode = nx();
            else if (k == "--model") a.model = nx();
            else if (k == "--out") a.out = nx();
            else if (k == "--bytes") {
                std::string s = nx();
                size_t p = 0;
                while (p < s.size()) {
                    size_t q = s.find(',', p);
                    if (q == std::string::npos) q = s.size();
                    a.bytes.push_back((size_t) std::strtoull(s.substr(p, q - p).c_str(), nullptr, 10));
                    p = q + 1;
                }
            }
            else if (k == "--seq-cells") a.seq_cells = std::atoll(nx().c_str());
            else if (k == "--fill-tokens") a.fill_tokens = std::atoll(nx().c_str());
            else if (k == "--iters") a.iters = std::atoi(nx().c_str());
            else if (k == "--threads") a.threads = std::atoi(nx().c_str());
            else if (k == "--ctk") a.ctk = nx();
            else if (k == "--ctv") a.ctv = nx();
            else if (k == "--budget-s") a.budget_s = std::atof(nx().c_str());
            else if (k == "--no-mmap") a.mmap = false;
            else {
                std::fprintf(stderr,
                             "usage: state_swap_cli --mode raw --bytes <n>[,<n>...] --out <json> [--iters 5]\n"
                             "       state_swap_cli --mode state --model <gguf> --seq-cells <n> --fill-tokens <n> "
                             "--out <json> [--ctk q4_0 --ctv q4_0 --iters 5 --threads 8 --budget-s 400 --no-mmap]\n");
                return 2;
            }
        } catch (const std::exception & ex) {
            std::fprintf(stderr, "%s\n", ex.what());
            return 2;
        }
    }
    if (a.out.empty() || (a.mode != "raw" && a.mode != "state" && a.mode != "sysinfo")) {
        std::fprintf(stderr, "need --mode raw|state|sysinfo and --out\n");
        return 2;
    }
    std::string body;
    int rc = 0;
    try {
        llama_backend_init();
        if (a.mode == "sysinfo") {
            std::string si = llama_print_system_info();
            std::fprintf(stderr, "system_info: %s\n", si.c_str());
            std::string esc;
            for (char c : si) {
                if (c == '\n') {
                    esc += "\\n";
                    continue;
                }
                if (c == '"' || c == '\\') esc += '\\';
                esc += c;
            }
            body = "\"system_info\": \"" + esc + "\"";
        } else {
            body = a.mode == "raw" ? run_raw(a) : run_state(a);
        }
        body = "{\"mode\": \"" + a.mode + "\", \"iters\": " + std::to_string(a.iters) + ", " + body +
               ", \"status\": \"ok\"}";
    } catch (const std::exception & ex) {
        body = "{\"mode\": \"" + a.mode + "\", \"status\": \"error\", \"error\": \"" + ex.what() + "\"}";
        rc = 1;
    }
    FILE * f = std::fopen(a.out.c_str(), "wb");
    if (!f) return 1;
    std::fputs(body.c_str(), f);
    std::fputs("\n", f);
    std::fclose(f);
    std::printf("%s\n", body.c_str());
    llama_backend_free();
    return rc;
}
