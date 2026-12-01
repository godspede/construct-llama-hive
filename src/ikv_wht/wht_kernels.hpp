// SPDX-License-Identifier: Apache-2.0
// WHT-128 KV codecs, per-head DC mean / sink folding, tiered SWA accounting
// and the WHT-2bit page-sketch scanner shared by the CPU reference and CUDA.
//
// The numeric definitions here mirror hive/ikv_wht.py exactly: SplitMix64
// Rademacher signs, the normalised signed Walsh-Hadamard transform
//   T(x) = s * FWHT(s * x) / sqrt(128),   T(T(x)) = x,
// the unit-Gaussian Lloyd-Max codebooks, and the 66 / 34 / 72 byte payloads.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace ikv_wht {

constexpr int D = 128;
constexpr int LOG2_D = 7;
constexpr int H_KV = 8;
constexpr int H_Q = 24;
constexpr int GQA = H_Q / H_KV;

constexpr int BYTES_WHT_KV4 = 66;  // 2 B FP16 RMS scale + 64 B nibbles
constexpr int BYTES_WHT_K2V2 = 34; // 2 B FP16 RMS scale + 32 B crumbs
constexpr int BYTES_Q4_0 = 72;     // four block-32 uniform groups

constexpr int GLOBAL_PASSES = 8;
constexpr std::size_t GLOBAL_KV_BYTES = 8448; // 8.25 KiB/token

// Global-NoPE (full attention) layers of Inkling-2-Mini.  Every other layer is
// a local W = 1024 sliding-window layer.  WHT-KV4 / DC_mean belong only here.
inline constexpr int GLOBAL_LAYER_IDS[4] = {5, 11, 17, 23};
inline constexpr int GLOBAL_SLOT_IDS[8] = {5, 11, 17, 23, 29, 35, 41, 47};
inline bool is_global_layer(int il) {
    return il >= 0 && il < 48 && (il + 1) % 6 == 0;
}

// Initial sink tokens are kept as exact FP16 anchors because their key norm
// is roughly 20x the steady-state distribution; they are excluded from mu_h.
inline constexpr int ANCHOR_TOKENS = 4;

// One deduplicated warm-pool page: 64 tokens over 8 global passes, K and V,
// each vector a 66-byte WHT-KV4 payload (132 x 4 KiB).
inline constexpr int WHT_PAGE_TOKENS = 64;
inline constexpr std::size_t WHT_PAGE_BYTES = 540672;

constexpr int SWA_WINDOW = 1024;
constexpr int SWA_INNER = 256;
constexpr int SWA_OUTER = 768;
constexpr int SWA_PASSES = 40;
constexpr std::size_t SWA_PAYLOAD_BYTES = 27525120;      // 26.25 MiB
constexpr std::size_t SWA_FP16_BYTES = 167772160;        // 160 MiB
constexpr std::size_t SWA_Q4_0_PADDED_BYTES = 197132288; // 188 MiB reference
constexpr std::size_t MIB = 1024 * 1024;

inline constexpr float LLOYD_MAX_4BIT[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,  1.2562f,  1.6180f,  2.0690f,  2.7326f,
};

inline constexpr float LLOYD_MAX_2BIT[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};

// ---------------------------------------------------------------------------
// FP16 helpers (host side; the CUDA kernel uses __half)
// ---------------------------------------------------------------------------
inline std::uint16_t f32_to_f16(float f) {
    std::uint32_t bits;
    std::memcpy(&bits, &f, sizeof bits);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::int32_t exponent = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127;
    std::uint32_t mantissa = bits & 0x7FFFFFu;
    if (exponent == 128) {
        return static_cast<std::uint16_t>(sign | 0x7C00u | (mantissa ? 0x200u : 0u));
    }
    if (exponent > 15) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (exponent >= -14) {
        return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exponent + 15) << 10) |
                                          (mantissa >> 13));
    }
    if (exponent < -24) {
        return static_cast<std::uint16_t>(sign);
    }
    mantissa |= 0x800000u;
    const int shift = -exponent - 14;
    return static_cast<std::uint16_t>(sign | (mantissa >> (13 + shift)));
}

inline float f16_to_f32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exponent = (h >> 10) & 0x1Fu;
    std::uint32_t mantissa = h & 0x3FFu;
    std::uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 127 - 15 + 1;
            while ((mantissa & 0x400u) == 0) {
                mantissa <<= 1;
                --exponent;
            }
            mantissa &= 0x3FFu;
            bits = sign | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

inline void put_f16(std::uint8_t * out, float value) {
    const std::uint16_t h = f32_to_f16(value);
    out[0] = static_cast<std::uint8_t>(h & 0xFFu);
    out[1] = static_cast<std::uint8_t>((h >> 8) & 0xFFu);
}

inline float get_f16(const std::uint8_t * in) {
    const std::uint16_t h = static_cast<std::uint16_t>(in[0]) |
                            static_cast<std::uint16_t>(in[1] << 8);
    return f16_to_f32(h);
}

// ---------------------------------------------------------------------------
// deterministic per-head Rademacher signs
// ---------------------------------------------------------------------------
inline std::uint64_t splitmix64_step(std::uint64_t & state) {
    state += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return z;
}

inline void rademacher_signs(int head, float * signs) {
    std::uint64_t state = 0xE560000000000000ull + static_cast<std::uint64_t>(head) *
                                                      0x9E3779B97F4A7C15ull;
    for (int i = 0; i < D; ++i) {
        const std::uint64_t z = splitmix64_step(state);
        signs[i] = (z >> 63) ? 1.0f : -1.0f;
    }
}

// ---------------------------------------------------------------------------
// normalised signed WHT (exactly self-inverse)
// ---------------------------------------------------------------------------
inline void fwht128(float * a) {
    for (int h = 1; h < D; h <<= 1) {
        for (int i = 0; i < D; i += h << 1) {
            for (int j = i; j < i + h; ++j) {
                const float lo = a[j];
                const float hi = a[j + h];
                a[j] = lo + hi;
                a[j + h] = lo - hi;
            }
        }
    }
}

inline void wht128_into(const float * x, const float * signs, float * y) {
    for (int i = 0; i < D; ++i) {
        y[i] = x[i] * signs[i];
    }
    fwht128(y);
    const float inv = 1.0f / std::sqrt(static_cast<float>(D));
    for (int i = 0; i < D; ++i) {
        y[i] *= signs[i] * inv;
    }
}

inline void wht128(float * x, const float * signs) {
    float y[D];
    wht128_into(x, signs, y);
    std::memcpy(x, y, sizeof y);
}

// ---------------------------------------------------------------------------
// scalar codec helpers
// ---------------------------------------------------------------------------
inline std::uint8_t nearest_level(float value, const float * levels, int count) {
    std::uint8_t best = 0;
    float best_d = std::fabs(value - levels[0]);
    for (int i = 1; i < count; ++i) {
        const float d = std::fabs(value - levels[i]);
        if (d < best_d) {
            best_d = d;
            best = static_cast<std::uint8_t>(i);
        }
    }
    return best;
}

inline float rms128(const float * x) {
    double sum = 0.0;
    for (int i = 0; i < D; ++i) {
        sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const double r = std::sqrt(sum / static_cast<double>(D));
    return r > 1e-12 ? static_cast<float>(r) : 1.0f;
}

inline void encode4(const float * x, const float * signs, std::uint8_t * out66) {
    float y[D];
    wht128_into(x, signs, y);
    const float scale = rms128(y);
    put_f16(out66, scale);
    std::memset(out66 + 2, 0, 64);
    for (int i = 0; i < D; ++i) {
        const std::uint8_t code = nearest_level(y[i] / scale, LLOYD_MAX_4BIT, 16);
        out66[2 + i / 2] |= static_cast<std::uint8_t>((code & 0xF) << (4 * (i % 2)));
    }
}

inline void decode4(const std::uint8_t * in66, const float * signs, float * out) {
    const float scale = get_f16(in66);
    for (int i = 0; i < D; ++i) {
        const std::uint8_t code = (in66[2 + i / 2] >> (4 * (i % 2))) & 0xF;
        out[i] = LLOYD_MAX_4BIT[code] * scale;
    }
    wht128(out, signs);
}

inline void encode2(const float * x, const float * signs, std::uint8_t * out34) {
    float y[D];
    wht128_into(x, signs, y);
    const float scale = rms128(y);
    put_f16(out34, scale);
    std::memset(out34 + 2, 0, 32);
    for (int i = 0; i < D; ++i) {
        const std::uint8_t code = nearest_level(y[i] / scale, LLOYD_MAX_2BIT, 4);
        out34[2 + i / 4] |= static_cast<std::uint8_t>((code & 0x3) << (2 * (i % 4)));
    }
}

inline void decode2(const std::uint8_t * in34, const float * signs, float * out) {
    const float scale = get_f16(in34);
    for (int i = 0; i < D; ++i) {
        const std::uint8_t code = (in34[2 + i / 4] >> (2 * (i % 4))) & 0x3;
        out[i] = LLOYD_MAX_2BIT[code] * scale;
    }
    wht128(out, signs);
}

// block-32 signed uniform 4-bit reference, 72 B per 128-vector
inline void q4_0_encode(const float * x, std::uint8_t * out72) {
    std::size_t off = 0;
    for (int b = 0; b < D / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(x[b * 32 + i]));
        }
        const float scale = amax > 1e-12f ? amax / 7.0f : 1.0f;
        put_f16(out72 + off, scale);
        off += 2;
        for (int i = 0; i < 32; i += 2) {
            auto code = [&](int j) -> int {
                const int q = static_cast<int>(std::lround(x[b * 32 + j] / scale));
                return std::max(-8, std::min(7, q)) & 0xF;
            };
            out72[off++] = static_cast<std::uint8_t>(code(i) | (code(i + 1) << 4));
        }
    }
}

inline void q4_0_decode(const std::uint8_t * in72, float * out) {
    std::size_t off = 0;
    for (int b = 0; b < D / 32; ++b) {
        const float scale = get_f16(in72 + off);
        off += 2;
        for (int i = 0; i < 16; ++i) {
            const std::uint8_t byte = in72[off + i];
            for (int j = 0; j < 2; ++j) {
                int code = j == 0 ? (byte & 0xF) : ((byte >> 4) & 0xF);
                if (code >= 8) {
                    code -= 16;
                }
                out[b * 32 + 2 * i + j] = static_cast<float>(code) * scale;
            }
        }
        off += 16;
    }
}

// ---------------------------------------------------------------------------
// tiered SWA accounting
// ---------------------------------------------------------------------------
inline std::size_t global_pass_bytes(int n_passes = GLOBAL_PASSES,
                                     int n_kv = H_KV,
                                     bool include_v = true) {
    return static_cast<std::size_t>(BYTES_WHT_KV4) * static_cast<std::size_t>(n_kv) *
           static_cast<std::size_t>(n_passes) * (include_v ? 2u : 1u);
}

inline std::size_t tiered_swa_bytes(int inner_tokens = SWA_INNER,
                                    int outer_tokens = SWA_OUTER,
                                    int n_kv = H_KV,
                                    int passes = SWA_PASSES,
                                    bool include_v = true) {
    const std::size_t per_head = static_cast<std::size_t>(inner_tokens) * BYTES_WHT_KV4 +
                                 static_cast<std::size_t>(outer_tokens) * BYTES_WHT_K2V2;
    return per_head * static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(passes) *
           (include_v ? 2u : 1u);
}

// ---------------------------------------------------------------------------
// WHT-2bit page sketches and the Quest-style selection
// ---------------------------------------------------------------------------
// Layout: sketches[page][kv_head][token] = 34 bytes.
inline void pack_page_token(const float * vec, int head, std::uint8_t * out34) {
    float signs[D];
    rademacher_signs(head, signs);
    encode2(vec, signs, out34);
}

inline void unpack_page_token(const std::uint8_t * in34, int head, float * out) {
    float signs[D];
    rademacher_signs(head, signs);
    decode2(in34, signs, out);
}

inline void page_scores_cpu(const std::uint8_t * sketches,
                            const float * q,
                            int n_pages,
                            int page_tokens,
                            float * scores) {
    const std::size_t page_stride = static_cast<std::size_t>(H_KV) * page_tokens * BYTES_WHT_K2V2;
    const std::size_t head_stride = static_cast<std::size_t>(page_tokens) * BYTES_WHT_K2V2;
    for (int p = 0; p < n_pages; ++p) {
        float best_head = -std::numeric_limits<float>::infinity();
        for (int h = 0; h < H_KV; ++h) {
            float best_token = -std::numeric_limits<float>::infinity();
            for (int t = 0; t < page_tokens; ++t) {
                float k[D];
                const std::uint8_t * blob = sketches + p * page_stride + h * head_stride +
                                            static_cast<std::size_t>(t) * BYTES_WHT_K2V2;
                unpack_page_token(blob, h, k);
                float s = 0.0f;
                for (int j = 0; j < GQA; ++j) {
                    const float * qh = q + (h * GQA + j) * D;
                    for (int i = 0; i < D; ++i) {
                        s += qh[i] * k[i];
                    }
                }
                best_token = std::max(best_token, s);
            }
            best_head = std::max(best_head, best_token);
        }
        scores[p] = best_head;
    }
}

inline std::vector<int> select_pages(const float * scores,
                                     int n_pages,
                                     const std::vector<int> & pinned_anchors,
                                     int newest_pages,
                                     int top_k) {
    std::vector<int> chosen;
    std::vector<char> taken(static_cast<std::size_t>(n_pages), 0);
    auto add = [&](int p) {
        if (p >= 0 && p < n_pages && !taken[static_cast<std::size_t>(p)]) {
            taken[static_cast<std::size_t>(p)] = 1;
            chosen.push_back(p);
        }
    };
    for (int p : pinned_anchors) {
        add(p);
    }
    for (int p = std::max(0, n_pages - newest_pages); p < n_pages; ++p) {
        add(p);
    }
    std::vector<int> far;
    far.reserve(static_cast<std::size_t>(n_pages));
    for (int p = 0; p < n_pages; ++p) {
        if (!taken[static_cast<std::size_t>(p)]) {
            far.push_back(p);
        }
    }
    std::sort(far.begin(), far.end(), [&](int a, int b) {
        if (scores[a] != scores[b]) {
            return scores[a] > scores[b];
        }
        return a < b;
    });
    for (int i = 0; i < top_k && i < static_cast<int>(far.size()); ++i) {
        add(far[static_cast<std::size_t>(i)]);
    }
    return chosen;
}

inline int needle_rank(const float * scores, int n_pages, int needle_page) {
    int rank = 1;
    for (int p = 0; p < n_pages; ++p) {
        if (scores[p] > scores[needle_page] ||
            (scores[p] == scores[needle_page] && p < needle_page)) {
            ++rank;
        }
    }
    return rank;
}

}  // namespace ikv_wht

// Implemented in wht_kernels.cu.  Returns 0 on success.
int ikv_wht_scan_pages_cuda(const std::uint8_t * h_sketch,
                            const float * h_q,
                            int n_pages,
                            int page_tokens,
                            int iters,
                            float * h_scores,
                            double * out_ms);
