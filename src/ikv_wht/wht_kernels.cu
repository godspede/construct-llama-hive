// SPDX-License-Identifier: Apache-2.0
// WHT-2bit Quest-style page scanner.
//
// A page holds ``page_tokens`` keys per KV head, each packed as a 34-byte
// WHT-2bit sketch.  One CUDA block owns one page; the eight warps own the
// eight KV heads.  For each token the three query heads of the GQA group are
// summed, the maximum over tokens is kept, and the page score is the maximum
// over the eight KV heads.  That is the same reduction as page_scores_cpu().
#include "wht_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdint>
#include <limits>

namespace {

constexpr int kWarp = 32;
constexpr int kWarps = ikv_wht::H_KV;
constexpr int kBlock = kWarp * kWarps;
constexpr float kNegInf = -3.402823466e+38F;

__device__ __forceinline__ float dequant_crumb(const std::uint8_t * blob, int d) {
    const std::uint8_t code = (blob[2 + (d >> 2)] >> (2 * (d & 3))) & 0x3;
    const float level = code == 0 ? -1.5104f
                      : code == 1 ? -0.4528f
                      : code == 2 ?  0.4528f
                                  :  1.5104f;
    return level;
}

__global__ void scan_pages_kernel(const std::uint8_t * __restrict__ sketches,
                                  const float * __restrict__ q,
                                  float * __restrict__ scores,
                                  int page_tokens) {
    __shared__ float head_scores[kWarps];

    const int page = blockIdx.x;
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;

    const std::size_t page_stride = static_cast<std::size_t>(ikv_wht::H_KV) *
                                    page_tokens * ikv_wht::BYTES_WHT_K2V2;
    const std::size_t head_stride = static_cast<std::size_t>(page_tokens) *
                                    ikv_wht::BYTES_WHT_K2V2;
    const std::uint8_t * head_blob = sketches + page * page_stride + warp * head_stride;

    float best = kNegInf;
    for (int t = 0; t < page_tokens; ++t) {
        const std::uint8_t * blob = head_blob + static_cast<std::size_t>(t) *
                                                ikv_wht::BYTES_WHT_K2V2;
        const __half h = __ushort_as_half(static_cast<unsigned short>(
            static_cast<unsigned short>(blob[0]) |
            static_cast<unsigned short>(blob[1]) << 8));
        const float scale = __half2float(h);

        float acc = 0.0f;
        for (int d = lane; d < ikv_wht::D; d += kWarp) {
            const float k = dequant_crumb(blob, d) * scale;
            for (int j = 0; j < ikv_wht::GQA; ++j) {
                const int qh = warp * ikv_wht::GQA + j;
                acc += q[qh * ikv_wht::D + d] * k;
            }
        }
        for (int offset = kWarp / 2; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) {
            best = fmaxf(best, acc);
        }
    }

    if (lane == 0) {
        head_scores[warp] = best;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float page_score = kNegInf;
        for (int h = 0; h < kWarps; ++h) {
            page_score = fmaxf(page_score, head_scores[h]);
        }
        scores[page] = page_score;
    }
}

}  // namespace

// Runs the scanner and returns the best-of-iters milliseconds.  ``scores`` has
// n_pages entries on the host after the call.
int ikv_wht_scan_pages_cuda(const std::uint8_t * h_sketch,
                            const float * h_q,
                            int n_pages,
                            int page_tokens,
                            int iters,
                            float * h_scores,
                            double * out_ms) {
    if (out_ms != nullptr) {
        *out_ms = 0.0;
    }
    if (n_pages <= 0 || page_tokens <= 0) {
        return 1;
    }
    const std::size_t sketch_bytes = static_cast<std::size_t>(n_pages) *
                                     ikv_wht::H_KV * page_tokens *
                                     ikv_wht::BYTES_WHT_K2V2;
    std::uint8_t * d_sketch = nullptr;
    float * d_q = nullptr;
    float * d_scores = nullptr;
    cudaError_t err = cudaMalloc(&d_sketch, sketch_bytes);
    if (err == cudaSuccess) err = cudaMalloc(&d_q, ikv_wht::H_Q * ikv_wht::D * sizeof(float));
    if (err == cudaSuccess) err = cudaMalloc(&d_scores, static_cast<std::size_t>(n_pages) * sizeof(float));
    if (err == cudaSuccess) {
        err = cudaMemcpy(d_sketch, h_sketch, sketch_bytes, cudaMemcpyHostToDevice);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpy(d_q, h_q, ikv_wht::H_Q * ikv_wht::D * sizeof(float),
                         cudaMemcpyHostToDevice);
    }
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ikv_wht: cuda setup failed: %s\n", cudaGetErrorString(err));
        if (d_sketch) cudaFree(d_sketch);
        if (d_q) cudaFree(d_q);
        if (d_scores) cudaFree(d_scores);
        return 2;
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    const int reps = iters > 0 ? iters : 1;
    float best_ms = std::numeric_limits<float>::infinity();
    for (int i = 0; i < reps; ++i) {
        cudaEventRecord(start);
        scan_pages_kernel<<<n_pages, kBlock>>>(d_sketch, d_q, d_scores, page_tokens);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        best_ms = std::min(best_ms, ms);
    }
    err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = cudaMemcpy(h_scores, d_scores, static_cast<std::size_t>(n_pages) * sizeof(float),
                         cudaMemcpyDeviceToHost);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_sketch);
    cudaFree(d_q);
    cudaFree(d_scores);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ikv_wht: cuda scan failed: %s\n", cudaGetErrorString(err));
        return 3;
    }
    if (out_ms != nullptr) {
        *out_ms = static_cast<double>(best_ms);
    }
    return 0;
}

