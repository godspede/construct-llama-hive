# Inkling-2 llama.cpp patch set

SPDX-License-Identifier: Apache-2.0

These patches are released under the Apache License 2.0, the same as the rest of this repository.

## Base and apply order

- Base: llama.cpp commit `e4f5168`.
- Apply the patches in this order. Each one assumes the ones before it.

| # | File | Scope |
|---|------|-------|
| 1 | `0001-cuda-graph-multi-shape-key.patch` | `ggml-cuda.cu`: a CUDA graph cache key per batch shape, plus exported graph counters |
| 2 | `0002-batch-kernel-parity-optin.patch` | `mmq-few.cu`, `mmvf.cu`, `mmvq.cu`: three batch-kernel opt-in switches, all off by default |
| 3 | `0003-inkling2-cuda-fusions-and-graph-opt.patch` | New files `inkling-fuse.cuh` and `inkling-wht.cuh`. Changes to `ggml-cuda.cu`, `inkling2.cpp`, `models.h`, `llama-graph.{h,cpp}` and `llama-kv-cache-iswa.cpp` |
| 4 | `0004-rademacher-live-wht128.patch` | `inkling-wht.cuh`: opt-in compile-time SplitMix64 Rademacher signing (`T(x) = D H D x`) for the live 128-point warp WHT |
| 5 | `0005-fattn-vec-gqa3-and-warp-skip.patch` | `fattn-vec.cuh`, `fattn.cu`: 32x mask/rel-pos load hoist, warp `-inf` tile skip, and `GQA_MODE` (`ncols2=3`) for `D=128`, `gqa_ratio % 3 == 0` |

```sh
git checkout e4f5168
git apply --check patches/0001-cuda-graph-multi-shape-key.patch && git apply patches/0001-cuda-graph-multi-shape-key.patch
git apply --check patches/0002-batch-kernel-parity-optin.patch && git apply patches/0002-batch-kernel-parity-optin.patch
git apply --check patches/0003-inkling2-cuda-fusions-and-graph-opt.patch && git apply patches/0003-inkling2-cuda-fusions-and-graph-opt.patch
git apply --check patches/0004-rademacher-live-wht128.patch && git apply patches/0004-rademacher-live-wht128.patch
git apply --check patches/0005-fattn-vec-gqa3-and-warp-skip.patch && git apply patches/0005-fattn-vec-gqa3-and-warp-skip.patch
```

- The patch files use LF line endings. On Windows, check out and apply them with `core.autocrlf=false`.
- No patch touches `src/models/inkling2-loop.cpp`.
- The text before the first `diff --git` line in each file is a description, and `git apply` ignores it.

## Environment variables

All of these are read once, at first use.

### 0001: CUDA graphs

| Variable | Default | Effect |
|----------|---------|--------|
| `GGML_CUDA_NO_SHAPE_KEY` | unset | Set to `1` to restore the stock graph key, which ignores token count and node count. |
| `GGML_CUDA_GRAPH_COUNT` | unset | Set to `1` to log each graph capture, warm-up reset and exec-update failure. |

- The counters are always collected, and you can read them through `extern "C" void ggml_backend_cuda_graph_counters(uint64_t * out, int n)`.
- The counter order is: calls, eager, capture, replay, reset, update-fail.

### 0002: batch-kernel opt-ins (all off by default)

| Variable | Effect |
|----------|--------|
| `GGML_CUDA_DISABLE_MMQ_FEW=1` | Never select the few-column MMQ kernel. |
| `GGML_CUDA_MMVF_UP_TO_8=1` | Use F32 `mmvf` for every batch width up to `MMVF_MAX_BATCH_SIZE`. |
| `GGML_CUDA_FORCE_MMVQ_MOE=1` | Use the dedicated MoE `mmvq` kernel even for one column. |

### 0003: Inkling-2 fusions (ggml-cuda)

| Variable | Default | Effect |
|----------|---------|--------|
| `GGML_CUDA_NO_INKLING_FUSE` | unset | Set to `1` to turn off every Inkling-2 fusion. |
| `GGML_CUDA_INKLING_FUSE_MASK` | `0x3FF` | Bitmask that selects individual fusions. See the next table. |
| `GGML_CUDA_INKLING_EXACT_ATTNRES` | unset | Set to `1` to make the AttnRes mix fusion (`0x40`) bit-exact with stock `mmvf`. By default it uses the faster IEEE path. |
| `GGML_CUDA_INKLING_ATTNRES_NO_SPEC` | unset | Set to `1` to keep the generic AttnRes kernel instead of the spill-free `S <= 10` specialisation. |
| `GGML_CUDA_INKLING_DEBUG` | unset | Set to `1` to log fusion matches and rejections. |
| `GGML_CUDA_PROFILE_OPS` | unset | Set to `1` to turn on the per-op launch and timing profiler. It writes its summary to stderr. |
| `GGML_CUDA_PROFILE_MIN_NODES` | `5000` | The profiler only samples graphs with at least this many nodes. |
| `GGML_CUDA_PROFILE_TARGET_CALL` | `5` | The index of the graph call to profile. |
| `GGML_CUDA_PROFILE_NTOK` | `1` | The token count of the graph to profile, read from `result_norm`. |
| `GGML_CUDA_PROFILE_OUT` | unset | Path of a file that also receives the summary. |
| `GGML_CUDA_PROFILE_NODES_OUT` | unset | Path of a file that receives the profiled graph's node list. |

`GGML_CUDA_INKLING_FUSE_MASK` bits:

| Bit | Fusion |
|-----|--------|
| `0x001` | L2 norm and clip |
| `0x002` | SiTU GLU |
| `0x004` | Loop-control blend |
| `0x008` | Add and scale |
| `0x010` | Arange, scale and i32 copy |
| `0x020` | Dual RMS norm and concat |
| `0x040` | AttnRes mix |
| `0x080` | MoE weight normalise and scale |
| `0x100` | Static 4-tap convolve |
| `0x200` | Dynamic 4-tap convolve |

The convolve fusions are bit-exact.

### 0003: Inkling-2 graph (llama)

| Variable | Default | Effect |
|----------|---------|--------|
| `INKLING_NO_PHASE2` | unset | Set to `1` to turn off the Phase 2 graph optimisations: the cached block concat, views instead of copies, the conv-state store order and the shared slot-order tensor. |
| `INKLING_NO_PHASE3` | unset | Set to `1` to turn off Phase 3 zero-VRAM weight coalescing. |
| `INKLING_KV_TYPE_BASE` | context `type_k`/`type_v` | KV cache type for the global-attention cache. Takes `f16`, `q8_0` or `q4_0`. |
| `INKLING_KV_TYPE_SWA` | context `type_k`/`type_v` | KV cache type for the sliding-window cache. Takes `f16`, `q8_0` or `q4_0`. |
| `INKLING_LIVE_WHT_KV` | `off` | `global` or `all`: apply a live 128-point Walsh-Hadamard transform before the KV store, on global-attention layers or on every layer. This replaces the generic `attn_rot` Hadamard on those layers. |
| `INKLING_LIVE_WHT_PARTS` | `qkv` | Diagnostic. Which rotations to place. Takes `qkv`, `qk` or `v`. |
| `INKLING_LIVE_WHT_STACK` | unset | Control. Set to `1` to keep the generic `attn_rot` Hadamard as well as the live WHT. |

The live WHT node is an identity `SCALE` op named `__inkling_wht128__`. The CUDA backend sends it to the warp WHT kernel from 0003.

### 0004: Rademacher-signed live WHT-128 (ggml-cuda)

| Variable | Default | Effect |
|----------|---------|--------|
| `INKLING_LIVE_WHT_RADEMACHER` | `0` | Set to `1` to apply self-inverse SplitMix64 Rademacher signing (`T(x) = D H D x`) inside `__inkling_wht128__`, eliminating the unsigned Sylvester row-0 DC spike. |

### 0005: `fattn-vec` GQA-3 and warp `-inf` skip (ggml-cuda)

| Variable | Default | Effect |
|----------|---------|--------|
| `INKLING_FATTN_VEC_GQA3` | `1` | Enables `GQA_MODE` (`ncols1=1, ncols2=3`) in `flash_attn_ext_vec` for `D=128`, `gqa_ratio % 3 == 0`. Set to `0` to fall back to `ncols2=1` (keeping the mask hoist and warp `-inf` skip). |
| `INKLING_FATTN_VEC_GQA3_MAX_B` | `1` | Maximum token batch width routed to `fattn-vec` GQA-3. Defaults to `1` (`B=1` is the only width parity-checked: bit-exact at short context, small KL drift at depth with greedy tokens identical). |

## Build

These are the exact flags used for the measured builds: CUDA 13.x, MSVC or GCC, Ninja, and an sm_86 GPU. The CUDA backend and the llama library are configured separately.

`ggml` at `e4f5168` has no `ggml.pc.in`. Before you configure `ggml` on its own, create `ggml/ggml.pc.in` with these three lines:

```
Name: ggml
Description: stub
Version: @GGML_VERSION@
```

CUDA backend:

```sh
cmake -S <llama.cpp>/ggml -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=OFF -DGGML_CPU=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" -DGGML_CUDA_GRAPHS=ON -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_NATIVE=ON
cmake --build build-cuda --target ggml-cuda
```

llama library:

```sh
cmake -S <llama.cpp> -B build-llama -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=OFF -DGGML_CPU=ON -DGGML_CUDA=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_NATIVE=ON
cmake --build build-llama --target llama
```

- Put `ggml-cuda` from `build-cuda` next to the `llama`, `ggml`, `ggml-base` and `ggml-cpu` libraries from `build-llama`.
- At start-up, check that the CUDA backend registers. If it does not, use `ggml`, `ggml-base` and `ggml-cpu` libraries from a normal `-DGGML_CUDA=ON` build of the same commit.
