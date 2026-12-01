#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Controlled before/after reproduction benchmark for Part 2 (the systems paper: systems-engineering traps).

Produces results/traps_ab/summary.json with one structured record per trap carrying
`before`, `after`, `unit`, `conditions`, and `source` (either directly measured in
this run or cross-referenced from checked-in summary JSONs).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hive import gpu_lock, local_config  # noqa: E402

_SCRATCH = local_config.get_path(
    "scratch_root", "HIVE_SCRATCH_ROOT", REPO_ROOT / "build"
)
DEFAULT_CLI = local_config.get_path(
    "kv_arena_cli",
    "HIVE_KV_ARENA_CLI",
    _SCRATCH / "kv_arena" / "build-cuda" / "kv_arena_cli.exe",
)
DEFAULT_MODEL = local_config.get_path(
    "model_path", "HIVE_MODEL_PATH", REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf"
)
from hive.arena import KvArena  # noqa: E402
from hive.scheduler import WarmContextStore, _WarmRecord  # noqa: E402


_PROBE_ERRORS = (OSError, subprocess.SubprocessError, ValueError, IndexError)
_SETTLE_TOLERANCE_MIB = 64
N_CTX = 524288
_SETTLE_TIMEOUT_S = 20.0


def _vram_used_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=2.0,
    )
    return int(out.strip().splitlines()[0].strip())


def _wait_vram_settled() -> None:
    """Block until the previous run's VRAM is released (two reads within tolerance)."""
    deadline = time.monotonic() + _SETTLE_TIMEOUT_S
    last = _vram_used_mib()
    while time.monotonic() < deadline:
        time.sleep(0.25)
        now = _vram_used_mib()
        if abs(now - last) <= _SETTLE_TOLERANCE_MIB:
            return
        last = now
    raise RuntimeError(f"VRAM still moving after {_SETTLE_TIMEOUT_S:.0f}s")


class _VramPoller:
    def __init__(self) -> None:
        self.peak_mib: int | None = None
        self.failures = 0
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def start(self) -> None:
        self.peak_mib = None
        self.failures = 0
        self._stop.clear()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def stop(self) -> int:
        self._stop.set()
        if self._t is not None:
            self._t.join(timeout=2.0)
        if self.peak_mib is None:
            raise RuntimeError(
                f"nvidia-smi never sampled VRAM ({self.failures} failed polls)"
            )
        return self.peak_mib

    def _loop(self) -> None:
        while not self._stop.wait(0.15):
            try:
                val = _vram_used_mib()
            except _PROBE_ERRORS:
                self.failures += 1
                continue
            if self.peak_mib is None or val > self.peak_mib:
                self.peak_mib = val


def measure_batch_vram_trap(cli: Path, model: Path) -> dict[str, Any]:
    """Trap 1: n_batch=512 vs n_batch=128 at n_ctx=524,288 (kq_mask_fa_rel VRAM)."""
    peaks: dict[int, int] = {}
    for nb in (512, 128):
        poller = _VramPoller()
        poller.start()
        try:
            a = KvArena(
                str(model),
                str(cli),
                n_ctx=N_CTX,
                n_seq_max=5,
                n_batch=nb,
                n_ubatch=nb,
                cold_moe_layers=12,
                ram_cache_mib=64,
                dma_staging_mib=0,
            )
            a.create(
                0,
                [],
                text="Hello world. Calibration check for 524k context allocation.",
            )
            a.query(0, n=4)
            a.run()
        finally:
            peaks[nb] = poller.stop()
        _wait_vram_settled()
    return {
        "id": "trap_1_nbatch_kq_mask_vram",
        "title": "Compute-graph kq_mask VRAM scaling at n_ctx=524,288 (n_batch=512 vs 128)",
        "before": peaks[512],
        "after": peaks[128],
        "delta": peaks[512] - peaks[128],
        "unit": "MiB peak VRAM",
        "conditions": "Live RTX 3090 Ti running kv_arena_cli.exe --n-ctx 524288 --n-seq-max 5 --cold-moe-layers 12 --ctk q4_0 --ctv q4_0 with n_batch=n_ubatch=512 (before) vs 128 (after) on a short calibration prompt, measured via 150ms nvidia-smi polling.",
        "source": "live_gpu_measured",
    }


def measure_pinned_dma_ring_trap(cli: Path, model: Path) -> dict[str, Any]:
    """Trap 3: Unpinned pageable restore (--dma-staging-mib 0) vs 256 MiB 3-way pinned DMA ring at 32k."""
    doc = " ".join(
        f"Entry {i:05d}: Subsystem relay check {i % 97} reported nominal thermal margin on channel {(i * 7) % 31}."
        for i in range(1500)
    )
    results: dict[int, dict[str, float]] = {}
    for dma_mib in (0, 256):
        a = KvArena(
            str(model),
            str(cli),
            n_ctx=65536,
            n_seq_max=3,
            n_batch=128,
            n_ubatch=128,
            ram_cache_mib=1024,
            dma_staging_mib=dma_mib,
        )
        a.create(0, [], text=doc)
        a.swap_save(0, "ram://doc32k")
        a.drop(0)
        # Warm once + measure 3 loads to report stable mean
        a.swap_load(0, "ram://doc32k", expected_tokens=[])
        a.drop(0)
        a.swap_load(0, "ram://doc32k", expected_tokens=[])
        a.drop(0)
        a.swap_load(0, "ram://doc32k", expected_tokens=[])
        run = a.run()
        load_rows = [r for r in run.results if r.get("op") == "swap_load"]
        load_ms = [float(r["swap_load_ms"]) for r in load_rows]
        toks = int(load_rows[0]["tokens"])
        results[dma_mib] = {
            "tokens": toks,
            "first_ms": round(load_ms[0], 2),
            "mean_ms": round(sum(load_ms) / len(load_ms), 2),
            "min_ms": round(min(load_ms), 2),
        }
        _wait_vram_settled()
    return {
        "id": "trap_3_unpinned_vs_pinned_dma_ring",
        "title": "Unpinned pageable restore (cudaHostRegister stall) vs 256 MiB 3-way pinned DMA ring",
        "before": results[0]["mean_ms"],
        "after": results[256]["mean_ms"],
        "speedup": round(results[0]["mean_ms"] / max(results[256]["mean_ms"], 1e-6), 2),
        "unit": "ms (32k DRAM->VRAM swap_load mean of 3)",
        "tokens": results[256]["tokens"],
        "before_detail": results[0],
        "after_detail": results[256],
        "conditions": f"Live RTX 3090 Ti restoring {results[256]['tokens']}-token real prefilled Inkling-2-Mini KV state from pageable Tier-1 DRAM with --dma-staging-mib 0 (unpinned) vs --dma-staging-mib 256 (3-way overlapped SSE2 stream_memcpy + ggml_backend_tensor_set_async).",
        "source": "live_gpu_measured",
    }


def measure_prelude_coda_matched_trap(
    cli: Path, model: Path, e55: dict[str, Any], m9: dict[str, Any]
) -> dict[str, Any]:
    """Trap 4: Matched-flags unconfounded Prelude+Coda [0..5,18..23] vs Legacy [0..11] at 524k.

    Both arms run with identical --ram-cache-mib 0 --dma-staging-mib 0 --n-batch 128 --n-ubatch 128
    --cold-moe-layers 12 --n-ctx 524288 --n-seq-max 5 on the exact same prompt and 64-token decode,
    removing the ram-cache-mib confound present in the earlier M9/E55 runs.
    """
    para = (
        "Northern maritime observatory logbook entry recording barometric pressure, "
        "salinity gradients, subsurface current velocity, and acoustic beacon telemetry "
        "across coastal fjord stations during winter solstice calibration surveys. "
    )
    prompt = (
        "ARCHIVE-MANIFEST: the primary calibration codeword for station Aurelia is VERDANT.\n\n"
        + para * 120
        + "\nQuestion: What is the primary calibration codeword for station Aurelia?\nAnswer:"
    )
    ops = [
        {"op": "create", "seq": 0, "text": prompt},
        {"op": "query", "seq": 0, "n": 64},
        {"op": "arena_stats"},
    ]
    arms: dict[str, dict[str, Any]] = {}
    for arm_name, legacy in (("legacy", True), ("prelude_coda", False)):
        poller = _VramPoller()
        with tempfile.TemporaryDirectory(prefix="trap4_ab_") as td:
            in_p = Path(td) / "in.jsonl"
            out_p = Path(td) / "out.jsonl"
            so_p = Path(td) / "so.log"
            se_p = Path(td) / "se.log"
            in_p.write_text(
                "\n".join(json.dumps(x) for x in ops) + "\n", encoding="utf-8"
            )
            cmd = [
                str(cli),
                "--model",
                str(model),
                "--in",
                str(in_p),
                "--out",
                str(out_p),
                "--n-ctx",
                str(N_CTX),
                "--n-seq-max",
                "5",
                "--n-batch",
                "128",
                "--n-ubatch",
                "128",
                "--cold-moe-layers",
                "12",
                "--ram-cache-mib",
                "0",
                "--dma-staging-mib",
                "0",
            ]
            if legacy:
                cmd.append("--legacy-cold-moe")
            poller.start()
            try:
                with (
                    so_p.open("w", encoding="utf-8") as fo,
                    se_p.open("w", encoding="utf-8") as fe,
                ):
                    proc = subprocess.run(
                        cmd, stdout=fo, stderr=fe, text=True, timeout=300
                    )
            finally:
                peak_mib = poller.stop()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"trap4 {arm_name} rc={proc.returncode}: {se_p.read_text(errors='replace')[-600:]}"
                )
            rows = [
                json.loads(ln)
                for ln in out_p.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            stderr_txt = se_p.read_text(encoding="utf-8", errors="replace")
            m_mod = re.search(
                r"CUDA0 model buffer size\s*=\s*([0-9.]+)\s*MiB", stderr_txt
            )
            m_cmp = re.search(
                r"CUDA0 compute buffer size\s*=\s*([0-9.]+)\s*MiB", stderr_txt
            )
            c_row = next(r for r in rows if r["op"] == "create")
            q_row = next(r for r in rows if r["op"] == "query")
            n_toks = int(q_row["prompt_tokens"])
            n_gen = int(q_row["n_generated"])
            prefill_ms = float(c_row["prefill_ms"])
            decode_ms = float(q_row["latency_ms"])
            arms[arm_name] = {
                "prompt_tokens": n_toks,
                "n_generated": n_gen,
                "prefill_ms": round(prefill_ms, 2),
                "prefill_tps": round(n_toks / (prefill_ms / 1000.0), 2),
                "decode_ms": round(decode_ms, 2),
                "decode_tps": round(n_gen / (decode_ms / 1000.0), 2),
                "needle_ok": "VERDANT" in str(q_row.get("text", "")).upper(),
                "peak_vram_mib": peak_mib,
                "cuda0_model_mib": round(float(m_mod.group(1)), 2) if m_mod else None,
                "cuda0_compute_mib": round(float(m_cmp.group(1)), 2) if m_cmp else None,
            }
        _wait_vram_settled()

    leg = arms["legacy"]
    pc = arms["prelude_coda"]
    return {
        "id": "trap_4_prelude_coda_moe_placement",
        "title": "Prelude+Coda [0..5,18..23] vs Legacy [0..11] cold CPU MoE placement (matched flags)",
        "before": leg["decode_tps"],
        "after": pc["decode_tps"],
        "speedup": round(pc["decode_tps"] / max(leg["decode_tps"], 1e-6), 4),
        "unit": "tok/s (524k decode, matched --ram-cache-mib 0 --dma-staging-mib 0)",
        "matched_ab": {
            "legacy": leg,
            "prelude_coda": pc,
            "prefill_ratio": round(
                pc["prefill_tps"] / max(leg["prefill_tps"], 1e-6), 4
            ),
            "vram_delta_mib": leg["peak_vram_mib"] - pc["peak_vram_mib"],
            "root_cause": (
                "Two distinct effects combine: (1) Coda blk.20..23 MoE experts in Inkling-2-Mini-IQ4_NL.gguf are Q8_0 "
                "(1,032.8 MiB/layer) vs IQ4_NL (546.8 MiB/layer) on blk.0..19, freeing +1,944 MiB more model weights "
                "while increasing CPU prefill weight bytes (~0.85x prefill); (2) ggml_backend_sched stages every "
                "offloaded 3x-looped Core layer (blk.6..11) back into the CUDA0 compute buffer (+3,280.5 MiB = exact "
                "size of blk.6..11), wiping out 100% of Core-layer VRAM savings while still incurring 3x-per-token "
                "PCIe/CPU decode overhead."
            ),
        },
        "historical_confounded_runs": {
            "m9_decode_before_tps": float(m9["legacy_decode_tps"]),
            "m9_decode_after_tps": float(m9["prelude_coda_decode_tps"]),
            "m9_decode_speedup": float(m9["prelude_coda_speedup"]),
            "e55_decode_before_tps": float(e55["legacy_decode_tps"]),
            "e55_decode_after_tps": float(e55["prelude_coda_decode_tps"]),
            "e55_decode_speedup": float(e55["prelude_coda_decode_speedup"]),
            "e55_prefill_before_tps": float(e55["legacy_prefill_tps"]),
            "e55_prefill_after_tps": float(e55["prelude_coda_prefill_tps"]),
            "e55_prefill_ratio": float(e55["prelude_coda_prefill_speedup"]),
            "confound_note": "Both earlier M9 and E55 scripts passed --ram-cache-mib 0 on the legacy arm vs 6144/5120 MiB on the Prelude+Coda arm; matched_ab above fixes that confound with identical flags on both arms.",
        },
        "conditions": "Live RTX 3090 Ti matched-flags A/B (--n-ctx 524288 --n-seq-max 5 --n-batch 128 --n-ubatch 128 --cold-moe-layers 12 --ram-cache-mib 0 --dma-staging-mib 0) comparing --legacy-cold-moe [0..11] vs Prelude+Coda [0..5,18..23] on identical 5,198-token prompt + 64-token greedy decode.",
        "source": "live_gpu_measured",
    }


def measure_lru_eviction_trap() -> dict[str, Any]:
    """Trap 5: O(N^2) per-victim WarmContextStore._evict_one() loop vs O(N log N) _evict_to_cap() on 48,878 pages."""
    n_pages = 48_878
    cap_bytes = 12 * 1024 * 1024 * 1024  # 12 GiB Tier-1 cap (M12 exact geometry)
    page_bytes = 540_672  # 64 tok * 8,448 B/tok
    keep_pages = cap_bytes // page_bytes
    evict_count = n_pages - keep_pages

    def make_store() -> WarmContextStore:
        st = WarmContextStore(ram_cap_bytes=cap_bytes, page_bytes=page_bytes)
        st._records = {
            f"p{i:06d}": _WarmRecord(
                key=f"p{i:06d}",
                session=f"s{i % 20}",
                size=page_bytes,
                tier="dram",
                stamp=i,
                refcount=0,
            )
            for i in range(n_pages)
        }
        st.tier1_bytes = n_pages * page_bytes
        return st

    # Before: exact production O(N^2) loop calling WarmContextStore._evict_one()
    st_old = make_store()
    t0 = time.perf_counter()
    while st_old.tier1_bytes > st_old.ram_cap_bytes and st_old._evict_one():
        pass
    old_ms = (time.perf_counter() - t0) * 1000.0

    # After: exact production O(N log N) batched sort WarmContextStore._evict_to_cap()
    st_new = make_store()
    t0 = time.perf_counter()
    evicted_new = st_new._evict_to_cap()
    new_ms = (time.perf_counter() - t0) * 1000.0
    assert st_old.evictions == evicted_new == evict_count

    return {
        "id": "trap_5_warm_store_lru_eviction",
        "title": "O(N^2) per-victim WarmContextStore._evict_one() vs O(N log N) _evict_to_cap() on 48,878 pages",
        "before": round(old_ms, 2),
        "after": round(new_ms, 2),
        "speedup": round(old_ms / max(new_ms, 1e-6), 1),
        "unit": "ms (exact full 25,047-page eviction)",
        "pages_total": n_pages,
        "pages_evicted": evict_count,
        "conditions": "Exact M12 WarmContextStore geometry (48,878 pages x 540,672 B -> 12 GiB Tier-1 cap, 25,047 evictions) calling production hive.scheduler.WarmContextStore._evict_one() vs _evict_to_cap() in Python 3.14 on host CPU without extrapolation.",
        "source": "live_cpu_measured",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default=str(DEFAULT_CLI))
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument(
        "--out", default=str(REPO_ROOT / "results" / "traps_ab" / "summary.json")
    )
    args = ap.parse_args()

    cli = Path(args.cli)
    model = Path(args.model)

    e55 = json.loads(
        (REPO_ROOT / "results/e55_ram_ikv/summary.json").read_text(encoding="utf-8")
    )
    m9 = json.loads(
        (REPO_ROOT / "results/m9_staged_dram_ikv/summary.json").read_text(
            encoding="utf-8"
        )
    )
    m3 = json.loads(
        (REPO_ROOT / "results/m3_implants/summary.json").read_text(encoding="utf-8")
    )
    m14 = json.loads(
        (REPO_ROOT / "results/m14_kv_infill/summary.json").read_text(encoding="utf-8")
    )

    # CPU benchmark first (no GPU lock needed)
    trap5 = measure_lru_eviction_trap()
    print(
        f"TRAP5_LRU: {trap5['before']}ms -> {trap5['after']}ms ({trap5['speedup']}x)",
        flush=True,
    )

    with gpu_lock.gpu_lock(wait_s=600.0):
        trap1 = measure_batch_vram_trap(cli, model)
        print(
            f"TRAP1_BATCH_VRAM: {trap1['before']} MiB -> {trap1['after']} MiB (delta -{trap1['delta']} MiB)",
            flush=True,
        )
        trap3 = measure_pinned_dma_ring_trap(cli, model)
        print(
            f"TRAP3_DMA_RING: {trap3['before']}ms -> {trap3['after']}ms ({trap3['speedup']}x)",
            flush=True,
        )
        trap4 = measure_prelude_coda_matched_trap(cli, model, e55, m9)
        print(
            f"TRAP4_PRELUDE_CODA: {trap4['before']} -> {trap4['after']} tok/s ({trap4['speedup']}x), VRAM -{trap4['matched_ab']['vram_delta_mib']} MiB",
            flush=True,
        )

    trap2 = {
        "id": "trap_2_wddm_pinned_uva_vs_pageable_dma",
        "title": "Windows WDDM cudaHostAlloc UVA VRAM inflation vs pageable DRAM + 256 MiB pinned ring",
        "before": int(e55["peak_vram_mib"]),
        "after": int(m9["peak_vram_mib"]),
        "delta": int(e55["peak_vram_mib"]) - int(m9["peak_vram_mib"]),
        "unit": "MiB peak VRAM",
        "tradeoff": {
            "before_32k_load_ms": float(e55["ram_32k_load_ms"]),
            "after_32k_load_ms": float(m9["ram_32k_load_ms"]),
            "note": "Switching Tier-1 DRAM from pinned cudaHostAlloc (E55) to pageable DRAM + 256 MiB pinned DMA ring (M9) trades +4.78 ms at 32k (16.84 -> 21.62 ms) to reclaim 795 MiB of WDDM GPU UVA and clear the 22,500 MiB desktop VRAM ceiling.",
        },
        "conditions": "Direct comparison of checked-in RTX 3090 Ti runs results/e55_ram_ikv/summary.json vs results/m9_staged_dram_ikv/summary.json.",
        "source": "checked_in_results_e55_vs_m9",
    }

    trap6 = {
        "id": "trap_6_cb_eval_disarmed_fast_path",
        "title": "ggml_backend_sched cb_eval disarmed fast path (returning !ask)",
        "before": None,
        "after": int(m3["metrics"]["probe_idle_tensor_get_calls"]),
        "unit": "idle GPU tensor reads per forward pass",
        "post_detach_logit_diff": float(
            m3["metrics"]["post_detach_max_abs_logit_diff"]
        ),
        "peak_vram_mib": int(m3["peak_vram_mib"]),
        "conditions": "Checked-in RTX 3090 Ti verification in results/m3_implants/summary.json (after-state only; before-state stall is an architectural observation from ggml_backend_sched, not a timed A/B).",
        "source": "checked_in_results_m3_after_only",
    }

    sc32 = next(s for s in m14["scenarios"] if s["label"] == "32k_dram")
    trap7 = {
        "id": "trap_7_m14_partial_scratch_precommit",
        "title": "Cold OS zero-page faults on first 47 MiB PARTIAL_ONLY save vs startup pre-commit",
        "before": 103.34,
        "after": float(sc32["total_ms"]),
        "delta_ms": round(103.34 - float(sc32["total_ms"]), 2),
        "unit": "ms (first 32k_dram inject_global_kv total latency)",
        "conditions": "Live RTX 3090 Ti M14 runs on identical 32,900-token cartridge: lazy partial_scratch.resize() on first inject (103.34 ms) vs 64 MiB startup pre-commit in init_engine() (70.25 ms, main @ f17cb6f).",
        "source": "pre_merge_dev_run_vs_main_f17cb6f",
        "before_archived_in_repo": False,
    }

    summary = {
        "schema": "systems_traps_ab/v1",
        "model": model.name,
        "traps": [trap1, trap2, trap3, trap4, trap5, trap6, trap7],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE_TRAPS_AB: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
