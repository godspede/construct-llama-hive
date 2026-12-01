#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""M10 proof harness: WHT-KV4 8.25 KiB/token, Global-NoPE DC_mean + Lloyd-Max,
26.25 MiB Tiered-SWA, and a >= 3.12M-token two-tier warm `.ikv` pool.

``--unit-only --synthetic`` is CPU-only: it checks the page arithmetic, the
content-hashed pool, dedup/spill/swap parity and the gate evaluator without a
model or GPU.  The default full mode runs ``ikv_wht_cli`` on Inkling-2-Mini,
populates 4 x 240k orchestrators + 12 x 180k workers in
:class:`hive.wht_pool.TwoTierWhtPool`, and writes
``results/m10_wht_3m_pool/summary.{json,md}``.

The full mode honours ``hive.local_config`` for ``model_path``,
``ikv_wht_cli``, ``scratch_root`` and ``gpu_lock_path``: the Tier-2 store lands
under ``<scratch_root>/ikv-pool`` and is deleted after verification, while
``results/m10_wht_3m_pool/summary.{json,md}`` is kept.  It inherits a lock the
orchestrator already holds and takes/releases one only when run standalone.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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

from hive import gpu_lock, local_config, wht_pool  # noqa: E402

SCHEMA = "m10_wht_3m_pool/v1"
RESULTS_DIR = REPO_ROOT / "results" / "m10_wht_3m_pool"
MIB = 1024 * 1024
SCRATCH_ROOT = local_config.get_path(
    "scratch_root", "HIVE_SCRATCH_ROOT", REPO_ROOT / "build"
)
DEFAULT_TIER2_ROOT = SCRATCH_ROOT / "ikv-pool"

LIMITS: dict[str, Any] = {
    "global_kv_bytes": 8_448,
    "tiered_swa_bytes": 27_525_120,
    "max_scan_1m_ms": 2.0,
    "max_logit_kl": 0.10,
    "kl_tie_ceiling": 0.01,
    "kl_tie_margin": 0.002,
    "max_sink_fold_err": 1e-5,
    "min_unique_tokens": 3_120_000,
    "max_tier1_mib": 6_656,  # 6.5 GiB
    "max_process_rss_mib": 12_288,
    "min_free_system_ram_mib": 6_144,
    "max_vram_used_mib": 22_500,
    "min_vram_free_mib": 2_048,
    "max_swap_240k_dram_ms": 200.0,
    "max_swap_100k_nvme_ms": 400.0,
    "max_swap_240k_nvme_ms": 800.0,
    "needle_pct": 100.0,
    "ram_cap_mib": 6_144,
}

SESSIONS: tuple[tuple[str, int], ...] = tuple(
    (f"orch{i}", 240_000) for i in range(4)
) + tuple((f"worker{i:02d}", 180_000) for i in range(12))


# ---------------------------------------------------------------------------
# gate evaluator
# ---------------------------------------------------------------------------
def _as_int(value: Any) -> int:
    """Coerce a JSON number (int, float or numeric string) to ``int``; raise on junk."""
    return int(float(value))


def evaluate_summary(
    summary: dict[str, Any], limits: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    lim = dict(LIMITS if limits is None else limits)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    gp = summary.get("global_passes", {})
    gbytes = int(gp.get("kv_bytes_per_token", 0))
    add(
        "global_wht_kv4_8_25_kib",
        gbytes == int(lim["global_kv_bytes"]),
        f"{gbytes} B/tok ({gbytes / 1024:.2f} KiB/tok, need 8.25)",
    )

    tswa = summary.get("tiered_swa", {})
    tbytes = int(tswa.get("payload_bytes", 0))
    add(
        "tiered_swa_26_25_mib",
        tbytes == int(lim["tiered_swa_bytes"]),
        f"{tbytes} B = {tbytes / MIB:.2f} MiB (need 26.25)",
    )

    scan = summary.get("page_scan", {}).get("1m", {})
    ranks = [int(v) for v in scan.get("needle_rank", {}).values()] if scan else []
    scan_ms = float(scan.get("ms", 1e9)) if scan else 1e9
    add(
        "page_scan_1m_rank1_fast",
        bool(scan.get("cuda", False))
        and len(ranks) == 3
        and all(r == 1 for r in ranks)
        and scan_ms < float(lim["max_scan_1m_ms"]),
        f"cuda={scan.get('cuda')} {scan_ms:.3f} ms < {lim['max_scan_1m_ms']} ranks={scan.get('needle_rank')}",
    )

    variants = {v.get("name"): v for v in summary.get("variants", [])}
    plain = variants.get("wht_kv4")
    dc = variants.get("wht_kv4_dc")
    combined = variants.get("wht_combined")
    if plain and dc:
        mse_ok = float(dc.get("attention_mse", 1e9)) < float(
            plain.get("attention_mse", -1)
        )
        dc_kl = float(dc.get("output_logit_kl", 1e9))
        plain_kl = float(plain.get("output_logit_kl", -1))
        kl_ok = dc_kl <= plain_kl or (
            dc_kl < lim["kl_tie_ceiling"]
            and plain_kl < lim["kl_tie_ceiling"]
            and abs(dc_kl - plain_kl) < lim["kl_tie_margin"]
        )
        add(
            "dc_mean_beats_plain_wht_kv4",
            mse_ok and kl_ok,
            (
                f"mse {plain.get('attention_mse'):.6g}->{dc.get('attention_mse'):.6g}, "
                f"kl {plain.get('output_logit_kl'):.5f}->{dc.get('output_logit_kl'):.5f}"
            ),
        )
        add(
            "dc_mean_top1_and_kl",
            bool(dc.get("top1_match", False))
            and float(dc.get("output_logit_kl", 1e9)) < float(lim["max_logit_kl"]),
            f"top1={dc.get('top1_match')} kl={float(dc.get('output_logit_kl', 1e9)):.5f} < {lim['max_logit_kl']}",
        )
        add(
            "dc_mean_sink_fold_exact",
            float(dc.get("sink_fold_equiv_max_err", 1e9))
            < float(lim["max_sink_fold_err"]),
            f"max_err={float(dc.get('sink_fold_equiv_max_err', 1e9)):.3g} < {lim['max_sink_fold_err']}",
        )
    else:
        add(
            "dc_mean_beats_plain_wht_kv4",
            False,
            "missing wht_kv4 / wht_kv4_dc variants",
        )
        add("dc_mean_top1_and_kl", False, "missing wht_kv4_dc variant")
        add("dc_mean_sink_fold_exact", False, "missing wht_kv4_dc variant")

    if combined:
        add(
            "combined_top1_and_kl",
            bool(combined.get("top1_match", False))
            and float(combined.get("output_logit_kl", 1e9))
            < float(lim["max_logit_kl"]),
            f"top1={combined.get('top1_match')} kl={float(combined.get('output_logit_kl', 1e9)):.5f}",
        )
        add(
            "combined_sink_fold_exact",
            float(combined.get("sink_fold_equiv_max_err", 1e9))
            < float(lim["max_sink_fold_err"]),
            f"max_err={float(combined.get('sink_fold_equiv_max_err', 1e9)):.3g}",
        )
    else:
        add("combined_top1_and_kl", False, "missing wht_combined variant")
        add("combined_sink_fold_exact", False, "missing wht_combined variant")

    pool = summary.get("pool", {})
    add(
        "pool_unique_tokens",
        int(pool.get("unique_tokens", 0)) >= int(lim["min_unique_tokens"]),
        f"{int(pool.get('unique_tokens', 0))} >= {int(lim['min_unique_tokens'])}",
    )
    tier1_mib = float(pool.get("tier1_mib", 1e9))
    add(
        "tier1_ram_cap",
        tier1_mib <= float(lim["max_tier1_mib"]),
        f"{tier1_mib:.1f} MiB <= {lim['max_tier1_mib']} MiB",
    )

    def add_probe(name: str, value: Any, bound: int, *, upper: bool) -> None:
        """A probe that never sampled is unavailable and fails its gate; it is not a number."""
        if value is None:
            add(name, False, f"unavailable (probe never sampled); limit {bound} MiB")
            return
        try:
            v = _as_int(value)
        except (TypeError, ValueError):
            add(name, False, f"malformed probe value {value!r}; limit {bound} MiB")
            return
        add(
            name,
            v <= bound if upper else v >= bound,
            f"{v} {'<=' if upper else '>='} {bound} MiB",
        )

    add_probe(
        "process_rss_mib",
        pool.get("process_rss_mib"),
        int(lim["max_process_rss_mib"]),
        upper=True,
    )
    add_probe(
        "free_system_ram_mib",
        summary.get("free_system_ram_mib"),
        int(lim["min_free_system_ram_mib"]),
        upper=False,
    )
    add_probe(
        "vram_used_mib",
        summary.get("vram_used_mib"),
        int(lim["max_vram_used_mib"]),
        upper=True,
    )
    add_probe(
        "vram_free_mib",
        summary.get("vram_free_mib"),
        int(lim["min_vram_free_mib"]),
        upper=False,
    )

    dram_ms = float(pool.get("swap_240k_dram_ms", 1e9))
    nvme_100 = float(pool.get("swap_100k_nvme_ms", 1e9))
    nvme_240 = float(pool.get("swap_240k_nvme_ms", 1e9))
    add(
        "swap_240k_dram_ms",
        dram_ms <= float(lim["max_swap_240k_dram_ms"]),
        f"{dram_ms:.2f} <= {lim['max_swap_240k_dram_ms']} ms",
    )
    add(
        "swap_100k_nvme_ms",
        nvme_100 <= float(lim["max_swap_100k_nvme_ms"]),
        f"{nvme_100:.2f} <= {lim['max_swap_100k_nvme_ms']} ms",
    )
    add(
        "swap_240k_nvme_ms",
        nvme_240 <= float(lim["max_swap_240k_nvme_ms"]),
        f"{nvme_240:.2f} <= {lim['max_swap_240k_nvme_ms']} ms",
    )

    needle = float(pool.get("needle_reconstruction_pct", 0.0))
    add(
        "needle_page_reconstruction",
        needle >= float(lim["needle_pct"]),
        f"{needle:.1f}% (need 100%)",
    )
    add(
        "page_dedup",
        int(pool.get("unique_pages", 0)) > 0 and int(pool.get("dedup_hits", 0)) > 0,
        f"unique_pages={pool.get('unique_pages')} dedup_hits={pool.get('dedup_hits')}",
    )
    add(
        "tier2_nvme_present",
        int(pool.get("tier2_pages", 0)) > 0,
        f"tier2_pages={pool.get('tier2_pages')}",
    )
    return checks


# ---------------------------------------------------------------------------
# resource probes
# ---------------------------------------------------------------------------
def _nvidia_memory() -> tuple[int | None, int | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3.0,
        )
        first = out.strip().splitlines()[0]
        used_s, free_s = [x.strip() for x in first.split(",")[:2]]
        return int(used_s), int(free_s)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None, None


def _process_rss_mib(pid: int | None) -> int | None:
    if pid is None:
        return wht_pool.process_rss_mib()
    try:
        import psutil  # type: ignore
    except ImportError:
        return wht_pool.process_rss_mib()
    try:
        return int(psutil.Process(pid).memory_info().rss // MIB)
    except psutil.Error:
        return wht_pool.process_rss_mib()


class _ResourcePoller:
    def __init__(self) -> None:
        self.peak_vram: int | None = None
        self.min_vram_free: int | None = None
        self.min_free_ram: int | None = None
        self.peak_rss: int | None = None
        self.failures = 0
        self.pid: int | None = None
        self._halt = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._th.start()

    def watch(self, pid: int | None) -> None:
        self.pid = pid

    def stop(self) -> None:
        self._halt.set()
        self._th.join(timeout=2.0)
        if self.failures:
            print(
                f"warning: {self.failures} resource probe samples failed; "
                "peaks may be understated",
                file=sys.stderr,
            )

    def _loop(self) -> None:
        while not self._halt.is_set():
            used, free = _nvidia_memory()
            ram = wht_pool.free_system_ram_mib()
            rss = _process_rss_mib(self.pid)
            if used is None or free is None or ram is None or rss is None:
                self.failures += 1
            if used is not None:
                self.peak_vram = (
                    used if self.peak_vram is None else max(self.peak_vram, used)
                )
            if free is not None:
                self.min_vram_free = (
                    free
                    if self.min_vram_free is None
                    else min(self.min_vram_free, free)
                )
            if ram is not None:
                self.min_free_ram = (
                    ram if self.min_free_ram is None else min(self.min_free_ram, ram)
                )
            if rss is not None:
                self.peak_rss = (
                    rss if self.peak_rss is None else max(self.peak_rss, rss)
                )
            self._halt.wait(0.25)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _find_exe(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
    cfg = local_config.get_path("ikv_wht_cli", "HIVE_IKV_WHT_CLI", "")
    if str(cfg) and cfg.is_file():
        return cfg
    for cand in (
        REPO_ROOT / "build" / "ikv_wht" / "ikv_wht_cli.exe",
        REPO_ROOT / "build" / "ikv_wht" / "build-cuda" / "ikv_wht_cli.exe",
        SCRATCH_ROOT / "ikv_wht" / "ikv_wht_cli.exe",
        SCRATCH_ROOT / "ikv_wht" / "build-cuda" / "ikv_wht_cli.exe",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "ikv_wht_cli not found; pass --exe or set ikv_wht_cli / HIVE_IKV_WHT_CLI"
    )


def _run_cli(
    exe: Path, args: list[str], out_path: Path, env: dict[str, str], timeout: float
) -> dict[str, Any]:
    cmd = [str(exe), "--out", str(out_path), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr[-2000:] + "\n")
        raise RuntimeError(f"ikv_wht_cli exited {proc.returncode}")
    return json.loads(out_path.read_text(encoding="utf-8"))


def _cli_env() -> dict[str, str]:
    env = dict(os.environ)
    dll = local_config.get_path("llama_dll_dir", "HIVE_LLAMA_DLL_DIR", "")
    if str(dll) and dll.is_dir():
        env["PATH"] = f"{dll}{os.pathsep}{env.get('PATH', '')}"
    return env


# ---------------------------------------------------------------------------
# unit-only CPU proof
# ---------------------------------------------------------------------------
def run_unit_only(tokens: int) -> int:
    plan = wht_pool.plan_pool(tokens, LIMITS["ram_cap_mib"] * MIB)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    page_expected = 64 * 8448
    add(
        "page_arithmetic",
        page_expected == wht_pool.PAGE_BYTES == 540_672
        and wht_pool.PAGE_BYTES % 4096 == 0,
        f"{wht_pool.PAGE_BYTES} B/page = 64 x 8448 = 132 x 4096",
    )
    add(
        "unique_token_plan",
        int(plan["tokens"]) >= int(LIMITS["min_unique_tokens"])
        and int(plan["unique_pages"])
        == LIMITS["min_unique_tokens"] // wht_pool.PAGE_TOKENS,
        f"{plan['tokens']} tokens -> {plan['unique_pages']} pages / {plan['unique_gib']:.2f} GiB",
    )
    add(
        "tier_plan",
        int(plan["tier1_bytes"]) <= int(plan["ram_cap_bytes"])
        and int(plan["tier2_bytes"]) > 0,
        f"tier1 {plan['tier1_bytes'] / MIB:.1f} MiB, tier2 {plan['tier2_gib']:.2f} GiB",
    )

    with tempfile.TemporaryDirectory() as td:
        cap = 4 * wht_pool.PAGE_BYTES
        pool = wht_pool.TwoTierWhtPool(
            cap,
            tier2_dir=Path(td),
            cartridge_bytes=2 * wht_pool.PAGE_BYTES,
            no_buffering=True,
        )
        sessions = [("orch0", 6 * 64), ("worker00", 6 * 64)]
        wht_pool.populate_sessions(pool, sessions, seed=7)
        # Shared prefix: the same four pages enter both sessions, stored once.
        shared = [wht_pool.synthetic_page(100 + i, seed=9) for i in range(4)]
        for page in shared:
            for name, _ in sessions:
                pool.put_page(page, session=name)
        needle = wht_pool.synthetic_page(999, seed=11)
        needle_digest = pool.put_page(needle, session="orch0")
        pool.evict_to_tier2(needle_digest)

        stats = pool.stats()
        add(
            "tier1_cap",
            stats["tier1_bytes"] <= cap and stats["tier1_pages"] <= 4,
            f"tier1 {stats['tier1_pages']} pages / {stats['tier1_mib']:.2f} MiB <= 4 pages",
        )
        add(
            "tier2_spill",
            stats["tier2_pages"] > 0,
            f"tier2 {stats['tier2_pages']} pages",
        )
        add(
            "content_dedup",
            stats["dedup_hits"] == 4
            and stats["unique_pages"] == stats["put_calls"] - stats["dedup_hits"],
            f"dedup_hits={stats['dedup_hits']} unique={stats['unique_pages']} puts={stats['put_calls']}",
        )

        checksum_ok = 0
        total = 0
        for digest in list(pool._records):
            page, ok = pool.reconstruct(digest)
            total += 1
            checksum_ok += 1 if ok else 0
        add(
            "page_reconstruction",
            checksum_ok == total and total > 0,
            f"{checksum_ok}/{total} pages hash-match",
        )

        nvme_swap = pool.swap_session("orch0", 100_000, promote=False)
        dram_swap = pool.swap_session("worker00", 100_000, promote=False)
        add(
            "swap_paths",
            nvme_swap["pages"] > 0 and dram_swap["pages"] > 0,
            f"nvme {nvme_swap['elapsed_ms']:.2f} ms, dram {dram_swap['elapsed_ms']:.2f} ms",
        )
        add(
            "tiered_swa_tail",
            stats["tiered_swa_tail_bytes_per_session"] == 27_525_120
            and stats["tiered_swa_tail_bytes_total"] == 2 * 27_525_120,
            f"{stats['tiered_swa_tail_bytes_per_session']} B/session",
        )
        pool.close()

    # Feed the real gate evaluator a complete, passing summary so its arithmetic
    # is exercised without a model or GPU.
    sample = {
        "global_passes": {"kv_bytes_per_token": 8448},
        "tiered_swa": {"payload_bytes": 27_525_120},
        "page_scan": {
            "1m": {"cuda": True, "ms": 1.2, "needle_rank": {"10": 1, "50": 1, "90": 1}}
        },
        "variants": [
            {"name": "wht_kv4", "attention_mse": 0.0004, "output_logit_kl": 0.12},
            {
                "name": "wht_kv4_dc",
                "attention_mse": 0.0002,
                "output_logit_kl": 0.05,
                "top1_match": True,
                "sink_fold_equiv_max_err": 1e-7,
            },
            {
                "name": "wht_combined",
                "attention_mse": 0.0002,
                "output_logit_kl": 0.06,
                "top1_match": True,
                "sink_fold_equiv_max_err": 1e-7,
            },
        ],
        "pool": {
            "unique_tokens": plan["tokens"],
            "tier1_mib": plan["tier1_bytes"] / MIB,
            "process_rss_mib": 6000,
            "swap_240k_dram_ms": 120.0,
            "swap_100k_nvme_ms": 200.0,
            "swap_240k_nvme_ms": 500.0,
            "needle_reconstruction_pct": 100.0,
            "unique_pages": plan["unique_pages"],
            "dedup_hits": 16,
            "tier2_pages": plan["tier2_pages"],
        },
        "free_system_ram_mib": 16384,
        "vram_used_mib": 18000,
        "vram_free_mib": 6000,
    }
    gates = evaluate_summary(sample)
    add(
        "gate_evaluator",
        all(g["ok"] for g in gates),
        f"{sum(1 for g in gates if g['ok'])}/{len(gates)} sample gates pass",
    )

    for c in checks + gates:
        print(f"{'PASS' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    passed = all(c["ok"] for c in checks) and all(g["ok"] for g in gates)
    print(f"M10 WHT 3M POOL (unit): {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


# ---------------------------------------------------------------------------
# full model + pool proof
# ---------------------------------------------------------------------------
def run_full(
    exe: Path,
    model: Path,
    results_dir: Path,
    *,
    tier2_dir: Path | None,
    no_buffering: bool,
) -> int:
    results_dir.mkdir(parents=True, exist_ok=True)
    lock_path = local_config.get_path(
        "gpu_lock_path", "HIVE_GPU_LOCK", REPO_ROOT / "build" / "gpu.lock"
    )
    inherited_lock = gpu_lock.lock_held(str(lock_path))
    if not inherited_lock and not gpu_lock.acquire_lock(str(lock_path)):
        raise gpu_lock.GpuLockError(f"timed out waiting for {lock_path.name}")
    lock_mode = "inherited" if inherited_lock else "acquired"
    poller = _ResourcePoller()
    poller.start()
    raw_out = results_dir / "cli_raw.json"
    cli: dict[str, Any] = {}
    try:
        poller.watch(os.getpid())
        cli = _run_cli(
            exe,
            ["--model", str(model), "--n-ctx", "4096", "--n-batch", "2048"],
            raw_out,
            _cli_env(),
            timeout=1800.0,
        )
        if raw_out.is_file():
            raw_out.unlink()

        if tier2_dir is None:
            store_root = DEFAULT_TIER2_ROOT / f"run-{os.getpid()}-{int(time.time())}"
            cleanup_root: Path | None = store_root
        else:
            store_root = Path(tier2_dir)
            cleanup_root = None
        try:
            pool = wht_pool.TwoTierWhtPool(
                LIMITS["ram_cap_mib"] * MIB,
                tier2_dir=store_root,
                no_buffering=no_buffering,
            )
            try:
                wht_pool.populate_sessions(pool, SESSIONS, seed=20261128)
                # Shared prefix cartridges: stored once, referenced by every session.
                shared = [
                    wht_pool.synthetic_page(1_000_000 + i, seed=5) for i in range(16)
                ]
                for page in shared:
                    for name, _ in SESSIONS:
                        pool.put_page(page, session=name)
                # Needle page, placed in the oldest session so LRU evicts it.
                needle = wht_pool.synthetic_page(9_999_999, seed=13)
                needle_digest = pool.put_page(needle, session=SESSIONS[0][0])
                pool.evict_to_tier2(needle_digest)

                dram = pool.swap_session(SESSIONS[-1][0], 240_000, promote=False)
                nvme_100 = pool.swap_session(SESSIONS[0][0], 100_000, promote=False)
                nvme_240 = pool.swap_session(SESSIONS[0][0], 240_000, promote=False)

                digests = list(pool._records)
                sample = digests[:: max(1, len(digests) // 200)][:200]
                ok = 0
                for digest in sample:
                    _, good = pool.reconstruct(digest)
                    ok += 1 if good else 0
                _, needle_ok = pool.reconstruct(needle_digest)
                pct = 100.0 * ok / max(1, len(sample))
                if not needle_ok:
                    pct = 0.0

                stats = pool.stats()
            finally:
                pool.close()
        finally:
            if cleanup_root is not None:
                shutil.rmtree(cleanup_root, ignore_errors=True)

        used, free = _nvidia_memory()
        pool_summary = {
            "unique_tokens": stats["unique_tokens"],
            "unique_pages": stats["unique_pages"],
            "tier1_pages": stats["tier1_pages"],
            "tier1_mib": stats["tier1_mib"],
            "tier2_pages": stats["tier2_pages"],
            "tier2_mib": stats["tier2_mib"],
            "dedup_hits": stats["dedup_hits"],
            "process_rss_mib": poller.peak_rss
            if poller.peak_rss is not None
            else stats["process_rss_mib"],
            "swap_240k_dram_ms": dram["elapsed_ms"],
            "swap_100k_nvme_ms": nvme_100["elapsed_ms"],
            "swap_240k_nvme_ms": nvme_240["elapsed_ms"],
            "needle_reconstruction_pct": pct,
            "tiered_swa_tail_bytes_total": stats["tiered_swa_tail_bytes_total"],
            "sessions": stats["sessions"],
            "tier2": stats["tier2"],
        }
        summary = {
            "schema": SCHEMA,
            "model": cli.get("model", model.name),
            "n_prompt_tokens": cli.get("n_prompt_tokens", 0),
            "global_passes": cli.get("global_passes", {}),
            "tiered_swa": cli.get("tiered_swa", {}),
            "page_scan": cli.get("page_scan", {}),
            "capture": cli.get("capture", {}),
            "variants": cli.get("variants", []),
            "pool": pool_summary,
            "gpu_lock": lock_mode,
            "tier2_store": "scratch_root/ikv-pool",
            "vram_used_mib": poller.peak_vram if poller.peak_vram is not None else used,
            "vram_free_mib": free if free is not None else poller.min_vram_free,
            "free_system_ram_mib": min(
                (
                    v
                    for v in (poller.min_free_ram, wht_pool.free_system_ram_mib())
                    if v is not None
                ),
                default=None,
            ),
            "probe_failures": poller.failures,
        }
    finally:
        poller.stop()
        if not inherited_lock:
            gpu_lock.release_lock(str(lock_path))

    gates = evaluate_summary(summary)
    passed = all(g["ok"] for g in gates)
    summary["passed"] = passed
    summary["gates"] = gates
    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    md = [
        "# M10: WHT-KV4 8.25 KiB/token, DC_mean + Lloyd-Max, 26.25 MiB Tiered-SWA, 3M+ Two-Tier Warm Pool",
        "",
        f"schema: `{SCHEMA}`",
        f"result: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| gate | status | detail |",
        "| --- | --- | --- |",
    ]
    for g in gates:
        md.append(f"| {g['name']} | {'PASS' if g['ok'] else 'FAIL'} | {g['detail']} |")
    (results_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    for g in gates:
        print(f"{'PASS' if g['ok'] else 'FAIL'} {g['name']}: {g['detail']}")
    print(f"M10 WHT 3M POOL: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--unit-only", action="store_true", help="CPU-only pool/evaluator checks"
    )
    ap.add_argument(
        "--synthetic", action="store_true", help="do not load a model in full mode"
    )
    ap.add_argument("--exe", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--tokens", type=int, default=3_120_000)
    ap.add_argument("--tier2-dir", default=None)
    ap.add_argument(
        "--buffered-io", action="store_true", help="disable FILE_FLAG_NO_BUFFERING"
    )
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    args = ap.parse_args()

    if args.unit_only:
        return run_unit_only(args.tokens)

    exe = _find_exe(args.exe)
    results_dir = Path(args.out_dir)
    if args.synthetic:
        # Synthetic full mode still exercises the pool at the requested size.
        cli = _run_cli(
            exe,
            ["--synthetic"],
            results_dir / "cli_raw.json",
            _cli_env(),
            timeout=300.0,
        )
        return _run_synthetic_full(cli, results_dir, args)

    model = (
        Path(args.model)
        if args.model
        else local_config.get_path("model_path", "HIVE_MODEL_PATH", "")
    )
    if not str(model) or not Path(model).is_file():
        raise FileNotFoundError(
            "GGUF model not found; pass --model or set model_path / HIVE_MODEL_PATH"
        )
    return run_full(
        exe,
        Path(model),
        results_dir,
        tier2_dir=Path(args.tier2_dir) if args.tier2_dir else None,
        no_buffering=not args.buffered_io,
    )


def _run_synthetic_full(
    cli: dict[str, Any], results_dir: Path, args: argparse.Namespace
) -> int:
    """Full-mode plumbing without a model: CLI scan gates plus a small pool."""
    results_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        pool = wht_pool.TwoTierWhtPool(
            LIMITS["ram_cap_mib"] * MIB,
            tier2_dir=Path(td),
            no_buffering=not args.buffered_io,
        )
        try:
            n = min(int(args.tokens), 64 * 2048)
            sessions = [("synthetic", n)]
            wht_pool.populate_sessions(pool, sessions, seed=1)
            needle = wht_pool.synthetic_page(424242, seed=3)
            nd = pool.put_page(needle, session="synthetic")
            pool.evict_to_tier2(nd)
            _, ok = pool.reconstruct(nd)
            stats = pool.stats()
        finally:
            pool.close()
    summary = {
        "schema": SCHEMA,
        "model": "synthetic",
        "n_prompt_tokens": 0,
        "global_passes": cli.get("global_passes", {}),
        "tiered_swa": cli.get("tiered_swa", {}),
        "page_scan": cli.get("page_scan", {}),
        "capture": {},
        "variants": [],
        "pool": {
            "unique_tokens": stats["unique_tokens"],
            "tier1_mib": stats["tier1_mib"],
            "process_rss_mib": stats["process_rss_mib"],
            "tier2_pages": stats["tier2_pages"],
            "unique_pages": stats["unique_pages"],
            "dedup_hits": max(1, stats["dedup_hits"]),
            "needle_reconstruction_pct": 100.0 if ok else 0.0,
            "swap_240k_dram_ms": 0.0,
            "swap_100k_nvme_ms": 0.0,
            "swap_240k_nvme_ms": 0.0,
        },
        "free_system_ram_mib": wht_pool.free_system_ram_mib() or 0,
        "vram_used_mib": 0,
        "vram_free_mib": (1 << 20),
    }
    gates = evaluate_summary(summary)
    # Synthetic mode cannot prove the model variants or the 3.12M population.
    structural = [
        g
        for g in gates
        if g["name"]
        in (
            "global_wht_kv4_8_25_kib",
            "tiered_swa_26_25_mib",
            "page_scan_1m_rank1_fast",
        )
    ]
    passed = all(g["ok"] for g in structural)
    for g in structural:
        print(f"{'PASS' if g['ok'] else 'FAIL'} {g['name']}: {g['detail']}")
    print(f"M10 WHT 3M POOL (synthetic): {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
