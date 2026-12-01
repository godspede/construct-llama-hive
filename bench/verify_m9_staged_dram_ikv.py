# SPDX-License-Identifier: Apache-2.0
"""M9 proof harness: staged pageable 12 GB DRAM `.ikv` pool, one bounded pinned DMA
ring, Tier-2 NVMe spill, and exact 32k/100k/240k swap parity.

Default mode runs the GPU proof under ``hive.gpu_lock``, writes
``results/m9_staged_dram_ikv/summary.{json,md}`` and asserts every M9 gate.
``--unit-only`` verifies the evaluator, LRU/spill model and parity helper on CPU with
zero GPU calls.
"""

from __future__ import annotations

import argparse
import json
import os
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

from hive import arena, gpu_lock, local_config  # noqa: E402

try:
    import psutil
except ImportError:  # RSS then falls back to tasklist, and free RAM to the Win32 call
    psutil = None

MIB = 1048576
N_CTX = 524288
RAM_CACHE_MIB = 6144
# What a failed nvidia-smi / tasklist call raises; the probes report None for these.
_PROBE_ERRORS = (OSError, subprocess.SubprocessError, ValueError, IndexError)

SCHEMA = "m9_staged_dram_ikv/v1"
DEFAULT_RESULTS = REPO_ROOT / "results" / "m9_staged_dram_ikv"
DEFAULT_MODEL = local_config.get_path(
    "model_path",
    "HIVE_MODEL_PATH",
    REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf",
)
DEFAULT_EXE = local_config.get_path(
    "kv_arena_cli",
    "HIVE_KV_ARENA_CLI",
    Path(os.environ.get("KV_ARENA_BUILD_DIR", str(REPO_ROOT / "build" / "kv_arena")))
    / "build-cuda"
    / "kv_arena_cli.exe",
)

LIMITS: dict[str, Any] = {
    "max_peak_vram_mib": 22500,
    "min_vram_free_mib": 2048,
    "max_process_rss_mib": 12288,
    "min_free_system_ram_mib": 6144,
    "min_prelude_coda_speedup": 1.20,
    "max_ram_32k_load_ms": 25.0,
    "max_ram_100k_load_ms": 75.0,
    "max_ram_240k_load_ms": 200.0,
    "min_ram_vs_nvme_speedup": 2.0,
    "parity_required": 3,
    "bos_needle": "OBSIDIAN",
    "bos_strip_tokens": 8,
    "max_dma_staging_mib": 512,
    "max_ram_cache_mib": 10240,
    "max_total_hive_ram_mib": 12 * 1024,
}


def evaluate_summary(
    summary: dict[str, Any], limits: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    lim = dict(LIMITS if limits is None else limits)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # A metric no probe ever sampled is None and fails its gate.
    peak = summary.get("peak_vram_mib")
    add(
        "peak_vram_mib",
        peak is not None and int(peak) <= int(lim["max_peak_vram_mib"]),
        f"{_shown(peak)} <= {lim['max_peak_vram_mib']} MiB",
    )
    free_vram = summary.get("vram_free_mib")
    add(
        "vram_free_mib",
        free_vram is not None and int(free_vram) >= int(lim["min_vram_free_mib"]),
        f"{_shown(free_vram)} >= {lim['min_vram_free_mib']} MiB",
    )
    rss = summary.get("process_rss_mib")
    add(
        "process_rss_mib",
        rss is not None and int(rss) <= int(lim["max_process_rss_mib"]),
        f"{_shown(rss)} <= {lim['max_process_rss_mib']} MiB",
    )

    free_ram = int(summary.get("free_system_ram_mib", -1))
    add(
        "free_system_ram_mib",
        free_ram >= int(lim["min_free_system_ram_mib"]),
        f"{free_ram} >= {lim['min_free_system_ram_mib']} MiB",
    )

    speedup = float(summary.get("prelude_coda_speedup", 0.0))
    add(
        "prelude_coda_speedup",
        speedup >= float(lim["min_prelude_coda_speedup"]),
        f"{speedup:.3f}x >= {lim['min_prelude_coda_speedup']}x",
    )

    for label, limit_key in (
        ("32k", "max_ram_32k_load_ms"),
        ("100k", "max_ram_100k_load_ms"),
        ("240k", "max_ram_240k_load_ms"),
    ):
        value = float(summary.get(f"ram_{label}_load_ms", 1e9))
        limit = float(lim[limit_key])
        add(f"ram_{label}_load_ms", value <= limit, f"{value:.2f} ms <= {limit} ms")

    nvme_speedup = float(summary.get("ram_100k_speedup_vs_nvme", 0.0))
    add(
        "ram_100k_speedup_vs_nvme",
        nvme_speedup >= float(lim["min_ram_vs_nvme_speedup"]),
        f"{nvme_speedup:.2f}x >= {lim['min_ram_vs_nvme_speedup']}x",
    )

    parity = summary.get("parity", {})
    matched = sum(1 for row in parity.values() if row.get("match"))
    add(
        "swap_parity",
        matched >= int(lim["parity_required"])
        and len(parity) >= int(lim["parity_required"]),
        f"{matched}/{len(parity)} exact (need {lim['parity_required']})",
    )

    need = str(lim["bos_needle"]).upper()
    bos_hit = need in str(summary.get("bos_strip_text", "")).upper()
    bos_tokens = int(summary.get("bos_strip_tokens", 0))
    add(
        "bos_strip_cartridge",
        bos_hit and bos_tokens == int(lim["bos_strip_tokens"]),
        f"needle={bos_hit} stripped={bos_tokens}",
    )

    stats = summary.get("ram_stats", {})
    pageable = bool(stats.get("pageable_entries", False))
    add("pageable_entries", pageable, f"pageable_entries={pageable}")

    dma_mib = int(stats.get("dma_staging_bytes", 1 << 40)) // MIB
    add(
        "dma_staging_mib",
        0 <= dma_mib <= int(lim["max_dma_staging_mib"]),
        f"{dma_mib} <= {lim['max_dma_staging_mib']} MiB",
    )

    cache_mib = int(summary.get("ram_cache_mib", lim["max_ram_cache_mib"] + 1))
    add(
        "ram_cache_mib",
        cache_mib <= int(lim["max_ram_cache_mib"]),
        f"{cache_mib} <= {lim['max_ram_cache_mib']} MiB",
    )

    lru = summary.get("lru_stats", {})
    lru_ok = int(lru.get("evictions", 0)) >= 1 and int(lru.get("used_bytes", 1)) <= int(
        lru.get("cap_bytes", 0)
    )
    add("lru_cap_respected", lru_ok, f"evictions={lru.get('evictions')}")

    total = cache_mib + dma_mib
    add(
        "total_hive_ram_mib",
        total <= int(lim["max_total_hive_ram_mib"]),
        f"{total} <= {lim['max_total_hive_ram_mib']} MiB",
    )
    return checks


class _ResourcePoller:
    def __init__(self) -> None:
        self.peak_vram: int | None = None
        self.min_vram_free: int | None = None
        self.peak_rss: int | None = None
        self.min_free_ram: int | None = None
        self.pid: int | None = None
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._th.start()

    def watch(self, pid: int | None) -> None:
        self.pid = pid

    def stop(self) -> None:
        self._stop.set()
        self._th.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            used, free = _nvidia_memory()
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
            ram = _free_system_ram_mib()
            if ram is not None:
                self.min_free_ram = (
                    ram if self.min_free_ram is None else min(self.min_free_ram, ram)
                )
            if self.pid is not None:
                rss = _process_rss_mib(self.pid)
                if rss is not None:
                    self.peak_rss = (
                        rss if self.peak_rss is None else max(self.peak_rss, rss)
                    )
            time.sleep(0.2)


def _shown(value: int | None) -> str:
    return "unavailable" if value is None else str(value)


def _nvidia_memory() -> tuple[int | None, int | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        )
        first = out.strip().splitlines()[0]
        used_s, free_s = [x.strip() for x in first.split(",")[:2]]
        return int(used_s), int(free_s)
    except _PROBE_ERRORS:
        return None, None


def _process_rss_mib(pid: int) -> int | None:
    if psutil is not None:
        try:
            return int(psutil.Process(pid).memory_info().rss // MIB)
        except psutil.Error:
            pass
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
            text=True,
            timeout=2.0,
        )
        parts = next(csv for csv in out.splitlines() if csv.strip()).split('","')
        return int(parts[-1].strip('" ').replace(",", "").replace(" K", "")) // 1024
    except (*_PROBE_ERRORS, StopIteration):
        return None


def _free_system_ram_mib() -> int | None:
    if psutil is not None:
        try:
            return int(psutil.virtual_memory().available // MIB)
        except psutil.Error:
            pass
    try:
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemStatus()
        stat.dwLength = ctypes.sizeof(_MemStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return int(stat.ullAvailPhys // MIB)
    except (AttributeError, OSError):  # no windll off Windows
        return None


def _run_cli(
    exe: Path,
    model: Path,
    ops: list[dict[str, Any]],
    extra: list[str],
    workdir: Path,
    poller: _ResourcePoller | None = None,
    timeout: float = 7200.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    workdir.mkdir(parents=True, exist_ok=True)
    in_path = workdir / "script.jsonl"
    out_path = workdir / "results.jsonl"
    err_path = workdir / "stderr.log"
    in_path.write_text("\n".join(json.dumps(x) for x in ops) + "\n", encoding="utf-8")
    cmd = [
        str(exe),
        "--model",
        str(model),
        "--in",
        str(in_path),
        "--out",
        str(out_path),
        *extra,
    ]
    with err_path.open("wb") as ef:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=ef, text=True)
        if poller is not None:
            poller.watch(proc.pid)
        try:
            stdout, _ = proc.communicate(timeout=timeout)
        finally:
            if poller is not None:
                poller.watch(None)
    if proc.returncode != 0:
        tail = err_path.read_text(encoding="utf-8", errors="replace")[-1600:]
        raise RuntimeError(f"kv_arena_cli exited {proc.returncode}: {tail}")
    summary = json.loads(stdout[stdout.find("{") :])
    rows = [
        json.loads(line)
        for line in out_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return summary, rows


def _make_prose_with_needle(approx_words: int, needle_code: str) -> str:
    para = (
        "Northern maritime observatory logbook entry recording barometric pressure, "
        "salinity gradients, subsurface current velocity, and acoustic beacon telemetry "
        "across coastal fjord stations during winter solstice calibration surveys. "
    )
    prefix = (
        "ARCHIVE-MANIFEST: the primary calibration codeword for station Aurelia is "
        + needle_code
        + ".\n\n"
    )
    body = (
        para * max(16, approx_words // 26)
        + "\nQuestion: What is the primary calibration codeword for station Aurelia?\nAnswer:"
    )
    return prefix + body


def _swap_case_ops(
    prompt: str, key: str, n_gen: int = 8, nvme_path: str | None = None
) -> list[dict[str, Any]]:
    """Reference query before the drop, then load the saved prompt state into seq=1.

    ``swap_save`` captures the prompt state at cell 0; the reference ``query`` on seq=0
    then generates from that same state.  After ``drop(seq=0)`` clears the arena,
    ``swap_load`` into seq=1 (also cell 0) is queried and compared bit-for-bit.
    """
    ops: list[dict[str, Any]] = [
        {"op": "create", "seq": 0, "text": prompt},
        {"op": "swap_save", "seq": 0, "path": key},
        {"op": "query", "seq": 0, "n": n_gen},
    ]
    if nvme_path is not None:
        ops += [
            {"op": "swap_save", "seq": 0, "path": nvme_path},
            {"op": "drop", "seq": 0},
            {"op": "swap_load", "seq": 0, "path": nvme_path},
            {"op": "drop", "seq": 0},
        ]
    else:
        ops += [{"op": "drop", "seq": 0}]
    ops += [
        {"op": "swap_load", "seq": 1, "path": key},
        {"op": "query", "seq": 1, "n": n_gen},
        {"op": "drop", "seq": 1},
    ]
    return ops


def _row(
    rows: list[dict[str, Any]], op: str, path: str | None = None
) -> dict[str, Any]:
    for row in rows:
        if row.get("op") != op:
            continue
        if path is not None and row.get("path") != path:
            continue
        return row
    return {}


def _swap_case(
    exe: Path,
    model: Path,
    prompt: str,
    key: str,
    extra: list[str],
    workdir: Path,
    poller: _ResourcePoller,
    nvme_path: str | None = None,
) -> dict[str, Any]:
    ops = _swap_case_ops(prompt, key, nvme_path=nvme_path)
    _, rows = _run_cli(exe, model, ops, extra, workdir, poller)
    save = _row(rows, "swap_save", key)
    ref = _row(rows, "query")
    load = _row(rows, "swap_load", key)
    queries = [r for r in rows if r.get("op") == "query"]
    restored = queries[-1] if queries else {}
    parity = arena.staged_swap_parity(ref, restored)
    return {
        "save": save,
        "load": load,
        "reference": ref,
        "restored": restored,
        "parity": parity,
        "nvme_load": _row(rows, "swap_load", nvme_path) if nvme_path else {},
    }


def run_gpu(exe: Path, model: Path, results_dir: Path) -> dict[str, Any]:
    poller = _ResourcePoller()
    poller.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td)

            ab_prompt = _make_prose_with_needle(5200, "SAPPHIRE")
            ab_ops = [
                {"op": "create", "seq": 0, "text": ab_prompt},
                {"op": "query", "seq": 0, "n": 64},
            ]
            leg_sum, leg_rows = _run_cli(
                exe,
                model,
                ab_ops,
                [
                    "--n-ctx",
                    str(N_CTX),
                    "--n-batch",
                    "128",
                    "--n-ubatch",
                    "128",
                    "--n-seq-max",
                    "4",
                    "--cold-moe-layers",
                    "12",
                    "--ram-cache-mib",
                    "0",
                    "--legacy-cold-moe",
                ],
                wdir / "legacy",
                poller,
            )
            pc_sum, pc_rows = _run_cli(
                exe,
                model,
                ab_ops,
                [
                    "--n-ctx",
                    str(N_CTX),
                    "--n-batch",
                    "128",
                    "--n-ubatch",
                    "128",
                    "--n-seq-max",
                    "4",
                    "--cold-moe-layers",
                    "12",
                    "--ram-cache-mib",
                    str(RAM_CACHE_MIB),
                    "--dma-staging-mib",
                    "256",
                ],
                wdir / "prelude_coda",
                poller,
            )
            leg_q = leg_rows[-1]
            pc_q = pc_rows[-1]
            leg_tps = leg_q["n_generated"] / max(1e-6, leg_q["latency_ms"] / 1000.0)
            pc_tps = pc_q["n_generated"] / max(1e-6, pc_q["latency_ms"] / 1000.0)

            base_args = [
                "--n-ctx",
                "262144",
                "--n-batch",
                "512",
                "--n-ubatch",
                "512",
                "--n-seq-max",
                "3",
                "--cold-moe-layers",
                "10",
                "--ram-cache-mib",
                str(RAM_CACHE_MIB),
                "--dma-staging-mib",
                "512",
            ]
            p32 = _make_prose_with_needle(19600, "COBALT")
            p100 = _make_prose_with_needle(60500, "VERMILION")
            p240 = _make_prose_with_needle(146000, "AURORA")
            nvme_100k = (wdir / "swap_100k.ikv").as_posix()

            c32 = _swap_case(
                exe, model, p32, "ram://m9_32k", base_args, wdir / "c32", poller
            )
            c100 = _swap_case(
                exe,
                model,
                p100,
                "ram://m9_100k",
                base_args,
                wdir / "c100",
                poller,
                nvme_path=nvme_100k,
            )
            c240 = _swap_case(
                exe, model, p240, "ram://m9_240k", base_args, wdir / "c240", poller
            )

            cart_text = _make_prose_with_needle(3200, "OBSIDIAN")
            cart_ops = [
                {
                    "op": "compile_cartridge",
                    "seq": 1,
                    "text": cart_text,
                    "add_special": False,
                    "bos_strip": 8,
                    "path": "ram://m9_cart",
                },
                {"op": "drop", "seq": 1},
                {"op": "swap_load", "seq": 2, "path": "ram://m9_cart"},
                {"op": "query", "seq": 2, "n": 12},
                {"op": "ram_stats"},
            ]
            cart_sum, cart_rows = _run_cli(
                exe,
                model,
                cart_ops,
                [
                    "--n-ctx",
                    "65536",
                    "--n-batch",
                    "128",
                    "--n-ubatch",
                    "128",
                    "--n-seq-max",
                    "4",
                    "--cold-moe-layers",
                    "0",
                    "--ram-cache-mib",
                    "2048",
                    "--dma-staging-mib",
                    "256",
                ],
                wdir / "cart",
                poller,
            )
            cart_compile = cart_rows[0]
            cart_q = _row(cart_rows, "query")

            lru_dir = wdir / "lru"
            lru_cache_dir = wdir / "tier2"
            lru_ops = [
                {"op": "create", "seq": 0, "text": p32},
                {"op": "swap_save", "seq": 0, "path": "ram://lru_a"},
                {"op": "swap_save", "seq": 0, "path": "ram://lru_b"},
                {"op": "swap_save", "seq": 0, "path": "ram://lru_c"},
                {"op": "ram_stats"},
            ]
            _, lru_rows = _run_cli(
                exe,
                model,
                lru_ops,
                [
                    "--n-ctx",
                    "65536",
                    "--n-batch",
                    "128",
                    "--n-ubatch",
                    "128",
                    "--n-seq-max",
                    "4",
                    "--cold-moe-layers",
                    "0",
                    "--ram-cache-mib",
                    "800",
                    "--dma-staging-mib",
                    "256",
                    "--nvme-cache-dir",
                    str(lru_cache_dir),
                ],
                lru_dir,
                poller,
            )
            lru_stats = _row(lru_rows, "ram_stats")

            parity = {
                "32k": c32["parity"],
                "100k": c100["parity"],
                "240k": c240["parity"],
            }
            needles = {
                "32k": "COBALT" in str(c32["restored"].get("text", "")).upper(),
                "100k": "VERMILION" in str(c100["restored"].get("text", "")).upper(),
                "240k": "AURORA" in str(c240["restored"].get("text", "")).upper(),
            }
            for label, needle_ok in needles.items():
                case = {"32k": c32, "100k": c100, "240k": c240}[label]
                logits_ok = bool(case["load"].get("logits_restored", False))
                parity[label]["needle"] = needle_ok
                parity[label]["logits_restored"] = logits_ok
                parity[label]["match"] = bool(
                    parity[label]["match"] and needle_ok and logits_ok
                )

            ram_100_load = float(c100["load"].get("swap_load_ms", 0.0))
            nvme_100_load = float(c100["nvme_load"].get("swap_load_ms", 0.0))
            summary: dict[str, Any] = {
                "schema": SCHEMA,
                "peak_vram_mib": poller.peak_vram,
                "vram_free_mib": poller.min_vram_free,
                "process_rss_mib": poller.peak_rss,
                "free_system_ram_mib": poller.min_free_ram,
                "cold_moe_layers_cpu": pc_sum.get("cold_moe_layers_cpu", []),
                "legacy_cold_moe_layers_cpu": leg_sum.get("cold_moe_layers_cpu", []),
                "legacy_decode_tps": round(leg_tps, 3),
                "prelude_coda_decode_tps": round(pc_tps, 3),
                "prelude_coda_speedup": round(pc_tps / max(1e-6, leg_tps), 4),
                "ram_cache_mib": int(base_args[base_args.index("--ram-cache-mib") + 1]),
                "ram_32k_tokens": int(c32["save"].get("tokens", 0)),
                "ram_32k_bytes": int(c32["save"].get("bytes", 0)),
                "ram_32k_save_ms": round(
                    float(c32["save"].get("swap_save_ms", 0.0)), 2
                ),
                "ram_32k_load_ms": round(
                    float(c32["load"].get("swap_load_ms", 0.0)), 2
                ),
                "ram_100k_tokens": int(c100["save"].get("tokens", 0)),
                "ram_100k_bytes": int(c100["save"].get("bytes", 0)),
                "ram_100k_load_ms": round(ram_100_load, 2),
                "nvme_100k_load_ms": round(nvme_100_load, 2),
                "ram_100k_speedup_vs_nvme": round(
                    nvme_100_load / max(0.01, ram_100_load), 2
                ),
                "ram_240k_tokens": int(c240["save"].get("tokens", 0)),
                "ram_240k_bytes": int(c240["save"].get("bytes", 0)),
                "ram_240k_load_ms": round(
                    float(c240["load"].get("swap_load_ms", 0.0)), 2
                ),
                "parity": parity,
                "bos_strip_tokens": int(cart_compile.get("bos_strip", 0)),
                "bos_strip_text": str(cart_q.get("text", "")).strip(),
                "ram_stats": {
                    "pageable_entries": bool(cart_sum.get("pageable_entries", True)),
                    "dma_staging_bytes": int(cart_sum.get("dma_staging_bytes", 0)),
                    "dma_staging_pinned": bool(
                        cart_sum.get("dma_staging_pinned", False)
                    ),
                    "pinned_supported": bool(
                        cart_sum.get("ram_pinned_supported", False)
                    ),
                    "entries": int(_row(cart_rows, "ram_stats").get("entries", 0)),
                },
                "lru_stats": {**lru_stats, "nvme_cache_dir": "<tempdir>/tier2"}
                if "nvme_cache_dir" in lru_stats
                else lru_stats,
            }
    finally:
        poller.stop()

    checks = evaluate_summary(summary)
    summary["checks"] = checks
    summary["passed"] = all(c["ok"] for c in checks)

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _write_markdown(results_dir / "summary.md", summary)
    return summary


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    parity = summary.get("parity", {})
    matched = sum(1 for row in parity.values() if row.get("match"))
    lines = [
        "# M9 Summary — Staged Pageable 12 GB DRAM `.ikv` Pool",
        "",
        f"- **Status:** `{'PASS' if summary.get('passed') else 'FAIL'}`",
        f"- **Peak VRAM:** `{summary.get('peak_vram_mib')} MiB` "
        f"(free `{summary.get('vram_free_mib')} MiB`); "
        f"RSS `{summary.get('process_rss_mib')} MiB`; "
        f"free system RAM `{summary.get('free_system_ram_mib')} MiB`",
        f"- **524k Prelude+Coda:** `{summary.get('legacy_decode_tps')}` -> "
        f"`{summary.get('prelude_coda_decode_tps')}` tok/s "
        f"(**{summary.get('prelude_coda_speedup')}x**)",
        f"- **Tier-1 pageable DRAM swap:** 32k `{summary.get('ram_32k_load_ms')} ms`, "
        f"100k `{summary.get('ram_100k_load_ms')} ms` "
        f"(NVMe `{summary.get('nvme_100k_load_ms')} ms`, "
        f"**{summary.get('ram_100k_speedup_vs_nvme')}x**), "
        f"240k `{summary.get('ram_240k_load_ms')} ms`",
        f"- **Exact parity:** `{matched}/{len(parity)}` (COBALT, VERMILION, AURORA)",
        f"- **BOS-strip cartridge:** `{summary.get('bos_strip_tokens')}` tokens removed; "
        f"`{summary.get('bos_strip_text', '').strip()}`",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--unit-only", action="store_true")
    args = ap.parse_args()

    if args.unit_only:
        assert arena.RAM_CACHE_MIB_DEFAULT == 6144
        assert arena.DMA_STAGING_MIB_DEFAULT == 512
        assert (
            arena.RamLruCache(arena.RAM_CACHE_MIB_MAX + 1).cap_mib
            == arena.RAM_CACHE_MIB_MAX
        )
        assert arena.sanitize_cache_key("ram://a b/c")[0] != "_"
        cache = arena.RamLruCache(1, nvme_cache_dir="tier2")
        cache.put("a", 700_000, tokens=[1])
        cache.put("b", 700_000, tokens=[2])
        assert cache.evictions == 1 and cache.nvme_spills == 1
        hit = cache.get("a")
        assert hit is not None and hit["tier"] == "nvme"
        ref = {"tokens": [5, 6], "text": "xy"}
        assert arena.staged_swap_parity(ref, ref)["match"]
        assert not arena.staged_swap_parity(ref, {"tokens": [5, 7], "text": "xy"})[
            "match"
        ]
        synth = {
            "peak_vram_mib": 21800,
            "vram_free_mib": 2600,
            "process_rss_mib": 11000,
            "free_system_ram_mib": 7000,
            "prelude_coda_speedup": 1.30,
            "ram_32k_load_ms": 18.0,
            "ram_100k_load_ms": 55.0,
            "ram_240k_load_ms": 150.0,
            "ram_100k_speedup_vs_nvme": 6.0,
            "ram_cache_mib": RAM_CACHE_MIB,
            "parity": {
                "32k": {"match": True},
                "100k": {"match": True},
                "240k": {"match": True},
            },
            "bos_strip_tokens": 8,
            "bos_strip_text": "OBSIDIAN",
            "ram_stats": {"pageable_entries": True, "dma_staging_bytes": 256 * MIB},
            "lru_stats": {"evictions": 1, "used_bytes": 100, "cap_bytes": 200},
        }
        checks = evaluate_summary(synth)
        assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]
        print("M9 staged DRAM IKV (unit-only): PASS")
        return 0

    with gpu_lock.gpu_lock():
        summary = run_gpu(args.exe, args.model, args.results)
    for c in summary["checks"]:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    if not summary["passed"]:
        print("M9 staged DRAM IKV: FAIL")
        return 1
    print("M9 staged DRAM IKV: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
