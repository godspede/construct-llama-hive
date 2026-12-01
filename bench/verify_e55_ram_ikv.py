# SPDX-License-Identifier: Apache-2.0
"""E55 benchmark & proof harness: Prelude+Coda MoE placement, CUDA-pinned DRAM
.ikv Tier-1 LRU cache, and 8-token sacrificial BOS-strip .ikv cartridges.

Default mode runs the GPU proof on a single 24 GB GPU under ``hive.gpu_lock``,
writes ``results/e55_ram_ikv/summary.json`` and ``summary.md``, and asserts all
E55 gates.  ``--unit-only`` verifies the gate evaluator and pure planners on CPU
with zero GPU calls.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hive import arena, gpu_lock, local_config  # noqa: E402

SCHEMA = "e55_ram_ikv/v1"
DEFAULT_RESULTS = REPO_ROOT / "results" / "e55_ram_ikv"
DEFAULT_MODEL = local_config.get_path(
    "model_path",
    "HIVE_MODEL_PATH",
    REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf",
)
DEFAULT_EXE = local_config.get_path(
    "kv_arena_cli",
    "HIVE_KV_ARENA_CLI",
    local_config.get_path("scratch_root", "HIVE_SCRATCH_ROOT", REPO_ROOT / "build")
    / "kv_arena"
    / "build-cuda"
    / "kv_arena_cli.exe",
)

LIMITS: dict[str, Any] = {
    "max_peak_vram_mib": 22323,
    "min_decode_speedup_vs_legacy": 1.05,
    "max_ram_32k_load_ms": 120.0,
    "max_ram_100k_load_ms": 250.0,
    "min_ram_vs_nvme_speedup": 2.0,
    "ram_pinned_required": True,
    "parity_required": 1.0,
    "bos_strip_needle_ok": True,
    "lru_eviction_ok": True,
}


def evaluate_summary(
    summary: dict[str, Any], limits: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    lim = dict(LIMITS if limits is None else limits)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    peak = summary.get("peak_vram_mib")
    add(
        "peak_vram_mib",
        peak is not None and int(peak) <= int(lim["max_peak_vram_mib"]),
        f"{peak if peak is not None else 'unavailable'} <= {lim['max_peak_vram_mib']}",
    )

    cold_layers = summary.get("cold_moe_layers_cpu", [])
    no_core = all((x < 6 or x >= 18) for x in cold_layers) and len(cold_layers) in (
        10,
        11,
        12,
    )
    add("prelude_coda_only", no_core, f"cold_layers={cold_layers}")

    sp = float(summary.get("prelude_coda_decode_speedup", 0.0))
    add(
        "prelude_coda_decode_speedup",
        sp >= float(lim["min_decode_speedup_vs_legacy"]),
        f"{sp:.3f}x >= {lim['min_decode_speedup_vs_legacy']}x",
    )

    pinned = bool(summary.get("ram_pinned_supported", False))
    add(
        "ram_pinned_supported",
        pinned is bool(lim["ram_pinned_required"]),
        f"pinned={pinned}",
    )

    r32 = float(summary.get("ram_32k_load_ms", 9999.0))
    add(
        "ram_32k_load_ms",
        r32 <= float(lim["max_ram_32k_load_ms"]),
        f"{r32:.2f} ms <= {lim['max_ram_32k_load_ms']} ms",
    )

    r100 = float(summary.get("ram_100k_load_ms", 9999.0))
    add(
        "ram_100k_load_ms",
        r100 <= float(lim["max_ram_100k_load_ms"]),
        f"{r100:.2f} ms <= {lim['max_ram_100k_load_ms']} ms",
    )

    nvme_sp = float(summary.get("ram_100k_speedup_vs_nvme", 0.0))
    add(
        "ram_100k_speedup_vs_nvme",
        nvme_sp >= float(lim["min_ram_vs_nvme_speedup"]),
        f"{nvme_sp:.2f}x >= {lim['min_ram_vs_nvme_speedup']}x",
    )

    par = float(summary.get("swap_parity", 0.0))
    add(
        "swap_parity",
        abs(par - float(lim["parity_required"])) < 1e-9,
        f"{par:.4f} == {lim['parity_required']}",
    )

    bos_ok = bool(summary.get("bos_strip_needle_hit", False))
    add(
        "bos_strip_cartridge",
        bos_ok is bool(lim["bos_strip_needle_ok"]),
        f"bos_strip_needle_hit={bos_ok}",
    )

    lru_ok = bool(summary.get("lru_cap_respected", False))
    add(
        "lru_cap_respected",
        lru_ok is bool(lim["lru_eviction_ok"]),
        f"lru_cap_respected={lru_ok}",
    )
    return checks


class _VramPoller:
    def __init__(self) -> None:
        self.peak: int | None = None
        self.failures = 0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._th.start()

    def stop(self) -> int | None:
        """Peak MiB, or None when no sample ever succeeded."""
        self._stop.set()
        self._th.join(timeout=2.0)
        if self.failures:
            print(
                f"warning: {self.failures} nvidia-smi samples failed; "
                "peak VRAM may be understated",
                file=sys.stderr,
            )
        return self.peak

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=2.0,
                )
                val = int(out.strip().splitlines()[0].strip())
                if self.peak is None or val > self.peak:
                    self.peak = val
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                self.failures += 1
            self._stop.wait(0.2)


def _run_cli(
    exe: Path, model: Path, ops: list[dict[str, Any]], extra: list[str], workdir: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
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
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=ef, text=True, check=False
        )
    if proc.returncode != 0:
        tail = err_path.read_text(encoding="utf-8", errors="replace")[-1200:]
        raise RuntimeError(f"kv_arena_cli exited {proc.returncode}: {tail}")
    txt = proc.stdout
    summary = json.loads(txt[txt.find("{") :])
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
        (para * max(16, approx_words // 26))
        + "\nQuestion: What is the primary calibration codeword for station Aurelia?\nAnswer:"
    )
    return prefix + body


def run_gpu(exe: Path, model: Path, results_dir: Path) -> dict[str, Any]:
    poller = _VramPoller()
    poller.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td)
            leg_dir = wdir / "leg"
            leg_dir.mkdir()
            ab_prompt = _make_prose_with_needle(5200, "SAPPHIRE")
            ab_ops = [
                {"op": "create", "seq": 0, "text": ab_prompt},
                {"op": "query", "seq": 0, "n": 32},
            ]
            leg_sum, leg_rows = _run_cli(
                exe,
                model,
                ab_ops,
                [
                    "--n-ctx",
                    "524288",
                    "--n-batch",
                    "256",
                    "--n-ubatch",
                    "256",
                    "--n-seq-max",
                    "5",
                    "--cold-moe-layers",
                    "12",
                    "--ram-cache-mib",
                    "0",
                    "--legacy-cold-moe",
                ],
                leg_dir,
            )
            leg_create_s = leg_sum["wall_s"] - (leg_rows[1]["latency_ms"] / 1000.0)
            leg_decode_tps = leg_rows[1]["n_generated"] / (
                leg_rows[1]["latency_ms"] / 1000.0
            )

            pc_dir = wdir / "pc"
            pc_dir.mkdir()
            pc_sum, pc_rows = _run_cli(
                exe,
                model,
                ab_ops,
                [
                    "--n-ctx",
                    "524288",
                    "--n-batch",
                    "256",
                    "--n-ubatch",
                    "256",
                    "--n-seq-max",
                    "5",
                    "--cold-moe-layers",
                    "12",
                    "--ram-cache-mib",
                    "5120",
                ],
                pc_dir,
            )
            pc_create_s = pc_sum["wall_s"] - (pc_rows[1]["latency_ms"] / 1000.0)
            pc_decode_tps = pc_rows[1]["n_generated"] / (
                pc_rows[1]["latency_ms"] / 1000.0
            )
            n_ab_toks = pc_rows[0]["n_tokens"]
            leg_prefill_tps = n_ab_toks / max(0.01, leg_create_s)
            pc_prefill_tps = n_ab_toks / max(0.01, pc_create_s)

            p32k = _make_prose_with_needle(19600, "COBALT")
            p100k = _make_prose_with_needle(60500, "VERMILION")
            pcart = _make_prose_with_needle(3200, "OBSIDIAN")
            nvme_file = (wdir / "swap_100k.ikv").as_posix()

            tier_dir = wdir / "tier"
            tier_dir.mkdir()
            tier_ops = [
                {"op": "create", "seq": 0, "text": p32k},
                {"op": "swap_save", "seq": 0, "path": "ram://sess_32k"},
                {"op": "drop", "seq": 0},
                {"op": "swap_load", "seq": 1, "path": "ram://sess_32k"},
                {"op": "query", "seq": 1, "n": 12, "control": True},
                {"op": "drop", "seq": 1},
                {"op": "create", "seq": 0, "text": p100k},
                {"op": "swap_save", "seq": 0, "path": nvme_file},
                {"op": "swap_save", "seq": 0, "path": "ram://sess_100k"},
                {"op": "drop", "seq": 0},
                {"op": "swap_load", "seq": 0, "path": nvme_file},
                {"op": "drop", "seq": 0},
                {"op": "swap_load", "seq": 2, "path": "ram://sess_100k"},
                {"op": "query", "seq": 2, "n": 12},
                {"op": "drop", "seq": 2},
                {
                    "op": "compile_cartridge",
                    "seq": 1,
                    "text": pcart,
                    "add_special": False,
                    "bos_strip": 8,
                    "path": "ram://cart_obsidian",
                },
                {"op": "drop", "seq": 1},
                {"op": "swap_load", "seq": 2, "path": "ram://cart_obsidian"},
                {"op": "query", "seq": 2, "n": 12},
                {"op": "ram_stats"},
            ]
            t_sum, t_rows = _run_cli(
                exe,
                model,
                tier_ops,
                [
                    "--n-ctx",
                    "262144",
                    "--n-batch",
                    "256",
                    "--n-ubatch",
                    "256",
                    "--n-seq-max",
                    "5",
                    "--cold-moe-layers",
                    "10",
                    "--ram-cache-mib",
                    "5120",
                ],
                tier_dir,
            )

            lru_dir = wdir / "lru"
            lru_dir.mkdir()
            lru_ops = [
                {"op": "create", "seq": 0, "text": p32k},
                {"op": "swap_save", "seq": 0, "path": "ram://a"},
                {"op": "swap_save", "seq": 0, "path": "ram://b"},
                {"op": "swap_save", "seq": 0, "path": "ram://c"},
                {"op": "ram_stats"},
            ]
            _, lru_rows = _run_cli(
                exe,
                model,
                lru_ops,
                ["--n-ctx", "65536", "--n-seq-max", "4", "--ram-cache-mib", "800"],
                lru_dir,
            )
    finally:
        peak_vram = poller.stop()

    r_32k_save = t_rows[1]
    r_32k_load = t_rows[3]
    r_32k_q = t_rows[4]
    r_100k_nvme_save = t_rows[7]
    r_100k_ram_save = t_rows[8]
    r_100k_nvme_load = t_rows[10]
    r_100k_ram_load = t_rows[12]
    r_100k_q = t_rows[13]
    r_cart_compile = t_rows[15]
    r_cart_q = t_rows[18]
    r_stats = t_rows[19]
    lru_stats = lru_rows[4]

    ctrl_match = bool(r_32k_q.get("control", {}).get("match", False))
    hit_32k = "COBALT" in r_32k_q.get("text", "").upper()
    hit_100k = "VERMILION" in r_100k_q.get("text", "").upper()
    hit_bos = "OBSIDIAN" in r_cart_q.get("text", "").upper()
    parity = 1.0 if (ctrl_match and hit_32k and hit_100k) else 0.0

    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "peak_vram_mib": peak_vram,
        "cold_moe_layers_cpu": pc_sum.get("cold_moe_layers_cpu", []),
        "legacy_cold_moe_layers_cpu": leg_sum.get("cold_moe_layers_cpu", []),
        "ab_tokens": n_ab_toks,
        "legacy_prefill_tps": round(leg_prefill_tps, 2),
        "prelude_coda_prefill_tps": round(pc_prefill_tps, 2),
        "prelude_coda_prefill_speedup": round(
            pc_prefill_tps / max(1e-6, leg_prefill_tps), 4
        ),
        "legacy_decode_tps": round(leg_decode_tps, 2),
        "prelude_coda_decode_tps": round(pc_decode_tps, 2),
        "prelude_coda_decode_speedup": round(
            pc_decode_tps / max(1e-6, leg_decode_tps), 4
        ),
        "ram_pinned_supported": bool(t_sum.get("ram_pinned_supported", False)),
        "ram_32k_tokens": r_32k_save.get("tokens", 0),
        "ram_32k_bytes": r_32k_save.get("bytes", 0),
        "ram_32k_save_ms": round(float(r_32k_save["swap_save_ms"]), 2),
        "ram_32k_load_ms": round(float(r_32k_load["swap_load_ms"]), 2),
        "ram_32k_warm_ttft_ms": round(
            float(r_32k_load["swap_load_ms"]) + float(r_32k_q["ttft_ms"]),
            2,
        ),
        "ram_100k_tokens": r_100k_ram_save.get("tokens", 0),
        "ram_100k_bytes": r_100k_ram_save.get("bytes", 0),
        "nvme_100k_save_ms": round(float(r_100k_nvme_save["swap_save_ms"]), 2),
        "nvme_100k_load_ms": round(float(r_100k_nvme_load["swap_load_ms"]), 2),
        "ram_100k_save_ms": round(float(r_100k_ram_save["swap_save_ms"]), 2),
        "ram_100k_load_ms": round(float(r_100k_ram_load["swap_load_ms"]), 2),
        "ram_100k_warm_ttft_ms": round(
            float(r_100k_ram_load["swap_load_ms"]) + float(r_100k_q["ttft_ms"]),
            2,
        ),
        "ram_100k_speedup_vs_nvme": round(
            float(r_100k_nvme_load["swap_load_ms"])
            / max(0.01, float(r_100k_ram_load["swap_load_ms"])),
            2,
        ),
        "swap_parity": parity,
        "ctrl_32k_exact_match": ctrl_match,
        "needle_32k_text": r_32k_q.get("text", "").strip(),
        "needle_100k_text": r_100k_q.get("text", "").strip(),
        "bos_strip_tokens_removed": r_cart_compile.get("bos_strip", 0),
        "bos_strip_cartridge_tokens": r_cart_compile.get("n_tokens", 0),
        "bos_strip_needle_hit": hit_bos,
        "bos_strip_needle_text": r_cart_q.get("text", "").strip(),
        "ram_stats": r_stats,
        "lru_stats": lru_stats,
        "lru_cap_respected": int(lru_stats.get("evictions", 0)) >= 1
        and int(lru_stats.get("used_bytes", 1)) <= int(lru_stats.get("cap_bytes", 0)),
    }
    checks = evaluate_summary(summary)
    summary["checks"] = checks
    summary["passed"] = all(c["ok"] for c in checks)

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    md_lines = [
        "# E55 Summary — Prelude+Coda Offload, Pinned-DRAM `.ikv` Cache & BOS-Strip Cartridges",
        "",
        f"- **Status:** `{'PASS' if summary['passed'] else 'FAIL'}` (`peak_vram_mib = {peak_vram}`)",
        f"- **524k Cold MoE Placement (`12` layers):** `{summary['legacy_cold_moe_layers_cpu']}` (`{summary['legacy_decode_tps']} tok/s`) -> `{summary['cold_moe_layers_cpu']}` (`{summary['prelude_coda_decode_tps']} tok/s`, **`{summary['prelude_coda_decode_speedup']}x` decode**, **`{summary['prelude_coda_prefill_speedup']}x` prefill**)",
        f"- **`32k` Pinned-DRAM `.ikv` Swap (`{summary['ram_32k_tokens']}` tok):** save `{summary['ram_32k_save_ms']} ms`, load **`{summary['ram_32k_load_ms']} ms`**, warm TTFT **`{summary['ram_32k_warm_ttft_ms']} ms`** (`exact_match={ctrl_match}`)",
        f"- **`100k` Pinned-DRAM vs NVMe `.ikv` Swap (`{summary['ram_100k_tokens']}` tok):** NVMe load `{summary['nvme_100k_load_ms']} ms` -> Pinned-DRAM load **`{summary['ram_100k_load_ms']} ms`** (**`{summary['ram_100k_speedup_vs_nvme']}x` faster**)",
        f"- **`8`-Token BOS-Strip Cartridge (`{summary['bos_strip_cartridge_tokens']}` tok):** `bos_strip_needle_hit = {hit_bos}` (`{summary['bos_strip_needle_text']}`)",
        "",
    ]
    (results_dir / "summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--unit-only", action="store_true")
    args = ap.parse_args()

    if args.unit_only:
        assert arena.select_cold_moe_layers(10) == [0, 1, 2, 3, 4, 5, 18, 19, 20, 21]
        synth = {
            "peak_vram_mib": 21900,
            "cold_moe_layers_cpu": [0, 1, 2, 3, 4, 5, 18, 19, 20, 21],
            "prelude_coda_decode_speedup": 1.35,
            "ram_pinned_supported": True,
            "ram_32k_load_ms": 22.0,
            "ram_100k_load_ms": 62.0,
            "ram_100k_speedup_vs_nvme": 9.5,
            "swap_parity": 1.0,
            "bos_strip_needle_hit": True,
            "lru_cap_respected": True,
        }
        cks = evaluate_summary(synth)
        assert all(c["ok"] for c in cks), cks
        print("E55 RAM IKV (unit-only): PASS")
        return 0

    with gpu_lock.gpu_lock():
        summary = run_gpu(args.exe, args.model, args.results)
    for c in summary["checks"]:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    if not summary["passed"]:
        print("E55 RAM IKV: FAIL")
        return 1
    print("E55 RAM IKV: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
