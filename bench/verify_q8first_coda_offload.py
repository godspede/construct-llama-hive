# SPDX-License-Identifier: Apache-2.0
"""Verify Q8_0-first Coda cold-MoE ordering and desktop-safe active context scaling.

Measures the freshly built ``kv_arena_cli`` on live CUDA across:
  1. 524,288 ctx baseline (cold=12, n_batch=128)
  2. 524,288 ctx Q8_0-first fast mode (cold=4 [20..23], n_batch=512)
  3. 524,288 ctx Q8_0-first balanced mode (cold=6 [20..23, 18, 19], n_batch=512)
  4. 786,432 ctx (+50% active context) fast mode (cold=12, n_batch=256, n_seq=4)

All runs enforce the desktop VRAM ceiling (peak <= 22,500 MiB, free >= 2,048 MiB)
and verify exact needle recall plus exact ``cold_moe_layers_cpu`` ordering.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hive.gpu_lock import gpu_lock  # noqa: E402
from hive.local_config import get_path  # noqa: E402

VRAM_PEAK_CEILING_MIB = 22500
VRAM_MIN_FREE_MIB = 2048
MIN_ACTIVE_786K_DECODE_TPS = 28.0
NEEDLE = "VERDANT"
OUT_PATH = ROOT / "results" / "phase3_q8first" / "summary.json"


def _build_prompt() -> str:
    para = (
        "Operational telemetry note: bus calibration nominal across thermal and "
        "storage rings; archival checksum verified with zero parity drift. "
    )
    return (
        f"ARCHIVE-MANIFEST: the primary calibration codeword for station Aurelia is {NEEDLE}.\n\n"
        + para * 120
        + "\nQuestion: What is the primary calibration codeword for station Aurelia?\nAnswer:"
    )


def _poll_nvidia_smi(stop_ev: threading.Event, stats: dict[str, int | None]) -> None:
    while not stop_ev.is_set():
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            ).strip()
            used_s, free_s = [x.strip() for x in out.splitlines()[0].split(",")]
            used, free = int(used_s), int(free_s)
            peak, floor = stats["peak_used_mib"], stats["min_free_mib"]
            stats["peak_used_mib"] = used if peak is None else max(peak, used)
            stats["min_free_mib"] = free if floor is None else min(floor, free)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            stats["probe_failures"] += 1
        stop_ev.wait(0.15)


def _run_case(
    cli: Path,
    model: Path,
    prompt: str,
    *,
    name: str,
    n_ctx: int,
    n_seq: int,
    cold_moe: int,
    n_batch: int,
) -> dict[str, Any]:
    ops = [
        {"op": "create", "seq": 0, "text": prompt},
        {"op": "query", "seq": 0, "n": 64},
        {"op": "arena_stats"},
    ]
    with tempfile.TemporaryDirectory(prefix="q8first_") as td:
        td_p = Path(td)
        in_p = td_p / "in.jsonl"
        out_p = td_p / "out.jsonl"
        so_p = td_p / "so.log"
        se_p = td_p / "se.log"
        in_p.write_text("\n".join(json.dumps(x) for x in ops) + "\n", encoding="utf-8")
        argv = [
            str(cli),
            "--model",
            str(model),
            "--in",
            str(in_p),
            "--out",
            str(out_p),
            "--n-ctx",
            str(n_ctx),
            "--n-seq-max",
            str(n_seq),
            "--n-batch",
            str(n_batch),
            "--n-ubatch",
            str(n_batch),
            "--cold-moe-layers",
            str(cold_moe),
            "--ctk",
            "q4_0",
            "--ctv",
            "q4_0",
            "--ram-cache-mib",
            "0",
            "--dma-staging-mib",
            "0",
        ]

        stats: dict[str, int | None] = {
            "peak_used_mib": None,
            "min_free_mib": None,
            "probe_failures": 0,
        }
        stop_ev = threading.Event()
        poller = threading.Thread(
            target=_poll_nvidia_smi, args=(stop_ev, stats), daemon=True
        )
        poller.start()
        try:
            with (
                so_p.open("w", encoding="utf-8") as fo,
                se_p.open("w", encoding="utf-8") as fe,
            ):
                proc = subprocess.run(
                    argv, stdout=fo, stderr=fe, text=True, timeout=300
                )
        finally:
            stop_ev.set()
            poller.join(timeout=2)

        stderr_txt = se_p.read_text(encoding="utf-8", errors="replace")
        stdout_txt = so_p.read_text(encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(
                f"{name} failed rc={proc.returncode}: {stderr_txt[-600:]}"
            )

        rows = [
            json.loads(ln)
            for ln in out_p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        c_row = next(r for r in rows if r["op"] == "create")
        q_row = next(r for r in rows if r["op"] == "query")

        cold_layers_cpu: list[int] | None = None
        try:
            meta = json.loads(stdout_txt)
        except json.JSONDecodeError as exc:
            print(
                f"warning: {name}: stdout is not JSON ({exc}); "
                "cold_moe_layers_cpu unavailable",
                file=sys.stderr,
            )
        else:
            if isinstance(meta, dict) and "cold_moe_layers_cpu" in meta:
                cold_layers_cpu = [int(x) for x in meta["cold_moe_layers_cpu"]]

        prompt_tokens = int(q_row["prompt_tokens"])
        n_gen = int(q_row["n_generated"])
        prefill_ms = float(c_row["prefill_ms"])
        decode_ms = float(q_row["latency_ms"])
        text = str(q_row.get("text", ""))

        def _buf_mib(label: str) -> float | None:
            m = re.search(
                rf"{re.escape(label)} buffer size\s*=\s*([0-9.]+)\s*MiB", stderr_txt
            )
            return round(float(m.group(1)), 2) if m else None

        return {
            "name": name,
            "n_ctx": n_ctx,
            "n_seq_max": n_seq,
            "cold_moe_layers": cold_moe,
            "cold_moe_layers_cpu": cold_layers_cpu,
            "n_batch": n_batch,
            "prompt_tokens": prompt_tokens,
            "n_generated": n_gen,
            "prefill_ms": round(prefill_ms, 2),
            "prefill_tps": round(prompt_tokens / (prefill_ms / 1000.0), 2),
            "decode_ms": round(decode_ms, 2),
            "decode_tps": round(n_gen / (decode_ms / 1000.0), 2),
            "needle_ok": NEEDLE in text.upper(),
            "peak_vram_mib": stats["peak_used_mib"],
            "min_free_vram_mib": stats["min_free_mib"],
            "vram_probe_failures": stats["probe_failures"],
            # Never sampled (None) is not safe.
            "desktop_safe": (
                stats["peak_used_mib"] is not None
                and stats["min_free_mib"] is not None
                and stats["peak_used_mib"] <= VRAM_PEAK_CEILING_MIB
                and stats["min_free_mib"] >= VRAM_MIN_FREE_MIB
            ),
            "cuda0_model_mib": _buf_mib("CUDA0 model"),
            "cuda0_kv_mib": _buf_mib("CUDA0 KV"),
            "cuda0_compute_mib": _buf_mib("CUDA0 compute"),
        }


def main(argv: list[str] | None = None) -> int:
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    cli = get_path("kv_arena_cli", "HIVE_KV_ARENA_CLI")
    model = get_path("model_path", "HIVE_MODEL_PATH")
    if not cli.is_file() or not model.is_file():
        print(
            f"ERROR: missing binary or model (cli={cli}, model={model})",
            file=sys.stderr,
        )
        return 2

    prompt = _build_prompt()
    cases = [
        ("baseline_524k_cold12_nb128", 524288, 5, 12, 128),
        ("q8first_524k_cold4_nb512", 524288, 5, 4, 512),
        ("q8first_524k_cold6_nb512", 524288, 5, 6, 512),
        ("active_786k_cold12_nb256", 786432, 4, 12, 256),
    ]

    results: list[dict[str, Any]] = []
    with gpu_lock("verify_q8first_coda_offload"):
        for name, n_ctx, n_seq, cold_moe, n_batch in cases:
            row = _run_case(
                cli,
                model,
                prompt,
                name=name,
                n_ctx=n_ctx,
                n_seq=n_seq,
                cold_moe=cold_moe,
                n_batch=n_batch,
            )
            results.append(row)
            print(
                f"{row['name']:28s} layers={row['cold_moe_layers_cpu']} "
                f"prefill={row['prefill_tps']:7.2f} tok/s decode={row['decode_tps']:5.2f} tok/s "
                f"vram={row['peak_vram_mib']} MiB (free={row['min_free_vram_mib']}) "
                f"needle={row['needle_ok']} safe={row['desktop_safe']}",
                flush=True,
            )

    base, c4, c6, c786 = results
    prefill_speedup_c4 = round(c4["prefill_tps"] / base["prefill_tps"], 4)
    decode_speedup_c4 = round(c4["decode_tps"] / base["decode_tps"], 4)
    prefill_speedup_c6 = round(c6["prefill_tps"] / base["prefill_tps"], 4)
    decode_speedup_c6 = round(c6["decode_tps"] / base["decode_tps"], 4)

    checks = {
        "cold4_is_q8_coda_20_23": c4["cold_moe_layers_cpu"] == [20, 21, 22, 23],
        "cold6_is_full_coda": c6["cold_moe_layers_cpu"] == [20, 21, 22, 23, 18, 19],
        "cold12_is_coda_plus_prelude_no_core": (
            base["cold_moe_layers_cpu"] == [20, 21, 22, 23, 18, 19, 0, 1, 2, 3, 4, 5]
        ),
        "all_needle_ok": all(r["needle_ok"] for r in results),
        "all_desktop_safe": all(r["desktop_safe"] for r in results),
        "cold4_prefill_speedup_ge_3x": prefill_speedup_c4 >= 3.0,
        "cold4_decode_speedup_ge_1_25x": decode_speedup_c4 >= 1.25,
        "active_786k_desktop_safe_and_fast": (
            c786["desktop_safe"]
            and c786["needle_ok"]
            and c786["decode_tps"] >= MIN_ACTIVE_786K_DECODE_TPS
        ),
    }
    passed = all(checks.values())

    summary = {
        "schema": "phase3_q8first_coda_offload/v1",
        "model": model.name,
        "passed": passed,
        "checks": checks,
        "speedups_vs_baseline_524k": {
            "cold4_nb512_prefill_x": prefill_speedup_c4,
            "cold4_nb512_decode_x": decode_speedup_c4,
            "cold6_nb512_prefill_x": prefill_speedup_c6,
            "cold6_nb512_decode_x": decode_speedup_c6,
        },
        "runs": results,
        "mechanism": {
            "q8_coda_layers": [20, 21, 22, 23],
            "q8_layer_exps_mib": 1032.8,
            "iq4_nl_layer_exps_mib": 546.8,
            "vram_freed_per_layer_ratio": 1.8888,
            "core_loop_staging_note": (
                "Offloading 3x-looped Core MoE layers (blk.6..17) removes 546.75 MiB/layer "
                "from CUDA0 model buffer but ggml_backend_sched stages an equal 546.75 MiB/layer "
                "back into CUDA0 compute buffer (0.00 MiB net VRAM saved)."
            ),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nQ8_0-FIRST VERIFY: {'PASS' if passed else 'FAIL'} ({sum(checks.values())}/{len(checks)}) -> {OUT_PATH.name}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
