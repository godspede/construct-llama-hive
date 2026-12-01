#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""E56 verification harness: WHT-KV4 + DC_mean sink folding, Tiered SWA, and CUDA WHT-2bit Top-K page scanner."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hive import gpu_lock, local_config  # noqa: E402

SCHEMA = "e56_wht_sparse_proof/v1"
RESULTS_DIR = REPO_ROOT / "results" / "e56_wht_sparse"


def _find_exe(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
    cfg = local_config.get_path("ikv_wht_exe", "HIVE_IKV_WHT_EXE", "")
    if str(cfg) and cfg.is_file():
        return cfg
    cand = REPO_ROOT / "build" / "ikv_wht" / "ikv_wht_cli.exe"
    if cand.is_file():
        return cand
    raise FileNotFoundError(
        "ikv_wht_cli executable not found; pass --exe or set HIVE_IKV_WHT_EXE"
    )


VRAM_CAP_MIB = 22323


def _current_vram_mib() -> int:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {proc.stderr.strip()}")
    vals = [int(x.strip()) for x in proc.stdout.splitlines() if x.strip().isdigit()]
    if not vals:
        raise RuntimeError("nvidia-smi returned no memory.used values")
    return max(vals)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    exe = _find_exe(args.exe)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_out = RESULTS_DIR / "cli_raw.json"

    cmd = [str(exe), "--out", str(raw_out)]
    if args.synthetic:
        cmd.append("--synthetic")
    else:
        model = (
            Path(args.model)
            if args.model
            else local_config.get_path("model", "HIVE_MODEL", "")
        )
        if not str(model) or not model.is_file():
            raise FileNotFoundError(
                "GGUF model not found; pass --model or set HIVE_MODEL"
            )
        cmd.extend(["--model", str(model), "--n-ctx", "4096", "--n-batch", "2048"])

    env = dict(os.environ)
    llama_dll_dir = local_config.get_path("llama_dll_dir", "HIVE_LLAMA_DLL_DIR", "")
    if str(llama_dll_dir) and llama_dll_dir.is_dir():
        env["PATH"] = f"{llama_dll_dir}{os.pathsep}{env.get('PATH', '')}"

    peak_vram = 0
    if args.synthetic:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
    else:
        with gpu_lock.gpu_lock():
            proc = subprocess.run(
                cmd, capture_output=True, text=True, env=env, timeout=600
            )
            peak_vram = _current_vram_mib()

    if proc.returncode != 0:
        sys.stderr.write(proc.stderr[-2000:] + "\n")
        raise RuntimeError(f"ikv_wht_cli failed with exit {proc.returncode}")

    data: dict[str, Any] = json.loads(raw_out.read_text(encoding="utf-8"))
    if raw_out.is_file():
        raw_out.unlink()

    tswa = data["tiered_swa"]
    gpass = data["global_passes"]
    ps256 = data["page_scan"]["256k"]
    ps1m = data["page_scan"]["1m"]

    gates: list[dict[str, Any]] = [
        {
            "name": "global_wht_kv4_8_25_kib",
            "ok": int(gpass["kv_bytes_per_token"]) == 8448,
            "detail": f"{gpass['kv_bytes_per_token']} B/tok ({gpass['kv_kib_per_token']:.2f} KiB/tok vs 9.00 KiB Q4_0 / 32.00 KiB FP16)",
        },
        {
            "name": "tiered_swa_26_25_mib",
            "ok": int(tswa["payload_bytes"]) == 27525120,
            "detail": f"{tswa['payload_mib']:.2f} MiB vs 160.0 MiB FP16 (6.10x) / 188.0 MiB padded Q4_0 (7.16x)",
        },
        {
            "name": "page_scan_256k_rank1_fast",
            "ok": all(int(v) == 1 for v in ps256["needle_rank"].values())
            and float(ps256["ms"]) < 10.0,
            "detail": f"cuda={ps256['cuda']} {ps256['ms']:.3f} ms ranks={ps256['needle_rank']}",
        },
        {
            "name": "page_scan_1m_rank1_fast",
            "ok": all(int(v) == 1 for v in ps1m["needle_rank"].values())
            and float(ps1m["ms"]) < 25.0,
            "detail": f"cuda={ps1m['cuda']} {ps1m['ms']:.3f} ms ranks={ps1m['needle_rank']}",
        },
    ]

    variants = {v["name"]: v for v in data.get("variants", [])}
    if not data.get("synthetic", True):
        q4 = variants["q4_0"]
        kv4 = variants["wht_kv4"]
        kv4_dc = variants["wht_kv4_dc"]
        tiered = variants["wht_tiered_swa"]

        gates.extend(
            [
                {
                    "name": "capture_sink_and_tokens",
                    "ok": bool(data["capture"]["have_sink"])
                    and int(data["capture"]["n_tokens"]) >= 900,
                    "detail": f"n_tokens={data['capture']['n_tokens']} have_sink={data['capture']['have_sink']}",
                },
                {
                    "name": "dc_mean_improves_over_plain_wht_kv4",
                    "ok": float(kv4_dc["attention_mse"]) < float(kv4["attention_mse"])
                    and float(kv4_dc["output_logit_kl"])
                    < float(kv4["output_logit_kl"]),
                    "detail": (
                        f"attn_mse {kv4['attention_mse']:.6f}->{kv4_dc['attention_mse']:.6f}, "
                        f"logit_kl {kv4['output_logit_kl']:.5f}->{kv4_dc['output_logit_kl']:.5f}"
                    ),
                },
                {
                    "name": "wht_kv4_dc_high_fidelity",
                    "ok": float(kv4_dc["attention_cosine"]) >= 0.999
                    and float(kv4_dc["attention_mse"]) < float(q4["attention_mse"])
                    and float(kv4_dc["output_logit_kl"]) < 0.14
                    and bool(kv4_dc.get("top1_match", False)),
                    "detail": (
                        f"cos={kv4_dc['attention_cosine']:.5f} mse={kv4_dc['attention_mse']:.6f}<q4_0({q4['attention_mse']:.6f}) "
                        f"logit_kl={kv4_dc['output_logit_kl']:.5f} (q4_0={q4['output_logit_kl']:.5f}) top1_match={kv4_dc.get('top1_match')}"
                    ),
                },
                {
                    "name": "tiered_swa_high_fidelity",
                    "ok": float(tiered["attention_cosine"]) >= 0.992
                    and float(tiered["output_logit_kl"]) < 0.25
                    and bool(tiered.get("top1_match", False)),
                    "detail": f"cos={tiered['attention_cosine']:.5f} logit_kl={tiered['output_logit_kl']:.5f} top1_match={tiered.get('top1_match')}",
                },
                {
                    "name": "vram_within_cap",
                    "ok": peak_vram <= VRAM_CAP_MIB,
                    "detail": f"post_run_vram_mib={peak_vram} <= {VRAM_CAP_MIB}",
                },
            ]
        )

    passed = all(bool(g["ok"]) for g in gates)
    summary = {
        "schema": SCHEMA,
        "passed": passed,
        "synthetic": bool(data.get("synthetic", True)),
        "model": data.get("model", "synthetic"),
        "n_prompt_tokens": data.get("n_prompt_tokens", 0),
        "global_passes": gpass,
        "tiered_swa": tswa,
        "page_scan": data["page_scan"],
        "capture": data.get("capture"),
        "variants": data.get("variants", []),
        "gates": gates,
    }
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    md = [
        "# E56: WHT-KV4 + DC_mean Sink Folding, Tiered SWA, and CUDA WHT-2bit Sparse Pager",
        "",
        f"schema: `{SCHEMA}`",
        f"result: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| gate | status | detail |",
        "| --- | --- | --- |",
    ]
    for g in gates:
        md.append(f"| {g['name']} | {'PASS' if g['ok'] else 'FAIL'} | {g['detail']} |")
    (RESULTS_DIR / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    for g in gates:
        print(f"{'PASS' if g['ok'] else 'FAIL'} {g['name']}: {g['detail']}")
    print(f"E56 WHT SPARSE: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
