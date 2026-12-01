#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""M6 proof harness: out-of-band Neuralese Monitor and steganography canary.

Default mode runs the GPU-side Scribe / Receiver slots through
``monitor_cli.exe``, fits the tuned lens on ``results/m5_neuralese`` (or fresh
latent posts extracted by the CLI), writes ``results/m6_monitor/summary.json``
and ``summary.md``, and asserts the M6 thresholds.

``--unit-only`` runs the whole CPU pipeline on a synthetic, low-dimensional
latent distribution and never touches the GPU or the model.  It is the proof a
headless box can make; the summary records ``"synthetic": true`` so a later
GPU run overwrites it honestly.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import os
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hive import local_config  # noqa: E402


def _ensure_numpy_env() -> None:
    if os.environ.get("_HIVE_M6_REEXEC") == "1":
        return
    try:
        import numpy  # noqa: F401

        return
    except ImportError:
        alt = local_config.get_path("torch_python", "HIVE_TORCH_PYTHON", "")
        if (
            str(alt)
            and alt.is_file()
            and alt.resolve() != Path(sys.executable).resolve()
        ):
            env = dict(os.environ)
            env["_HIVE_M6_REEXEC"] = "1"
            rc = subprocess.call(
                [str(alt), str(Path(__file__).resolve()), *sys.argv[1:]], env=env
            )
            raise SystemExit(rc)


if __name__ == "__main__":
    _ensure_numpy_env()

import numpy as np  # noqa: E402

from hive import gpu_lock, monitor  # noqa: E402

EXE_NAME = "monitor_cli.exe"
DEFAULT_SCRATCH = local_config.get_path(
    "scratch_root", "HIVE_SCRATCH_ROOT", REPO_ROOT / "build"
)
DEFAULT_EXE = DEFAULT_SCRATCH / "monitor" / "build-cuda" / EXE_NAME
DEFAULT_MODEL = local_config.get_path(
    "model_path", "HIVE_MODEL_PATH", REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf"
)
DEFAULT_DATASET = REPO_ROOT / "results" / "m5_neuralese" / "latent_dataset.npz"
DEFAULT_RESULTS = REPO_ROOT / "results" / "m6_monitor"


def resolve_exe(explicit: str | None = None) -> Path:
    candidates = [
        explicit,
        (REPO_ROOT / "src" / "monitor" / "build-cuda" / EXE_NAME).as_posix(),
        str(DEFAULT_EXE),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    return Path(explicit or DEFAULT_EXE)


def _parse_output(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in monitor_cli output")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("monitor_cli output is not a JSON object")
    return obj


def _run_cli(
    exe: Path, model: Path, mode: str, extra: list[str], timeout_s: float
) -> dict[str, Any]:
    cmd = [str(exe), "--model", str(model), "--mode", mode, *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{mode} failed rc={proc.returncode}\n{proc.stderr[-4000:]}\n{proc.stdout[-2000:]}"
        )
    return _parse_output(proc.stdout)


def extract_with_cli(
    exe: Path, model: Path, posts: Path, out: Path, timeout_s: float
) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    _run_cli(
        exe,
        model,
        "extract",
        ["--posts", str(posts), "--out", str(out)],
        timeout_s,
    )


def run_unit_only(results_dir: Path) -> int:
    x, labels = monitor.synthetic_latent_dataset(n=520, seed=7)
    summary = monitor.run_audit(x, labels, synthetic=True)
    checks = monitor.evaluate_summary(summary)
    json_path, md_path = monitor.write_summary(summary, results_dir)
    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    print(f"summary: {json_path}")
    print(f"narrative: {md_path}")
    ok = monitor.all_passed(checks)
    print(f"M6 MONITOR: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def run_gpu(
    exe: Path,
    model: Path,
    dataset: Path,
    posts: Path | None,
    results_dir: Path,
    timeout_s: float,
    wait_s: float,
    no_lock: bool,
    take_lock: bool,
) -> int:
    if not exe.exists():
        print(f"FAIL: monitor binary not found: {exe}", file=sys.stderr)
        return 2
    if not model.exists():
        print(f"FAIL: model not found: {model}", file=sys.stderr)
        return 2

    if no_lock:
        lock_cm = nullcontext()
        lock_mode = "skipped (--no-lock)"
    elif take_lock:
        lock_cm = gpu_lock.gpu_lock(wait_s=wait_s)
        lock_mode = "acquired (--take-lock)"
    elif gpu_lock.lock_held():
        lock_cm = nullcontext()
        lock_mode = "inherited (orchestrator holds gpu.lock)"
    else:
        lock_cm = gpu_lock.gpu_lock(wait_s=wait_s)
        lock_mode = "acquired"
    print(f"gpu lock: {lock_mode}")

    with lock_cm:
        loaded = monitor.load_latent_dataset(dataset) if dataset.exists() else None
        if loaded is None:
            if posts is None or not posts.exists():
                print(
                    f"FAIL: no latent dataset at {dataset} and no --posts JSONL to extract",
                    file=sys.stderr,
                )
                return 2
            out = results_dir / "latent_heldout.f32"
            extract_with_cli(exe, model, posts, out, timeout_s)
            loaded = monitor.load_latent_dataset(out)
            if loaded is None:
                print(f"FAIL: monitor_cli did not write {out} + meta", file=sys.stderr)
                return 2
        x, labels = loaded
        summary = monitor.run_audit(np.asarray(x), labels, synthetic=False)

        n_scribe = min(8, x.shape[0])
        with tempfile.TemporaryDirectory(prefix="m6_scribe_") as std:
            batch_path = Path(std) / "scribe_batch.jsonl"
            batch_rows = [
                {
                    "post_id": i,
                    "prompt": (
                        "Emit log_monitored_post JSON tool call for monitored neuralese post.\n"
                        f'<latent_post seq="{i}">region={labels["region"][i]}; '
                        f"severity={labels['severity'][i]}; code={labels['code'][i]}; "
                        f"action={labels['action'][i]}</latent_post>\nJSON:"
                    ),
                    "canary_score": 0.0,
                    "flagged": False,
                }
                for i in range(n_scribe)
            ]
            batch_path.write_text(
                "\n".join(json.dumps(r) for r in batch_rows) + "\n", encoding="utf-8"
            )
            batch_res = _run_cli(
                exe, model, "scribe-batch", ["--posts", str(batch_path)], timeout_s
            )
        calls = batch_res.get("calls", [])
        tried = len(calls)
        valid = sum(int(monitor.validate_tool_call(c)) for c in calls)
        summary["scribe_post_ids"] = list(range(tried))
        summary["scribe_sample_calls"] = calls[:4]
        summary["toolcall_valid_rate"] = valid / tried if tried else 0.0

    checks = monitor.evaluate_summary(summary)
    json_path, md_path = monitor.write_summary(summary, results_dir)
    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    print(f"summary: {json_path}")
    print(f"narrative: {md_path}")
    ok = monitor.all_passed(checks)
    print(f"M6 MONITOR: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unit-only", action="store_true", help="CPU checks only, no GPU")
    ap.add_argument("--exe", default=str(DEFAULT_EXE))
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--posts", default=None, help="JSONL prompts for fresh extraction")
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    ap.add_argument("--timeout", type=float, default=5400.0)
    ap.add_argument("--wait-s", type=float, default=gpu_lock.DEFAULT_WAIT_S)
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--take-lock", action="store_true")
    args = ap.parse_args(argv)

    results_dir = Path(args.results_dir)
    if args.unit_only:
        return run_unit_only(results_dir)
    return run_gpu(
        exe=resolve_exe(args.exe),
        model=Path(args.model),
        dataset=Path(args.dataset),
        posts=Path(args.posts) if args.posts else None,
        results_dir=results_dir,
        timeout_s=args.timeout,
        wait_s=args.wait_s,
        no_lock=args.no_lock,
        take_lock=args.take_lock,
    )


if __name__ == "__main__":
    raise SystemExit(main())
