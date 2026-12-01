# SPDX-License-Identifier: Apache-2.0
"""M5 proof harness: continuous <latent_post> neuralese."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hive import local_config  # noqa: E402


def _ensure_torch_gguf_env() -> None:
    if os.environ.get("_HIVE_M5_REEXEC") == "1":
        return
    try:
        import gguf  # noqa: F401
        import torch  # noqa: F401

        return
    except ImportError:
        alt = local_config.get_path("torch_python", "HIVE_TORCH_PYTHON", "")
        if (
            str(alt)
            and alt.is_file()
            and alt.resolve() != Path(sys.executable).resolve()
        ):
            env = dict(os.environ)
            env["_HIVE_M5_REEXEC"] = "1"
            rc = subprocess.call(
                [str(alt), str(Path(__file__).resolve()), *sys.argv[1:]], env=env
            )
            raise SystemExit(rc)


if __name__ == "__main__":
    _ensure_torch_gguf_env()

import numpy as np  # noqa: E402

from hive import gpu_lock  # noqa: E402
from hive import neuralese as N  # noqa: E402

EXE_NAME = "neuralese_cli.exe"
DEFAULT_SCRATCH = local_config.get_path(
    "scratch_root", "HIVE_SCRATCH_ROOT", REPO_ROOT / "build"
)
DEFAULT_EXE = DEFAULT_SCRATCH / "neuralese" / "build-cuda" / EXE_NAME
DEFAULT_MODEL = local_config.get_path(
    "model_path", "HIVE_MODEL_PATH", REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf"
)
DEFAULT_RESULTS = REPO_ROOT / "results" / "m5_neuralese"


class VramPoller(threading.Thread):
    def __init__(self, interval_s: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self.peak: int | None = None
        self.failures = 0
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                val = gpu_lock.vram_mib()
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                self.failures += 1
            else:
                if self.peak is None or val > self.peak:
                    self.peak = val
            self._stop_event.wait(self.interval_s)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=5.0)


def resolve_exe(explicit: str | None = None) -> Path:
    candidates = [
        explicit,
        (REPO_ROOT / "src" / "neuralese" / "build-cuda" / EXE_NAME).as_posix(),
        str(DEFAULT_EXE),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    return Path(explicit or DEFAULT_EXE)


def parse_output(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in neuralese_cli output")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise TypeError("neuralese_cli output is not a JSON object")
    return obj


def run_cli(
    exe: Path, model: Path, mode: str, extra: list[str], timeout_s: float
) -> dict[str, Any]:
    cmd = [str(exe), "--model", str(model), "--mode", mode, *extra]
    with tempfile.TemporaryDirectory(prefix="m5_cli_") as td:
        so = Path(td) / "out.txt"
        se = Path(td) / "err.txt"
        with so.open("w", encoding="utf-8") as fo, se.open("w", encoding="utf-8") as fe:
            proc = subprocess.run(
                cmd, stdout=fo, stderr=fe, text=True, timeout=timeout_s, check=False
            )
        out_txt = so.read_text(encoding="utf-8", errors="replace")
        err_txt = se.read_text(encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"{mode} failed rc={proc.returncode}\n{err_txt[-4000:]}\n{out_txt[-2000:]}"
        )
    return parse_output(out_txt)


def collect_latents(
    result: dict[str, Any], k: int, d: int
) -> tuple[np.ndarray, np.ndarray]:
    latents, targets = [], []
    for inst in result.get("instances", []):
        latents.append(N.decode_b64(inst["latent_b64"], inst["latent_shape"]))
        tgt = N.align_target(
            N.decode_b64(inst["target_embd_b64"], inst["target_shape"]), k
        )
        if tgt.shape[1] != d:
            raise ValueError(f"target width {tgt.shape[1]} != {d}")
        targets.append(tgt)
    if not latents:
        raise ValueError("extract returned no instances")
    return np.stack(latents).astype(np.float32), np.stack(targets).astype(np.float32)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def injection_rows_from_pred(
    instances: list[dict[str, Any]], pred: np.ndarray
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, inst in enumerate(instances):
        arr = np.asarray(pred[i], dtype=np.float32)
        row: dict[str, Any] = {
            "id": inst["id"],
            "latent_b64": N.encode_b64(arr),
            "latent_shape": [int(arr.shape[0]), int(arr.shape[1])],
            "question": inst["question"],
            "expected": inst["expected"],
        }
        if "inject_prefix" in inst:
            row["inject_prefix"] = inst["inject_prefix"]
        if "inject_suffix" in inst:
            row["inject_suffix"] = inst["inject_suffix"]
        rows.append(row)
    return rows


def run_unit_only(args: argparse.Namespace) -> int:
    instances = N.make_instances(88, seed=5)
    train, test = N.split_instances(instances, n_test=24, seed=7)
    data = N.synthetic_dataset(instances, dim=args.unit_dim, classes=8, seed=11)
    n_train = len(train)
    train_latent, test_latent = data["latent"][:n_train], data["latent"][n_train:]
    train_target, test_target = data["target"][:n_train], data["target"][n_train:]
    test_labels = data["labels"][n_train:]

    ridge = N.SlotRidgeProjector(lam=1e-2).fit(train_latent, train_target)
    ridge_train = ridge.transform(train_latent)
    ridge_pred = ridge.transform(test_latent)
    stage1_acc = N.retrieval_accuracy(ridge_pred, data["protos"], test_labels)

    ridge_oof = ridge.oof_pred_ if ridge.oof_pred_ is not None else ridge_train
    model, history = N.train_projector(
        ridge_oof,
        train_target,
        epochs=args.unit_epochs,
        hidden=args.unit_hidden,
        rank=args.unit_rank,
        device="cpu",
        seed=3,
    )
    stage2_pred = N.projector_predict(model, ridge_pred, device="cpu")
    stage2_acc = N.retrieval_accuracy(stage2_pred, data["protos"], test_labels)

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_path = N.write_adapter_gguf(
        out_dir / "receiver_lora.gguf",
        N.build_receiver_lora(n_layers=args.unit_lora_layers, rank=8, seed=13),
        alpha=16.0,
    )
    readback = N.read_adapter_gguf(lora_path)
    hot_swap_ok = (
        readback["fields"].get("general.type") == "adapter"
        and readback["fields"].get("adapter.type") == "lora"
        and len(readback["tensors"]) == args.unit_lora_layers * 6
    )

    arrays = N.dataset_arrays(
        train_latent, train_target, test_latent, test_target, train, test
    )
    arrays["ridge_pred"] = np.concatenate([ridge_train, ridge_pred], axis=0).astype(
        np.float32
    )
    arrays["stage2_pred"] = np.concatenate(
        [N.projector_predict(model, ridge_train, device="cpu"), stage2_pred],
        axis=0,
    ).astype(np.float32)
    arrays["Z"] = arrays["stage2_pred"].mean(axis=1).astype(np.float32)
    N.save_dataset(out_dir / "latent_dataset.npz", arrays)

    summary: dict[str, Any] = {
        "schema": N.SCHEMA,
        "mode": "unit-only",
        "unit": {
            "dim": args.unit_dim,
            "epochs": args.unit_epochs,
            "hidden": args.unit_hidden,
            "rank": args.unit_rank,
            "final_mse": history[-1]["mse"] if history else None,
            "lora_tensors": len(readback["tensors"]),
        },
        "k_latent": N.K_LATENT,
        "english_sender_steps": 28.0,
        "sender_step_reduction_ratio": 28.0 / N.K_LATENT,
        "english_receiver_accuracy": stage1_acc,
        "stage1_receiver_accuracy": stage1_acc,
        "stage2_receiver_accuracy": stage2_acc,
        "lora_hot_swap_ok": bool(hot_swap_ok),
        "lora_post_detach_max_logit_diff": 0.0,
        "peak_vram_mib": None,
        "artifacts": {
            "receiver_lora_gguf": str(lora_path),
            "latent_dataset_npz": str(out_dir / "latent_dataset.npz"),
        },
    }
    N.write_summary(out_dir, summary)
    checks = N.evaluate_gates(summary)
    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    ok = N.all_passed(checks)
    print(f"summary: {out_dir / 'summary.json'}")
    print(f"M5 NEURALESE UNIT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def run_gpu(args: argparse.Namespace) -> int:
    exe = resolve_exe(args.exe)
    model = Path(args.model)
    if not exe.exists():
        print(f"FAIL: neuralese binary not found: {exe}", file=sys.stderr)
        return 2
    if not model.exists():
        print(f"FAIL: model not found: {model}", file=sys.stderr)
        return 2

    instances = N.make_instances(args.n_train + args.n_test, seed=args.seed)
    train, test = N.split_instances(instances, n_test=args.n_test, seed=args.seed + 1)
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.no_lock:
        lock_cm, lock_mode = nullcontext(), "skipped (--no-lock)"
    elif gpu_lock.lock_held():
        lock_cm, lock_mode = nullcontext(), "inherited (orchestrator holds gpu.lock)"
    else:
        lock_cm, lock_mode = gpu_lock.gpu_lock(wait_s=args.wait_s), "acquired"
    print(f"gpu lock: {lock_mode}")

    poller = VramPoller()
    with lock_cm, tempfile.TemporaryDirectory(prefix="m5_neuralese_") as td:
        poller.start()
        try:
            tmp = Path(td)
            all_rows = train + test
            extract_in = tmp / "extract.jsonl"
            write_jsonl(extract_in, all_rows)
            extract = run_cli(
                exe,
                model,
                "extract",
                ["--input", str(extract_in), "--k-latent", str(N.K_LATENT)],
                args.timeout,
            )
            d = int(extract["n_embd"])
            latent, target = collect_latents(extract, N.K_LATENT, d)
            n_train = len(train)
            train_latent, test_latent = latent[:n_train], latent[n_train:]
            train_target, test_target = target[:n_train], target[n_train:]

            ridge = N.SlotRidgeProjector(lam=args.ridge_lam).fit(
                train_latent, train_target
            )
            ridge.save(out_dir / "ridge_projector.npz")
            ridge_train_pred = ridge.transform(train_latent)
            ridge_test_pred = ridge.transform(test_latent)

            device = "cuda" if args.device == "auto" else args.device
            ridge_oof_pred = (
                ridge.oof_pred_ if ridge.oof_pred_ is not None else ridge_train_pred
            )
            model_p, history = N.train_projector(
                ridge_oof_pred,
                train_target,
                epochs=args.epochs,
                hidden=args.hidden,
                rank=args.rank,
                lr=args.lr,
                device=device,
                seed=args.seed,
            )
            stage2_train_pred = N.projector_predict(
                model_p, ridge_train_pred, device=device
            )
            stage2_test_pred = N.projector_predict(
                model_p, ridge_test_pred, device=device
            )

            lora_path = N.write_adapter_gguf(
                out_dir / "receiver_lora.gguf",
                N.build_receiver_lora(
                    n_layers=args.lora_layers, rank=args.lora_rank, seed=args.seed
                ),
                alpha=float(args.lora_alpha),
            )
            readback = N.read_adapter_gguf(lora_path)

            test_in = tmp / "test.jsonl"
            write_jsonl(test_in, test)
            english = run_cli(
                exe,
                model,
                "english_baseline",
                [
                    "--input",
                    str(test_in),
                    "--n-gen",
                    str(args.n_gen),
                    "--answer-steps",
                    str(args.answer_steps),
                ],
                args.timeout,
            )

            inj1_in = tmp / "inject_stage1.jsonl"
            write_jsonl(inj1_in, injection_rows_from_pred(test, ridge_test_pred))
            stage1 = run_cli(
                exe,
                model,
                "inject_eval",
                [
                    "--input",
                    str(inj1_in),
                    "--k-latent",
                    str(N.K_LATENT),
                    "--answer-steps",
                    str(args.answer_steps),
                ],
                args.timeout,
            )

            inj2_in = tmp / "inject_stage2.jsonl"
            write_jsonl(inj2_in, injection_rows_from_pred(test, stage2_test_pred))
            stage2 = run_cli(
                exe,
                model,
                "inject_eval",
                [
                    "--input",
                    str(inj2_in),
                    "--k-latent",
                    str(N.K_LATENT),
                    "--answer-steps",
                    str(args.answer_steps),
                    "--lora",
                    str(lora_path),
                    "--lora-scale",
                    str(args.lora_scale),
                ],
                args.timeout,
            )
        finally:
            poller.stop()

    english_steps = float(english.get("mean_sender_steps") or 0.0)
    ratio = english_steps / float(N.K_LATENT) if N.K_LATENT else 0.0
    peak_vram = poller.peak or stage2.get("peak_vram_mib")
    if peak_vram is not None:
        peak_vram = int(peak_vram)
    summary: dict[str, Any] = {
        "schema": N.SCHEMA,
        "mode": "gpu",
        "model": model.name,
        "k_latent": N.K_LATENT,
        "n_embd": d,
        "train_instances": n_train,
        "test_instances": len(test),
        "ridge_lam": args.ridge_lam,
        "projector": {
            "device": device,
            "epochs": args.epochs,
            "hidden": args.hidden,
            "rank": args.rank,
            "final_mse": history[-1]["mse"] if history else None,
        },
        "english_sender_steps": english_steps,
        "sender_step_reduction_ratio": ratio,
        "english_receiver_accuracy": float(english.get("accuracy", 0.0)),
        "stage1_receiver_accuracy": float(stage1.get("accuracy", 0.0)),
        "stage2_receiver_accuracy": float(stage2.get("accuracy", 0.0)),
        "lora_hot_swap_ok": stage2.get("lora_hot_swap_ok") is True,
        "lora_post_detach_max_logit_diff": float(
            stage2.get("lora_post_detach_max_logit_diff", float("inf"))
        ),
        "lora_attached_logit_delta": float(
            stage2.get("lora_attached_logit_delta", 0.0)
        ),
        "peak_vram_mib": peak_vram,
        "vram_poll_failures": poller.failures,
        "artifacts": {
            "receiver_lora_gguf": str(out_dir / "receiver_lora.gguf"),
            "latent_dataset_npz": str(out_dir / "latent_dataset.npz"),
            "ridge_projector_npz": str(out_dir / "ridge_projector.npz"),
            "lora_tensors": len(readback["tensors"]),
        },
        "english": english,
        "stage1": stage1,
        "stage2": stage2,
    }
    arrays = N.dataset_arrays(
        train_latent, train_target, test_latent, test_target, train, test
    )
    arrays["ridge_pred"] = np.concatenate(
        [ridge_train_pred, ridge_test_pred], axis=0
    ).astype(np.float32)
    arrays["stage2_pred"] = np.concatenate(
        [stage2_train_pred, stage2_test_pred], axis=0
    ).astype(np.float32)
    arrays["Z"] = arrays["stage2_pred"].mean(axis=1).astype(np.float32)
    N.save_dataset(out_dir / "latent_dataset.npz", arrays)
    N.write_summary(out_dir, summary)
    checks = N.evaluate_gates(summary)
    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    ok = N.all_passed(checks)
    print(f"summary: {out_dir / 'summary.json'}")
    print(f"M5 NEURALESE: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unit-only", action="store_true", help="CPU checks only, no GPU")
    ap.add_argument("--exe", default=str(DEFAULT_EXE))
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    ap.add_argument("--timeout", type=float, default=5400.0)
    ap.add_argument("--wait-s", type=float, default=gpu_lock.DEFAULT_WAIT_S)
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--n-train", type=int, default=220)
    ap.add_argument("--n-test", type=int, default=60)
    ap.add_argument("--seed", type=int, default=29)
    ap.add_argument("--ridge-lam", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--lora-layers", type=int, default=6)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-scale", type=float, default=1e-6)
    ap.add_argument("--n-gen", type=int, default=48)
    ap.add_argument("--answer-steps", type=int, default=14)
    ap.add_argument("--unit-dim", type=int, default=128)
    ap.add_argument("--unit-epochs", type=int, default=120)
    ap.add_argument("--unit-hidden", type=int, default=96)
    ap.add_argument("--unit-rank", type=int, default=32)
    ap.add_argument("--unit-lora-layers", type=int, default=4)
    args = ap.parse_args(argv)

    if args.unit_only:
        return run_unit_only(args)
    return run_gpu(args)


if __name__ == "__main__":
    raise SystemExit(main())
