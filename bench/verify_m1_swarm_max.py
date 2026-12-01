# SPDX-License-Identifier: Apache-2.0
"""M1 proof harness: seed the hive, max out a four-slot swarm, and verify.

Default mode runs the GPU proof through ``hive_swarm_cli.exe``, writes
``results/m1_swarm_max/summary.json`` and ``summary.md``, and asserts the M1
thresholds.  ``--unit-only`` exercises only the CPU-side logic (the N-gram
drafter mirror and the summary gates) and never touches the GPU.

Locking is cooperative.  The orchestrator normally runs the proof from
a detached worktree while holding the GPU lock file; when
that lock already exists this harness runs under it and never removes it.  A
standalone run finds no lock, takes one with :mod:`hive.gpu_lock`, and releases
it when done.  ``--take-lock`` forces acquisition (and waits); ``--no-lock``
forces a bare run.

Pure helpers are module-level so ``tests/test_m1_swarm_unit.py`` can import
them by file path.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hive import gpu_lock, local_config  # noqa: E402

EXE_NAME = "hive_swarm_cli.exe"
DEFAULT_EXE = local_config.get_path(
    "swarm_cli",
    "HIVE_SWARM_CLI",
    local_config.get_path("scratch_root", "HIVE_SCRATCH_ROOT", REPO_ROOT / "build")
    / "hive_engine"
    / "build-cuda"
    / EXE_NAME,
)
DEFAULT_MODEL = local_config.get_path(
    "model_path",
    "HIVE_MODEL_PATH",
    REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf",
)
DEFAULT_RESULTS = REPO_ROOT / "results" / "m1_swarm_max"


def resolve_exe(explicit: str | None = None) -> Path:
    """Prefer an explicit path, then this tree, then the shared scratch build."""
    candidates = [
        explicit,
        (REPO_ROOT / "src" / "hive_engine" / "build-cuda" / EXE_NAME).as_posix(),
        str(DEFAULT_EXE),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    return Path(explicit or DEFAULT_EXE)


SCHEMA = "m1_swarm_max/v1"

LIMITS: dict[str, Any] = {
    "min_n_ctx": 524288,
    "max_peak_vram_mib": 22323,
    "needle_accuracy": 1.0,
    "spec_exact_match": True,
    "min_spec_speedup": 1.05,
    "min_batch4_speedup": 1.5,
}


def ngram_draft(ctx: Iterable[int], n: int, k: int) -> list[int]:
    """Pure-Python mirror of the C++ ``ngram_draft``.

    Find the most recent earlier occurrence of the last ``n`` tokens and return
    up to ``k`` tokens that followed it.  The engine uses this for zero-VRAM
    prompt-lookup speculation; the mirror exists so the unit tests can pin the
    behaviour on the CPU.
    """
    toks = list(ctx)
    length = len(toks)
    if n <= 0 or k <= 0 or length < n + 1:
        return []
    base = length - n
    match = -1
    for j in range(base - 1, -1, -1):
        if toks[j : j + n] == toks[base:]:
            match = j
            break
    if match < 0:
        return []
    start = match + n
    return toks[start : start + k]


def parse_output(text: str) -> dict[str, Any]:
    """Read the single JSON object the engine writes to stdout."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in engine output")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("engine output is not a JSON object")
    return obj


def evaluate_summary(
    summary: dict[str, Any], limits: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Return one ``{name, ok, detail}`` record per M1 gate."""
    lim = dict(LIMITS if limits is None else limits)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    n_ctx = summary.get("n_ctx_opened", summary.get("n_ctx", 0)) or 0
    try:
        n_ctx_i = int(n_ctx)
    except (TypeError, ValueError):
        n_ctx_i = 0
    add(
        "n_ctx",
        n_ctx_i >= int(lim["min_n_ctx"]),
        f"{n_ctx_i} >= {lim['min_n_ctx']}",
    )

    peak = summary.get("peak_vram_mib")
    try:
        peak_i = int(peak)
        peak_ok = peak_i <= int(lim["max_peak_vram_mib"])
        peak_detail = f"{peak_i} <= {lim['max_peak_vram_mib']}"
    except (TypeError, ValueError):
        peak_ok = False
        peak_detail = f"{peak!r} is not an integer"
    add("peak_vram_mib", peak_ok, peak_detail)

    try:
        needle = float(summary.get("needle_accuracy", -1.0))
    except (TypeError, ValueError):
        needle = -1.0
    add(
        "needle_accuracy",
        abs(needle - float(lim["needle_accuracy"])) < 1e-9,
        f"{needle:.4f} == {lim['needle_accuracy']}",
    )

    exact = summary.get("spec_exact_match") is bool(lim["spec_exact_match"])
    add("spec_exact_match", exact, f"{summary.get('spec_exact_match')!r} is True")

    try:
        speedup = float(summary.get("spec_speedup", 0.0))
    except (TypeError, ValueError):
        speedup = 0.0
    add(
        "spec_speedup",
        speedup > float(lim["min_spec_speedup"]),
        f"{speedup:.4f} > {lim['min_spec_speedup']}",
    )

    try:
        b4 = float(summary.get("batch4_speedup", 0.0))
    except (TypeError, ValueError):
        b4 = 0.0
    add(
        "batch4_speedup",
        b4 > float(lim["min_batch4_speedup"]),
        f"{b4:.4f} > {lim['min_batch4_speedup']}",
    )
    return checks


def all_passed(checks: Iterable[dict[str, Any]]) -> bool:
    return all(bool(c.get("ok")) for c in checks)


def merge_results(
    envelope: dict[str, Any],
    self_spec: dict[str, Any],
    peak_vram_mib: int | None = None,
) -> dict[str, Any]:
    """Flatten the two engine results into the summary the gates read."""
    peak = peak_vram_mib
    if peak is None:
        peak = envelope.get("peak_vram_mib")
    if isinstance(envelope.get("model"), str):
        envelope["model"] = Path(envelope["model"]).name
    if isinstance(self_spec.get("model"), str):
        self_spec["model"] = Path(self_spec["model"]).name

    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "n_ctx": envelope.get("n_ctx"),
        "n_ctx_opened": envelope.get("n_ctx_opened"),
        "n_ctx_seq": envelope.get("n_ctx_seq"),
        "n_seq_max": envelope.get("n_seq_max"),
        "slots": envelope.get("slots"),
        "swa_full": envelope.get("swa_full"),
        "kv_unified": envelope.get("kv_unified"),
        "type_k": envelope.get("type_k"),
        "type_v": envelope.get("type_v"),
        "prompt_tokens": envelope.get("prompt_tokens"),
        "prefill_tps": envelope.get("prefill_tps"),
        "decode1_tps": envelope.get("decode1_tps"),
        "decode4_tps": envelope.get("decode4_tps"),
        "batch4_speedup": envelope.get("batch4_speedup"),
        "needle_accuracy": envelope.get("needle_accuracy"),
        "needle_hits": envelope.get("needle_hits"),
        "needle_expected": envelope.get("needle_expected"),
        "spec_ngram": self_spec.get("spec_ngram"),
        "spec_draft": self_spec.get("spec_draft"),
        "n_gen": self_spec.get("n_gen"),
        "spec_exact_match": self_spec.get("spec_exact_match"),
        "spec_speedup": self_spec.get("spec_speedup"),
        "spec_mismatch_total": self_spec.get("spec_mismatch_total"),
        "spec_accept_rate": self_spec.get("spec_accept_rate"),
        "spec_trim_failures_total": self_spec.get("spec_trim_failures_total"),
        "peak_vram_mib": peak,
        "envelope": envelope,
        "self_spec": self_spec,
    }
    return summary


def render_summary_md(summary: dict[str, Any], checks: list[dict[str, Any]]) -> str:
    lines = [
        "# M1: Seed Hive & Max Out Swarm Engine",
        "",
        f"schema: `{summary.get('schema')}`",
        "",
        "| gate | result | detail |",
        "| --- | --- | --- |",
    ]
    for c in checks:
        lines.append(
            f"| {c['name']} | {'PASS' if c['ok'] else 'FAIL'} | {c['detail']} |"
        )
    lines += [
        "",
        "## Envelope",
        "",
        f"- context opened: {summary.get('n_ctx_opened')} "
        f"(requested {summary.get('n_ctx')}), n_seq_max {summary.get('n_seq_max')}",
        f"- slots: {summary.get('slots')}, swa_full={summary.get('swa_full')}, "
        f"kv_unified={summary.get('kv_unified')}, KV {summary.get('type_k')}/"
        f"{summary.get('type_v')}",
        f"- prompt tokens per slot: {summary.get('prompt_tokens')}",
        f"- prefill: {summary.get('prefill_tps')} tok/s",
        f"- decode 1 slot: {summary.get('decode1_tps')} tok/s; "
        f"4 slots aggregate: {summary.get('decode4_tps')} tok/s "
        f"({summary.get('batch4_speedup')}x)",
        f"- needle accuracy: {summary.get('needle_accuracy')} "
        f"({summary.get('needle_hits')})",
        f"- peak VRAM: {summary.get('peak_vram_mib')} MiB",
        "",
        "## Self-spec",
        "",
        f"- N-gram order: {summary.get('spec_ngram')}, draft K: "
        f"{summary.get('spec_draft')}, n_gen: {summary.get('n_gen')}",
        f"- exact greedy match: {summary.get('spec_exact_match')} "
        f"(mismatches {summary.get('spec_mismatch_total')})",
        f"- draft acceptance: {summary.get('spec_accept_rate')}",
        f"- wall speedup: {summary.get('spec_speedup')}x",
        f"- trim failures: {summary.get('spec_trim_failures_total')}",
        "",
    ]
    return "\n".join(lines)


def run_unit_checks() -> list[str]:
    """CPU-only self-checks used by ``--unit-only`` and the test suite."""
    failures: list[str] = []

    cases = [
        ([1, 2, 3, 4, 1, 2, 3, 4], 2, 3, [1, 2, 3]),
        ([1, 2, 3, 4, 5, 6], 3, 2, []),
        ([7, 7, 7, 7, 7], 3, 2, [7]),
        ([1], 3, 2, []),
    ]
    for ctx, n, k, want in cases:
        got = ngram_draft(ctx, n, k)
        if got != want:
            failures.append(f"ngram_draft({ctx}, {n}, {k}) = {got}, want {want}")

    good = {
        "n_ctx_opened": 524288,
        "peak_vram_mib": 20000,
        "needle_accuracy": 1.0,
        "spec_exact_match": True,
        "spec_speedup": 1.10,
        "batch4_speedup": 2.0,
    }
    checks = evaluate_summary(good)
    if not all_passed(checks):
        failures.append("a passing summary was rejected: " + json.dumps(checks))

    broken = [
        ("n_ctx_opened", 524287),
        ("peak_vram_mib", 22324),
        ("needle_accuracy", 0.75),
        ("spec_exact_match", False),
        ("spec_speedup", 1.05),
        ("batch4_speedup", 1.5),
    ]
    for key, value in broken:
        bad = dict(good)
        bad[key] = value
        bad_checks = evaluate_summary(bad)
        if all_passed(bad_checks):
            failures.append(f"gate for {key}={value!r} did not fail")

    if parse_output('log line\n{"a": 1}\n') != {"a": 1}:
        failures.append("parse_output did not read a noisy JSON object")

    return failures


class VramPoller(threading.Thread):
    """Poll nvidia-smi while the engine owns the GPU."""

    def __init__(self, interval_s: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self.peak: int | None = None  # None until a sample succeeds
        self.failures = 0
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                value = gpu_lock.vram_mib()
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                self.failures += 1
            else:
                if self.peak is None or value > self.peak:
                    self.peak = value
            self._halt.wait(self.interval_s)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5.0)
        if self.failures:
            print(
                f"warning: {self.failures} nvidia-smi samples failed; "
                "peak VRAM may be understated",
                file=sys.stderr,
            )


def _run_engine(
    exe: Path,
    model: Path,
    mode: str,
    extra: list[str],
    timeout_s: float,
) -> dict[str, Any]:
    cmd = [str(exe), "--model", str(model), "--mode", mode, *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{mode} failed rc={proc.returncode}\n{proc.stderr[-4000:]}\n"
            f"{proc.stdout[-2000:]}"
        )
    return parse_output(proc.stdout)


def _load_json(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unit-only", action="store_true", help="CPU checks only, no GPU")
    ap.add_argument("--exe", default=str(DEFAULT_EXE))
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    ap.add_argument("--timeout", type=float, default=5400.0)
    ap.add_argument("--wait-s", type=float, default=gpu_lock.DEFAULT_WAIT_S)
    ap.add_argument("--no-lock", action="store_true", help="skip the shared GPU lock")
    ap.add_argument(
        "--take-lock",
        action="store_true",
        help="force acquiring the GPU lock even if it already exists",
    )
    ap.add_argument("--envelope-json", help="reuse an existing envelope result")
    ap.add_argument("--selfspec-json", help="reuse an existing self-spec result")
    ap.add_argument("--peak-vram-mib", type=int, help="override sampled peak VRAM")
    ap.add_argument("--n-ctx", type=int, default=524288)
    ap.add_argument("--n-seq", type=int, default=4)
    ap.add_argument("--ctk", default="q4_0")
    ap.add_argument("--ctv", default="q4_0")
    ap.add_argument("--decode-steps", type=int, default=48)
    ap.add_argument("--needle-steps", type=int, default=32)
    ap.add_argument("--n-gen", type=int, default=96)
    ap.add_argument("--spec-ngram", type=int, default=3)
    ap.add_argument("--spec-draft", type=int, default=6)
    args = ap.parse_args(argv)

    if args.unit_only:
        failures = run_unit_checks()
        for f in failures:
            print(f"FAIL: {f}")
        print(f"unit checks: {'PASS' if not failures else 'FAIL'}")
        return 0 if not failures else 1

    envelope = _load_json(args.envelope_json)
    self_spec = _load_json(args.selfspec_json)

    exe = resolve_exe(args.exe)
    model = Path(args.model)
    if (envelope is None or self_spec is None) and not exe.exists():
        print(f"FAIL: engine binary not found: {exe}", file=sys.stderr)
        return 2
    if (envelope is None or self_spec is None) and not model.exists():
        print(f"FAIL: model not found: {model}", file=sys.stderr)
        return 2

    poller = VramPoller()
    if args.no_lock:
        lock_cm = nullcontext()
        lock_mode = "skipped (--no-lock)"
    elif args.take_lock:
        lock_cm = gpu_lock.gpu_lock(wait_s=args.wait_s)
        lock_mode = "acquired (--take-lock)"
    elif gpu_lock.lock_held():
        # The orchestrator already holds the lock for this run; never remove it.
        lock_cm = nullcontext()
        lock_mode = "inherited (orchestrator holds gpu.lock)"
    else:
        lock_cm = gpu_lock.gpu_lock(wait_s=args.wait_s)
        lock_mode = "acquired"
    print(f"gpu lock: {lock_mode}")
    with lock_cm:
        if envelope is None or self_spec is None:
            poller.start()
        try:
            if envelope is None:
                envelope = _run_engine(
                    exe,
                    model,
                    "envelope",
                    [
                        "--n-ctx",
                        str(args.n_ctx),
                        "--n-seq",
                        str(args.n_seq),
                        "--ctk",
                        args.ctk,
                        "--ctv",
                        args.ctv,
                        "--decode-steps",
                        str(args.decode_steps),
                        "--needle-steps",
                        str(args.needle_steps),
                    ],
                    args.timeout,
                )
            if self_spec is None:
                self_spec = _run_engine(
                    exe,
                    model,
                    "self-spec",
                    [
                        "--ctk",
                        args.ctk,
                        "--ctv",
                        args.ctv,
                        "--n-gen",
                        str(args.n_gen),
                        "--spec-ngram",
                        str(args.spec_ngram),
                        "--spec-draft",
                        str(args.spec_draft),
                    ],
                    args.timeout,
                )
        finally:
            if poller.is_alive():
                poller.stop()

    peak = args.peak_vram_mib or poller.peak or envelope.get("peak_vram_mib")
    summary = merge_results(envelope, self_spec, peak_vram_mib=peak)
    checks = evaluate_summary(summary)

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(
        render_summary_md(summary, checks), encoding="utf-8"
    )

    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    ok = all_passed(checks)
    print(f"summary: {out_dir / 'summary.json'}")
    print(f"M1 SWARM MAX: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
