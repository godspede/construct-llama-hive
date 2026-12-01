# SPDX-License-Identifier: Apache-2.0
"""M4 proof harness: shared Lamport-DAG ``Board_KV`` versus a text bus.

Default mode runs the GPU proof through ``board_cli.exe``: it encodes every
board post once on ``SEQ_BOARD`` and distributes it to the worker sequences
with ``llama_memory_seq_cp``, then repeats the same tasks through a text-bus
baseline that re-tokenizes and re-prefills each post into every reader.  The
harness writes ``results/m4_board_kv/{summary.json,summary.md}`` and asserts the
M4 gates.

``--unit-only`` runs only the CPU-side logic (the Python Lamport-DAG
coordinator and the summary gates) and never touches the GPU.

Locking is cooperative, exactly as in the M1 harness.  The orchestrator
normally holds the GPU lock file; when it is already held the
harness runs under it and never releases it.  A standalone run takes the lock
with :mod:`hive.gpu_lock` and releases it afterwards.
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

from hive import board as board_mod  # noqa: E402
from hive import gpu_lock, local_config  # noqa: E402

EXE_NAME = "board_cli.exe"
_SCRATCH = local_config.get_path(
    "scratch_root", "HIVE_SCRATCH_ROOT", REPO_ROOT / "build"
)
DEFAULT_EXE = local_config.get_path(
    "board_cli", "HIVE_BOARD_CLI", _SCRATCH / "board" / "build-cuda" / EXE_NAME
)
DEFAULT_MODEL = local_config.get_path(
    "model_path", "HIVE_MODEL_PATH", REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf"
)
DEFAULT_RESULTS = REPO_ROOT / "results" / "m4_board_kv"

SCHEMA = "m4_board_kv/v1"

LIMITS: dict[str, Any] = {
    "min_n_workers": 4,
    "max_private_kv_invalidated_tokens": 0,
    "min_board_kv_solve_rate": 0.90,
    "max_reader_dist_ms_mean": 5.0,
    "max_peak_vram_mib": 22323,
}


def resolve_exe(explicit: str | None = None) -> Path:
    """Prefer an explicit path, then this tree, then the shared scratch build."""
    candidates = [
        explicit,
        (REPO_ROOT / "src" / "board" / "build-cuda" / EXE_NAME).as_posix(),
        str(DEFAULT_EXE),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    return Path(explicit or DEFAULT_EXE)


def parse_output(text: str) -> dict[str, Any]:
    """Read the single JSON object the engine writes to stdout."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in engine output")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("engine output is not a JSON object")
    return obj


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def evaluate_summary(
    summary: dict[str, Any], limits: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Return one ``{name, ok, detail}`` record per M4 gate."""
    lim = dict(LIMITS if limits is None else limits)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    n_workers = _as_int(summary.get("n_workers"), -1)
    add(
        "n_workers",
        n_workers >= int(lim["min_n_workers"]),
        f"{n_workers} >= {lim['min_n_workers']}",
    )

    invalidated = summary.get("private_kv_invalidated_tokens")
    inv = _as_int(invalidated, -1)
    add(
        "private_kv_invalidated_tokens",
        inv == int(lim["max_private_kv_invalidated_tokens"]),
        f"{invalidated!r} == {lim['max_private_kv_invalidated_tokens']}",
    )

    board_rate = _as_float(summary.get("board_kv_solve_rate"), -1.0)
    text_rate = _as_float(summary.get("text_bus_solve_rate"), -1.0)
    add(
        "board_kv_solve_rate_vs_text_bus",
        board_rate >= text_rate,
        f"{board_rate:.4f} >= {text_rate:.4f}",
    )
    add(
        "board_kv_solve_rate",
        board_rate >= float(lim["min_board_kv_solve_rate"]),
        f"{board_rate:.4f} >= {lim['min_board_kv_solve_rate']}",
    )

    board_wall = _as_float(summary.get("board_kv_wall_ms"), -1.0)
    text_wall = _as_float(summary.get("text_bus_wall_ms"), -1.0)
    add(
        "board_kv_wall_ms",
        board_wall >= 0.0 and text_wall >= 0.0 and board_wall < text_wall,
        f"{board_wall:.2f} < {text_wall:.2f}",
    )

    dist = summary.get("reader_dist_ms_mean")
    dist_f = _as_float(dist, -1.0)
    add(
        "reader_dist_ms_mean",
        dist_f >= 0.0 and dist_f < float(lim["max_reader_dist_ms_mean"]),
        f"{dist_f:.4f} < {lim['max_reader_dist_ms_mean']}",
    )

    peak = summary.get("peak_vram_mib")
    peak_i = _as_int(peak, -1)
    add(
        "peak_vram_mib",
        peak_i >= 0 and peak_i <= int(lim["max_peak_vram_mib"]),
        f"{peak!r} <= {lim['max_peak_vram_mib']}",
    )
    return checks


def all_passed(checks: Iterable[dict[str, Any]]) -> bool:
    return all(bool(c.get("ok")) for c in checks)


def merge_results(
    board_kv: dict[str, Any],
    text_bus: dict[str, Any],
    peak_vram_mib: int | None = None,
    reader_dist_ms_mean: float | None = None,
    text_bus_append: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Flatten the two engine results into the summary the gates read."""
    peak = peak_vram_mib
    if peak is None:
        peak = board_kv.get("peak_vram_mib")

    dist = reader_dist_ms_mean
    if dist is None:
        dist = board_kv.get("reader_dist_ms_mean")

    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "mode": "board_kv_vs_text_bus",
        "n_workers": board_kv.get("n_workers"),
        "n_tasks": board_kv.get("n_tasks", text_bus.get("n_tasks")),
        "n_ctx": board_kv.get("n_ctx"),
        "n_ctx_opened": board_kv.get("n_ctx_opened"),
        "n_seq_max": board_kv.get("n_seq_max"),
        "kv_unified": board_kv.get("kv_unified"),
        "swa_full": board_kv.get("swa_full"),
        "type_k": board_kv.get("type_k"),
        "type_v": board_kv.get("type_v"),
        "board_seq": board_kv.get("board_seq", board_mod.SEQ_BOARD),
        "board_pos_start": board_kv.get("board_pos_start", board_mod.BOARD_POS_START),
        "board_pos_reserve": board_kv.get(
            "board_pos_reserve", board_mod.BOARD_POS_RESERVE
        ),
        "private_pos_start": board_kv.get(
            "private_pos_start", board_mod.PRIVATE_POS_START
        ),
        "board_posts": board_kv.get("board_posts"),
        "board_tokens_encoded": board_kv.get("board_tokens_encoded"),
        "board_kv_total_tokens_encoded": board_kv.get("total_tokens_encoded"),
        "text_bus_total_tokens_encoded": text_bus.get("total_tokens_encoded"),
        "reader_copies": board_kv.get("reader_copies"),
        "recurrent_saves": board_kv.get("recurrent_saves"),
        "recurrent_restores": board_kv.get("recurrent_restores"),
        "private_kv_invalidated_tokens": board_kv.get(
            "private_kv_invalidated_tokens", -1
        ),
        "board_kv_solve_rate": board_kv.get("solve_rate"),
        "text_bus_solve_rate": text_bus.get("solve_rate"),
        "board_kv_answers_correct": board_kv.get("answers_correct"),
        "board_kv_answers_total": board_kv.get("answers_total"),
        "text_bus_answers_correct": text_bus.get("answers_correct"),
        "text_bus_answers_total": text_bus.get("answers_total"),
        "board_kv_wall_ms": board_kv.get("wall_ms"),
        "text_bus_wall_ms": text_bus.get("wall_ms"),
        "reader_dist_ms_mean": dist,
        "reader_dist_ms_total": board_kv.get("reader_dist_ms_total"),
        "peak_vram_mib": peak,
        "board_kv": board_kv,
        "text_bus": text_bus,
    }
    if text_bus_append is not None:
        summary["text_bus_append_total_tokens_encoded"] = text_bus_append.get(
            "total_tokens_encoded"
        )
        summary["text_bus_append_solve_rate"] = text_bus_append.get("solve_rate")
        summary["text_bus_append_answers_correct"] = text_bus_append.get(
            "answers_correct"
        )
        summary["text_bus_append_answers_total"] = text_bus_append.get("answers_total")
        summary["text_bus_append_wall_ms"] = text_bus_append.get("wall_ms")
        summary["text_bus_append"] = text_bus_append
        summary["text_bus_bos_ablation_note"] = (
            "Earlier Phase-1 run_text_bus tokenized private dossiers with add_bos=true "
            "and placed them after board posts (mid-sequence BOS, no pos=0 BOS), yielding "
            "14/48 (29.2%). This run fixes run_text_bus (single BOS at pos=0, add_bos=false "
            "on private dossier) and adds text_bus_append (append-only after private dossier, "
            "0 private re-encoding)."
        )
    return summary


def render_summary_md(summary: dict[str, Any], checks: list[dict[str, Any]]) -> str:
    lines = [
        "# M4: Shared Lamport-DAG Board_KV",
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
        "## Board_KV (zero-copy)",
        "",
        f"- workers: {summary.get('n_workers')}, tasks: {summary.get('n_tasks')}, "
        f"board posts: {summary.get('board_posts')}",
        f"- context: {summary.get('n_ctx_opened')} (requested {summary.get('n_ctx')}), "
        f"n_seq_max {summary.get('n_seq_max')}, KV {summary.get('type_k')}/"
        f"{summary.get('type_v')}, swa_full={summary.get('swa_full')}",
        f"- board band: [{summary.get('board_pos_start')}, "
        f"{board_mod.BOARD_POS_END}) reserve {summary.get('board_pos_reserve')}; "
        f"private start {summary.get('private_pos_start')}",
        f"- board tokens encoded once: {summary.get('board_tokens_encoded')}; "
        f"total: {summary.get('board_kv_total_tokens_encoded')}",
        f"- reader copies: {summary.get('reader_copies')} "
        f"(recurrent saves {summary.get('recurrent_saves')}, "
        f"restores {summary.get('recurrent_restores')})",
        f"- private KV invalidated tokens: "
        f"{summary.get('private_kv_invalidated_tokens')}",
        f"- distribution mean: {summary.get('reader_dist_ms_mean')} ms",
        f"- solve rate: {summary.get('board_kv_solve_rate')} "
        f"({summary.get('board_kv_answers_correct')}/"
        f"{summary.get('board_kv_answers_total')})",
        f"- wall: {summary.get('board_kv_wall_ms')} ms",
        "",
        "## Text bus (prefix-reencode baseline, BOS-fixed)",
        "",
        f"- tokens encoded: {summary.get('text_bus_total_tokens_encoded')}",
        f"- solve rate: {summary.get('text_bus_solve_rate')} "
        f"({summary.get('text_bus_answers_correct')}/"
        f"{summary.get('text_bus_answers_total')})",
        f"- wall: {summary.get('text_bus_wall_ms')} ms",
        "",
    ]
    if summary.get("text_bus_append"):
        lines += [
            "## Text bus (append-only baseline, 0 private re-encoding)",
            "",
            f"- tokens encoded: {summary.get('text_bus_append_total_tokens_encoded')}",
            f"- solve rate: {summary.get('text_bus_append_solve_rate')} "
            f"({summary.get('text_bus_append_answers_correct')}/"
            f"{summary.get('text_bus_append_answers_total')})",
            f"- wall: {summary.get('text_bus_append_wall_ms')} ms",
            "",
        ]
    lines += [
        f"- peak VRAM: {summary.get('peak_vram_mib')} MiB",
        "",
    ]
    return "\n".join(lines)


def run_unit_checks() -> list[str]:
    """CPU-only self-checks used by ``--unit-only`` and the test suite."""
    failures: list[str] = []

    # Lamport clock: a post after observing a parent is strictly later.
    c = board_mod.BoardCoordinator(
        n_workers=4,
        channels={"pub": [1, 2, 3, 4], "secret": [1]},
    )
    for w in range(1, 5):
        c.subscribe(w, "pub")
    c.subscribe(1, "secret")
    p0 = c.post(1, "secret", "private hint", 8)
    p1 = c.post(1, "pub", "public after secret", 8, observes=[p0.post_id])
    if not p1.lamport > p0.lamport:
        failures.append("child Lamport stamp did not advance")

    # Leak rule: p1's encode_set includes the secret channel, so worker 2 may
    # not receive it even though it is subscribed to the public channel.
    ok, reason = c.check_delivery(p1, 2)
    if ok:
        failures.append("leak rule delivered a secret-conditioned post")
    elif reason not in {"leak", "causal:leak", "causal:acl"}:
        failures.append(f"unexpected leak reason {reason!r}")
    if not c.can_deliver(p1, 1):
        failures.append("author could not receive its own post")
    if c.can_deliver(p0, 2):
        failures.append("secret channel post reached an unauthorized reader")

    # Delivery order is causal and incremental.
    rep1 = c.deliver(1)
    rep2 = c.deliver(1)
    if rep1.delivered != [p0.post_id, p1.post_id]:
        failures.append(f"unexpected causal order {rep1.delivered!r}")
    if rep2.delivered:
        failures.append("delivery repeated already-delivered posts")
    if c.causal_order([p1.post_id, p0.post_id]) != [p0.post_id, p1.post_id]:
        failures.append("causal_order did not sort parents first")

    # Virtual bands are disjoint and stop before the reserve.
    band = board_mod.VirtualBand(start=0, end=64, reserve=16)
    a = band.allocate(10)
    b = band.allocate(20)
    if a != (0, 10) or b != (10, 30):
        failures.append(f"unexpected band allocations {a!r}, {b!r}")
    try:
        band.allocate(30)
        failures.append("band over-allocation did not raise")
    except board_mod.BandError:
        pass
    if board_mod.private_band(1, 100) != (
        board_mod.PRIVATE_POS_START,
        board_mod.PRIVATE_POS_START + 100,
    ):
        failures.append("unexpected private band")

    good = {
        "n_workers": 4,
        "private_kv_invalidated_tokens": 0,
        "board_kv_solve_rate": 1.0,
        "text_bus_solve_rate": 1.0,
        "board_kv_wall_ms": 1000.0,
        "text_bus_wall_ms": 4000.0,
        "reader_dist_ms_mean": 0.2,
        "peak_vram_mib": 20000,
    }
    if not all_passed(evaluate_summary(good)):
        failures.append("a passing M4 summary was rejected: " + json.dumps(good))

    broken = [
        ("n_workers", 3),
        ("private_kv_invalidated_tokens", 1),
        ("board_kv_solve_rate", 0.89),
        ("text_bus_solve_rate", 1.01),
        ("board_kv_wall_ms", 5000.0),
        ("reader_dist_ms_mean", 5.0),
        ("peak_vram_mib", 22324),
    ]
    for key, value in broken:
        bad = dict(good)
        bad[key] = value
        if all_passed(evaluate_summary(bad)):
            failures.append(f"gate for {key}={value!r} did not fail")

    if parse_output('log\n{"mode": "board_kv"}\n') != {"mode": "board_kv"}:
        failures.append("parse_output did not read a noisy JSON object")
    return failures


class VramPoller(threading.Thread):
    """Poll nvidia-smi while the engine owns the GPU."""

    def __init__(self, interval_s: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self.peak: int | None = None
        self.failures = 0
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                value = gpu_lock.vram_mib()
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                self.failures += 1
            else:
                if self.peak is None or value > self.peak:
                    self.peak = value
            self._stop_event.wait(self.interval_s)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=5.0)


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
    ap.add_argument("--board-kv-json", help="reuse an existing board_kv result")
    ap.add_argument("--text-bus-json", help="reuse an existing text_bus result")
    ap.add_argument(
        "--text-bus-append-json", help="reuse an existing text_bus_append result"
    )
    ap.add_argument(
        "--skip-text-bus-append", action="store_true", help="skip third append-only arm"
    )
    ap.add_argument("--peak-vram-mib", type=int, help="override sampled peak VRAM")
    ap.add_argument("--reader-dist-ms-mean", type=float, default=None)
    ap.add_argument("--n-workers", type=int, default=4)
    ap.add_argument("--tasks", type=int, default=12)
    ap.add_argument("--n-ctx", type=int, default=524288)
    ap.add_argument("--ctk", default="q4_0")
    ap.add_argument("--ctv", default="q4_0")
    ap.add_argument("--gen", type=int, default=56)
    args = ap.parse_args(argv)

    if args.unit_only:
        failures = run_unit_checks()
        for f in failures:
            print(f"FAIL: {f}")
        print(f"unit checks: {'PASS' if not failures else 'FAIL'}")
        return 0 if not failures else 1

    board_kv = _load_json(args.board_kv_json)
    text_bus = _load_json(args.text_bus_json)
    text_bus_append = _load_json(args.text_bus_append_json)
    need_append = (not args.skip_text_bus_append) and (text_bus_append is None)
    need_gpu = board_kv is None or text_bus is None or need_append

    exe = resolve_exe(args.exe)
    model = Path(args.model)
    if need_gpu and not exe.exists():
        print(f"FAIL: engine binary not found: {exe}", file=sys.stderr)
        return 2
    if need_gpu and not model.exists():
        print(f"FAIL: model not found: {model}", file=sys.stderr)
        return 2

    common = [
        "--n-workers",
        str(args.n_workers),
        "--tasks",
        str(args.tasks),
        "--n-ctx",
        str(args.n_ctx),
        "--ctk",
        args.ctk,
        "--ctv",
        args.ctv,
        "--gen",
        str(args.gen),
    ]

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
        if need_gpu:
            poller.start()
        try:
            if board_kv is None:
                board_kv = _run_engine(exe, model, "board_kv", common, args.timeout)
            if text_bus is None:
                text_bus = _run_engine(exe, model, "text_bus", common, args.timeout)
            if need_append:
                text_bus_append = _run_engine(
                    exe, model, "text_bus_append", common, args.timeout
                )
        finally:
            if poller.is_alive():
                poller.stop()

    if poller.failures:
        print(
            f"warning: {poller.failures} nvidia-smi samples failed; peak VRAM may be understated",
            file=sys.stderr,
        )
    peak = args.peak_vram_mib or poller.peak or board_kv.get("peak_vram_mib")
    for _d in (board_kv, text_bus, text_bus_append):
        if isinstance(_d, dict) and "model" in _d:
            _d["model"] = Path(str(_d["model"])).name
    summary = merge_results(
        board_kv,
        text_bus,
        peak_vram_mib=peak,
        reader_dist_ms_mean=args.reader_dist_ms_mean,
        text_bus_append=text_bus_append,
    )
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
    print(f"M4 BOARD_KV: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
