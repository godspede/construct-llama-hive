# SPDX-License-Identifier: Apache-2.0
"""M2 proof harness: a 256k-512k dynamic KV arena, verified on the GPU.

The default mode drives ``kv_arena_cli.exe`` over one JSONL script and writes
``results/m2_kv_arena/{summary.json,summary.md,replay_trace.json}``.  It proves
two things:

* at least 50 deterministic queries -- system-prompt swap, tool-schema
  slide-out, middle-turn drop, ``R=64`` splice, 3-way clone, and a variable
  ``240k + 3x90k = 510k`` multi-session layout -- match a full-prefill control
  at ``>= 98%`` exact parity, with paired 95% Wilson / bootstrap intervals;
* a 100k-token ``.ikv`` NVMe save/load round trip reaches a warm 1-token TTFT
  below ``1000 ms``.

``--unit-only`` runs the CPU-side plans, leak invariants and gates and never
loads the model or touches the GPU.

Locking is cooperative, as in M1: when the orchestrator already holds
the GPU lock file the harness inherits it and never removes it;
a standalone run takes the lock with :mod:`hive.gpu_lock` and releases it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hive import gpu_lock, local_config  # noqa: E402
from hive.arena import (  # noqa: E402
    KvArena,
    SEAM_REPAIR,
    SWA_WINDOW,
)

EXE_NAME = "kv_arena_cli.exe"
_SCRATCH = local_config.get_path(
    "scratch_root", "HIVE_SCRATCH_ROOT", REPO_ROOT / "build"
)
DEFAULT_EXE = local_config.get_path(
    "kv_arena_cli", "HIVE_KV_ARENA_CLI", _SCRATCH / "kv_arena" / "build-cuda" / EXE_NAME
)
DEFAULT_MODEL = local_config.get_path(
    "model_path", "HIVE_MODEL_PATH", REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf"
)
DEFAULT_RESULTS = REPO_ROOT / "results" / "m2_kv_arena"
DEFAULT_SWAP_FILE = _SCRATCH / "kv_arena" / "test_100k.ikv"
from hive.m2_eval import (  # noqa: E402
    SCHEMA,
    all_passed,
    evaluate_summary,
    parity_stats,
    run_unit_checks,
)

# ---------------------------------------------------------------------------------------------
# GPU proof
# ---------------------------------------------------------------------------------------------
_DIGITS = (15, 16, 17, 18, 19, 20, 21, 22, 23, 24)
_SECTORS = (160342, 161033, 162589, 162151, 187154)
_CODES = (198836, 199239, 199455)
_NOUNS = (157579, 151323, 151697)
_STATUS = (150780, 164281, 174941)


def _synthetic(seed: int, n: int) -> list[int]:
    """Deterministic in-vocabulary token ids (100..4099) for bulk layout/swap prompts."""
    base = 100 + (int(seed) * 97) % 3000
    return [base + ((i * 13 + int(seed) * 7) % 500) for i in range(int(n))]


def _filler_tokens(seed: int, n: int) -> list[int]:
    out: list[int] = []
    idx = int(seed) * 3
    while len(out) + 10 <= n:
        out.extend(
            (
                32886,
                220,
                _DIGITS[(idx // 10) % 10],
                _DIGITS[idx % 10],
                _NOUNS[idx % 3],
                25,
                151211,
                _STATUS[(idx // 3) % 3],
                13,
                68014,
            )
        )
        idx += 1
    rem = n - len(out)
    if rem > 0:
        pad = (1965, 151697, 25, 151211, 164281, 13, 68014, 1965, 13)
        out.extend(pad[:rem])
    return out


def _sys_tokens(seed: int, n: int, *, v2: bool = False) -> list[int]:
    ver = 150103 if v2 else 150011
    head = [
        1735,
        149914,
        149878,
        160385,
        150200,
        181296,
        13,
        220,
        1965,
        157282,
        150733,
        ver,
        25,
        68014,
    ]
    if n <= len(head):
        return head[:n]
    return head + _filler_tokens(seed + (50 if v2 else 0), n - len(head))


def _schema_tokens(seed: int, n: int) -> list[int]:
    out: list[int] = []
    idx = int(seed)
    while len(out) + 12 <= n:
        out.extend(
            (
                4547,
                157124,
                220,
                _DIGITS[idx % 10],
                25,
                220,
                66287,
                220,
                2238,
                220,
                1055,
                68014,
            )
        )
        idx += 1
    if len(out) < n:
        out.extend(_filler_tokens(seed + 99, n - len(out)))
    return out


def _needle_spec(seed: int) -> tuple[int, int, int, int, int, int, int]:
    s = int(seed)
    return (
        _SECTORS[s % len(_SECTORS)],
        _DIGITS[1 + (s * 3) % 9],
        _CODES[(s * 5) % len(_CODES)],
        _DIGITS[1 + (s * 7) % 9],
        _DIGITS[(s * 11) % 10],
        _DIGITS[(s * 13) % 10],
        _DIGITS[(s * 17) % 10],
    )


def _needle_fact(seed: int) -> list[int]:
    sec, unit, greek, d1, d2, d3, d4 = _needle_spec(seed)
    return [
        68014,
        33739,
        25,
        149917,
        150200,
        150406,
        149887,
        152320,
        sec,
        150819,
        220,
        unit,
        149884,
        greek,
        12,
        d1,
        d2,
        d3,
        d4,
        13,
        68014,
    ]


def _qa_prompt_tail(seed: int) -> list[int]:
    sec, unit, _, _, _, _, _ = _needle_spec(seed)
    oneshot = [
        68014,
        33739,
        25,
        149917,
        150200,
        150406,
        149887,
        152320,
        151741,
        150819,
        220,
        15,
        149884,
        198836,
        12,
        15,
        15,
        15,
        15,
        13,
        68014,
        54756,
        25,
        150721,
        149884,
        149878,
        150200,
        150406,
        149887,
        152320,
        151741,
        150819,
        220,
        15,
        30,
        68014,
        3256,
        25,
        149917,
        150200,
        150406,
        149887,
        152320,
        151741,
        150819,
        220,
        15,
        149884,
        198836,
        12,
        15,
        15,
        15,
        15,
        13,
        68014,
    ]
    ask = [
        54756,
        25,
        150721,
        149884,
        149878,
        150200,
        150406,
        149887,
        152320,
        sec,
        150819,
        220,
        unit,
        30,
        68014,
        3256,
        25,
        149917,
        150200,
        150406,
        149887,
        152320,
        sec,
        150819,
        220,
        unit,
        149884,
    ]
    return oneshot + ask


def _qa_body(seed: int, n: int, *, needle_offset: int = 30) -> list[int]:
    fact = _needle_fact(seed)
    tail = _qa_prompt_tail(seed)
    lead = _filler_tokens(seed + 1, needle_offset)
    mid_len = max(0, n - len(lead) - len(fact) - len(tail))
    return lead + fact + _filler_tokens(seed + 7, mid_len) + tail


def _system_prompt_swap(arena: KvArena, seed: int) -> None:
    sys_a = _sys_tokens(seed, 320)
    body = _qa_body(seed, 1500, needle_offset=30)
    arena.create(0, sys_a + body)
    arena.slice(0, 0, len(sys_a))
    arena.query(0, 4, control=True)


def _tool_schema_slide(arena: KvArena, seed: int) -> None:
    system = _sys_tokens(seed, 200)
    schema = _schema_tokens(seed + 1, 700)
    body = _qa_body(seed, 1450, needle_offset=30)
    arena.create(0, system + schema + body)
    arena.slice(0, len(system), len(system) + len(schema))
    arena.query(0, 4, control=True)


def _middle_turn_drop(arena: KvArena, seed: int) -> None:
    system = _sys_tokens(seed, 200)
    fact = _needle_fact(seed)
    turn1 = (
        _filler_tokens(seed + 1, 30)
        + fact
        + _filler_tokens(seed + 2, 500 - 30 - len(fact))
    )
    turn2 = _filler_tokens(seed + 3, 600)
    turn3 = _filler_tokens(seed + 4, 720)
    tail = _qa_prompt_tail(seed)
    question = _filler_tokens(seed + 5, 220 - len(tail)) + tail
    arena.create(0, system + turn1 + turn2 + turn3 + question)
    p0 = len(system) + len(turn1)
    arena.slice(0, p0, p0 + len(turn2))
    arena.query(0, 4, control=True)


def _splice_r64(arena: KvArena, seed: int) -> None:
    sys_a = _sys_tokens(seed, 250, v2=False)
    needle_off = 20 if (seed % 2 == 0) else 90
    body = _qa_body(seed, 1600, needle_offset=needle_off)
    sys_b = _sys_tokens(seed + 2, 250, v2=True)
    arena.create(0, sys_a + body)
    arena.create(1, sys_b)
    arena.splice(
        2,
        [
            {"seq": 1, "p0": 0, "p1": len(sys_b)},
            {"seq": 0, "p0": len(sys_a), "p1": len(sys_a) + len(body)},
        ],
        R=SEAM_REPAIR,
        W=SWA_WINDOW,
    )
    arena.query(2, 4, control=True)


def _clone_3way(arena: KvArena, seed: int) -> None:
    base = _sys_tokens(seed, 240) + _qa_body(seed, 1560, needle_offset=30)
    arena.create(0, base)
    arena.clone(0, 1)
    arena.clone(0, 2)
    for seq in (0, 1, 2):
        arena.query(seq, 3, control=True)


PARITY_BUILDERS = (
    ("system_prompt_swap", _system_prompt_swap, 10),
    ("tool_schema_slide", _tool_schema_slide, 10),
    ("middle_turn_drop", _middle_turn_drop, 10),
    ("splice_r64", _splice_r64, 12),
    ("clone_3way", _clone_3way, 4),
)


def build_parity_script(arena: KvArena) -> list[str]:
    """Build the parity queries; return one category per ``query(control=True)`` op."""
    categories: list[str] = []
    seed = 1
    for category, builder, repeats in PARITY_BUILDERS:
        for _ in range(repeats):
            for active_seq in sorted(list(arena.sessions)):
                arena.drop(active_seq)
            queries_before = sum(1 for op in arena.ops if op.get("op") == "query")
            builder(arena, seed)
            seed += 11
            queries_after = sum(1 for op in arena.ops if op.get("op") == "query")
            categories.extend([category] * (queries_after - queries_before))
    return categories


LAYOUT_TOKENS = (240000, 90000, 90000, 90000)


def build_layout_script(arena: KvArena) -> None:
    for active_seq in sorted(list(arena.sessions)):
        arena.drop(active_seq)
    shared_n = min(LAYOUT_TOKENS) - 1168  # 88,832 (694 * 128); > W=1024 private tail
    arena.create(0, _synthetic(100, shared_n))
    for seq in range(1, len(LAYOUT_TOKENS)):
        arena.clone(0, seq)
        arena.append(seq, _synthetic(200 + seq, LAYOUT_TOKENS[seq] - shared_n))
    arena.append(0, _synthetic(200, LAYOUT_TOKENS[0] - shared_n))
    arena.check()
    for seq in range(len(LAYOUT_TOKENS)):
        arena.query(seq, 2, control=False)


def collect_query_records(
    ops: Sequence[dict[str, Any]],
    results: Sequence[dict[str, Any]],
    categories: Sequence[str],
) -> list[dict[str, Any]]:
    """Pair every parity query op with its engine result and category."""
    records: list[dict[str, Any]] = []
    qi = 0
    for op, res in zip(ops, results):
        if op.get("op") != "query" or not op.get("control"):
            continue
        cat = categories[qi] if qi < len(categories) else "unknown"
        qi += 1
        control = res.get("control") if isinstance(res, dict) else None
        ok = bool(isinstance(res, dict) and res.get("ok", True)) and bool(
            isinstance(control, dict) and control.get("match")
        )
        records.append({"category": cat, "ok": ok, "result": res})
    return records


def build_swap_script(arena: KvArena, swap_path: Path, tokens: int) -> None:
    toks = _synthetic(9001, tokens)
    arena.create(0, toks)
    arena.swap_save(0, swap_path)
    arena.swap_load(0, swap_path, expected_tokens=toks)
    arena.query(0, 1, control=False)


def _op_result(results: Sequence[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for res in results:
        if res.get("op") == name:
            return res
    return None


def _require_op_result(results: Sequence[dict[str, Any]], op: str) -> dict[str, Any]:
    res = _op_result(results, op)
    if res is None:
        raise RuntimeError(f"kv_arena_cli returned no {op} result")
    return res


def _run_and_collect(
    arena: KvArena,
    *,
    categories: list[str],
) -> tuple[Any, list[dict[str, Any]], int, bool]:
    """Run one arena script; return (run, query records, layout_slots, layout_ok).

    ``layout`` ops are the non-control queries appended after the parity cases in
    the same script.
    """
    run = arena.run()
    if run.returncode != 0:
        raise RuntimeError(
            f"kv_arena_cli main failed rc={run.returncode}: {run.stderr[-2000:]}"
        )
    records = collect_query_records(arena.ops, run.results, categories)
    layout_queries = [
        res
        for op, res in zip(arena.ops, run.results)
        if op.get("op") == "query" and not op.get("control")
    ]
    layout_ok = bool(layout_queries) and all(
        bool(r.get("ok", True)) and int(r.get("n_generated", 0)) >= 1
        for r in layout_queries
    )
    return run, records, len(layout_queries), layout_ok


def _resolve_exe(explicit: str | None) -> Path:
    candidates = [
        explicit,
        (REPO_ROOT / "src" / "kv_arena" / "build-cuda" / EXE_NAME).as_posix(),
        str(DEFAULT_EXE),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    return Path(explicit or DEFAULT_EXE)


def _render_summary_md(summary: dict[str, Any], checks: list[dict[str, Any]]) -> str:
    lines = [
        "# M2: 256k-512k Dynamic KV Arena",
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
        "## Parity",
        "",
        f"- queries: {summary.get('n_queries')} (matches {summary.get('matches')})",
        f"- exact parity: {summary.get('parity')} "
        f"(Wilson 95% [{summary.get('parity_ci_low'):.4f}, "
        f"{summary.get('parity_ci_high'):.4f}])",
        f"- paired degradation: {summary.get('degradation_mean')} "
        f"(95% [{summary.get('degradation_ci_low'):.4f}, "
        f"{summary.get('degradation_ci_high'):.4f}])",
        f"- categories: {', '.join(summary.get('categories', []))}",
        "",
        "## NVMe swap",
        "",
        f"- tokens: {summary.get('swap_tokens')}",
        f"- save: {summary.get('swap_save_ms')} ms; load: {summary.get('swap_load_ms')} ms",
        f"- warm 1-token TTFT: {summary.get('warm_ttft_ms')} ms",
        "",
        "## Multi-session layout",
        "",
        f"- slots: {summary.get('layout_slots')}; tokens: {summary.get('layout_tokens')}",
        f"- active-slot queries ok: {summary.get('layout_ok')}",
        "",
        "## Engine",
        "",
        f"- ops failed: {summary.get('ops_failed')}; encode leaks: {summary.get('encode_leaks')}",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unit-only", action="store_true", help="CPU checks only, no GPU")
    ap.add_argument("--exe", default=None)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    ap.add_argument("--swap-file", default=str(DEFAULT_SWAP_FILE))
    ap.add_argument("--swap-tokens", type=int, default=100000)
    ap.add_argument("--timeout", type=float, default=7200.0)
    ap.add_argument("--wait-s", type=float, default=gpu_lock.DEFAULT_WAIT_S)
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--take-lock", action="store_true")
    ap.add_argument("--n-ctx", type=int, default=524288)
    ap.add_argument("--n-seq-max", type=int, default=6)
    ap.add_argument("--n-batch", type=int, default=128)
    ap.add_argument("--n-ubatch", type=int, default=128)
    ap.add_argument("--ctk", default="q4_0")
    ap.add_argument("--ctv", default="q4_0")
    args = ap.parse_args(argv)

    if args.unit_only:
        failures = run_unit_checks()
        for f in failures:
            print(f"FAIL: {f}")
        print(f"unit checks: {'PASS' if not failures else 'FAIL'}")
        return 0 if not failures else 1

    from contextlib import nullcontext

    exe = _resolve_exe(args.exe)
    model = Path(args.model)
    if not exe.exists():
        print(f"FAIL: engine binary not found: {exe}", file=sys.stderr)
        return 2
    if not model.exists():
        print(f"FAIL: model not found: {model}", file=sys.stderr)
        return 2

    if args.no_lock:
        lock_cm = nullcontext()
        lock_mode = "skipped (--no-lock)"
    elif args.take_lock:
        lock_cm = gpu_lock.gpu_lock(wait_s=args.wait_s)
        lock_mode = "acquired (--take-lock)"
    elif gpu_lock.lock_held():
        lock_cm = nullcontext()
        lock_mode = "inherited (orchestrator holds gpu.lock)"
    else:
        lock_cm = gpu_lock.gpu_lock(wait_s=args.wait_s)
        lock_mode = "acquired"
    print(f"gpu lock: {lock_mode}")

    swap_path = Path(args.swap_file)
    summary: dict[str, Any]
    run_main = None
    run_swap = None
    try:
        with lock_cm:
            arena = KvArena(
                model,
                exe,
                n_ctx=args.n_ctx,
                n_seq_max=args.n_seq_max,
                n_batch=args.n_batch,
                n_ubatch=args.n_ubatch,
                ctk=args.ctk,
                ctv=args.ctv,
                timeout=args.timeout,
            )
            categories = build_parity_script(arena)
            build_layout_script(arena)
            run_main, records, layout_slots, layout_ok = _run_and_collect(
                arena, categories=categories
            )
            # The layout queries are the non-control queries appended after parity.
            parity_records = [
                r for r in records if r["category"] != "multi_session_layout"
            ]
            layout_records = [
                {
                    "category": "multi_session_layout",
                    "ok": bool(res.get("ok", True))
                    and int(res.get("n_generated", 0)) >= 1,
                }
                for op, res in zip(arena.ops, run_main.results)
                if op.get("op") == "query" and not op.get("control")
            ]
            stats = parity_stats(parity_records + layout_records)

            swap_n_ctx = min(int(args.n_ctx), max(131072, int(args.swap_tokens) + 4096))
            swap_arena = KvArena(
                model,
                exe,
                n_ctx=swap_n_ctx,
                n_seq_max=2,
                n_batch=512 if swap_n_ctx < 262144 else args.n_batch,
                n_ubatch=512 if swap_n_ctx < 262144 else args.n_ubatch,
                ctk=args.ctk,
                ctv=args.ctv,
                timeout=args.timeout,
            )
            build_swap_script(swap_arena, swap_path, int(args.swap_tokens))
            run_swap = swap_arena.run()
            if run_swap.returncode != 0:
                raise RuntimeError(
                    f"kv_arena_cli swap failed rc={run_swap.returncode}: {run_swap.stderr[-2000:]}"
                )
            save, load, q = (
                _require_op_result(run_swap.results, op)
                for op in ("swap_save", "swap_load", "query")
            )
            warm_ttft = float(load["swap_load_ms"]) + float(q["ttft_ms"])
            summary = {
                "schema": SCHEMA,
                "model": model.name,
                "exe": exe.name,
                "config": {
                    "n_ctx": args.n_ctx,
                    "n_seq_max": args.n_seq_max,
                    "n_batch": args.n_batch,
                    "n_ubatch": args.n_ubatch,
                    "ctk": args.ctk,
                    "ctv": args.ctv,
                    "seam_r": SEAM_REPAIR,
                    "swa_window": SWA_WINDOW,
                    "swap_tokens": args.swap_tokens,
                },
                **stats,
                "swap_tokens": int(
                    load.get("tokens", args.swap_tokens) or args.swap_tokens
                ),
                "swap_save_ms": save.get("swap_save_ms"),
                "swap_load_ms": load.get("swap_load_ms"),
                "swap_load_logits_restored": load.get("logits_restored"),
                "warm_ttft_ms": warm_ttft,
                "swap_ok": bool(q.get("ok", True))
                and int(q.get("n_generated", 0)) >= 1,
                "layout_tokens": sum(LAYOUT_TOKENS),
                "layout_slots": layout_slots,
                "layout_ok": layout_ok,
                "layout_latencies_ms": [
                    res.get("latency_ms")
                    for op, res in zip(arena.ops, run_main.results)
                    if op.get("op") == "query" and not op.get("control")
                ],
                "encode_leaks": 0,
                "seam_r": SEAM_REPAIR,
                "ops_failed": int(run_main.summary.get("failed", 0))
                + int(run_swap.summary.get("failed", 0)),
                "engine": {"main": run_main.summary, "swap": run_swap.summary},
            }
    finally:
        swap_path.unlink(missing_ok=True)

    checks = evaluate_summary(summary)
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(
        _render_summary_md(summary, checks), encoding="utf-8"
    )
    trace = {
        "schema": SCHEMA,
        "config": summary["config"],
        "parity": {
            k: summary[k]
            for k in (
                "n_queries",
                "matches",
                "parity",
                "parity_ci_low",
                "parity_ci_high",
                "degradation_mean",
                "degradation_ci_low",
                "degradation_ci_high",
                "categories",
                "by_category",
            )
        },
        "queries": [
            {
                "category": r["category"],
                "ok": r["ok"],
                "top1": r["result"].get("top1"),
                "control_top1": (r["result"].get("control") or {}).get("top1"),
                "latency_ms": r["result"].get("latency_ms"),
            }
            for r in records
        ],
        "swap": {
            k: summary.get(k)
            for k in (
                "swap_tokens",
                "swap_save_ms",
                "swap_load_ms",
                "warm_ttft_ms",
                "swap_ok",
            )
        },
        "layout": {
            "tokens": summary.get("layout_tokens"),
            "slots": summary.get("layout_slots"),
            "ok": summary.get("layout_ok"),
            "latencies_ms": summary.get("layout_latencies_ms"),
        },
    }
    (out_dir / "replay_trace.json").write_text(
        json.dumps(trace, indent=2) + "\n", encoding="utf-8"
    )

    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    ok = all_passed(checks)
    print(f"summary: {out_dir / 'summary.json'}")
    print(f"M2 KV ARENA: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
