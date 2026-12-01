r"""High-concurrency CoT + Multi-Hop + Early-Exit Loop Evaluation Harness for Inkling 2 Mini.

Programmatic, zero-LLM-judge benchmark suite targeting the regimes where multi-pass looping
matters most (multi-hop graph BFS, long-context needle pointer chains, and full-CoT GSM8K),
plus a free-running two-stage thinking-budget early-exit frontier sweep.

Usage:
  python relay/cot_loop_eval.py --mode eval --arms stock3,tml_b100_p4,gain075_p4
  python relay/cot_loop_eval.py --mode early-exit --arms stock3,tml_b100_p4 --budgets 64,128,256,512,2048
  python relay/cot_loop_eval.py --mode summarize --out <scratch-root>\relay\cot_loop_eval
"""

from __future__ import annotations
import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402
from cot_config import (  # noqa: E402
    DEFAULT_CHAT_TEMPLATE,
    DEFAULT_EARLY_EXIT_ANSWER_TOKENS,
    DEFAULT_EARLY_EXIT_BUDGETS,
    DEFAULT_EARLY_EXIT_SUITES,
    DEFAULT_EVAL_SUITES,
    DEFAULT_MODEL,
    DEFAULT_OUT,
    DEFAULT_VRAM_CAP_MIB,
    INKLING_DELIMITERS,
    grade_numeric,
    parse_inkling_delimiters,
    render_inkling_prompt,
    render_inkling_prompt_fallback,
)
from cot_suites import (  # noqa: E402
    build_suites,
    estimate_tokens,
    generate_graph_bfs_suite,
    generate_needle_chain_suite,
    load_gsm8k_suite,
)
from cot_server import (  # noqa: E402
    DEFAULT_CTX,
    DEFAULT_EXE,
    DEFAULT_HOST,
    DEFAULT_MAX_TOKENS,
    DEFAULT_NP,
    DEFAULT_PORT,
    DEFAULT_UB,
    GPU_LOCK_PATH,
    ManagedServer,
    acquire_gpu_lock,
    avail_ram_mib,
    build_server_cmd,
    build_server_env,
    post_chat_completion,
    post_raw_completion,
    release_gpu_lock,
    resolve_server_exe,
)
from cot_summary import ARMS, read_jsonl, summarize_early_exit, summarize_eval  # noqa: E402

__all__ = [
    "ARMS",
    "DEFAULT_CHAT_TEMPLATE",
    "DEFAULT_CTX",
    "DEFAULT_EARLY_EXIT_ANSWER_TOKENS",
    "DEFAULT_EARLY_EXIT_BUDGETS",
    "DEFAULT_EARLY_EXIT_SUITES",
    "DEFAULT_EVAL_SUITES",
    "DEFAULT_EXE",
    "DEFAULT_HOST",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MODEL",
    "DEFAULT_NP",
    "DEFAULT_OUT",
    "DEFAULT_PORT",
    "DEFAULT_UB",
    "DEFAULT_VRAM_CAP_MIB",
    "GPU_LOCK_PATH",
    "INKLING_DELIMITERS",
    "ManagedServer",
    "acquire_gpu_lock",
    "avail_ram_mib",
    "build_server_cmd",
    "build_server_env",
    "build_suites",
    "estimate_tokens",
    "generate_graph_bfs_suite",
    "generate_needle_chain_suite",
    "grade_numeric",
    "load_gsm8k_suite",
    "parse_inkling_delimiters",
    "post_chat_completion",
    "post_raw_completion",
    "read_jsonl",
    "release_gpu_lock",
    "render_inkling_prompt",
    "render_inkling_prompt_fallback",
    "resolve_server_exe",
    "summarize_early_exit",
    "summarize_eval",
    "main",
]

# ---------------------------------------------------------------------------
# Eval mode
# ---------------------------------------------------------------------------


def _estimate_split_tokens(
    reasoning_text: str,
    content_text: str,
    completion_tokens: int,
    usage: dict[str, Any],
) -> tuple[int, int]:
    """Return (reasoning_tokens, content_tokens) using server usage if available, else char-weighted."""
    if "reasoning_tokens" in usage and usage["reasoning_tokens"] is not None:
        r_tok = int(usage["reasoning_tokens"])
        c_tok = max(0, completion_tokens - r_tok)
        return r_tok, c_tok
    r_len = len(reasoning_text)
    c_len = len(content_text)
    tot_len = r_len + c_len
    if completion_tokens <= 0:
        return (
            estimate_tokens(reasoning_text) if r_len else 0,
            estimate_tokens(content_text) if c_len else 0,
        )
    if tot_len == 0:
        return 0, completion_tokens
    r_tok = int(round(completion_tokens * (r_len / tot_len)))
    c_tok = max(0, completion_tokens - r_tok)
    return r_tok, c_tok


def eval_single_item(
    base_url: str,
    item: dict[str, Any],
    *,
    max_tokens: int,
    timeout: float | None = 600.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    resp = post_chat_completion(
        base_url,
        item["messages"],
        max_tokens=min(int(item.get("max_tokens", max_tokens)), max_tokens),
        temperature=0.0,
        seed=1,
        timeout=timeout,
    )
    elapsed_s = round(time.perf_counter() - t0, 3)

    choice = resp["choices"][0]
    msg = choice.get("message") or {}
    content_text = msg.get("content") or ""
    reasoning_text = msg.get("reasoning_content") or ""
    finish_reason = choice.get("finish_reason") or ""
    usage = resp.get("usage") or {}
    completion_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)

    reasoning_tokens, content_tokens = _estimate_split_tokens(
        reasoning_text, content_text, completion_tokens, usage
    )
    pred, correct = grade_numeric(
        content_text,
        item["gold"],
        exact_int=bool(item.get("exact_int", False)),
    )

    return {
        "id": item["id"],
        "suite": item["suite"],
        "gold": item["gold"],
        "pred": pred,
        "correct": bool(correct),
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "reasoning_tokens": reasoning_tokens,
        "content_tokens": content_tokens,
        "truncated": bool(finish_reason == "length"),
        "finish_reason": finish_reason,
        "elapsed_s": elapsed_s,
        "reasoning_text": reasoning_text[:400],
        "content_text": content_text,
    }


def run_eval_arm(
    arm: str,
    items: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    os.makedirs(args.out, exist_ok=True)
    jsonl_path = os.path.join(args.out, f"{arm}.jsonl")
    meta_path = os.path.join(args.out, f"{arm}.meta.json")

    if args.force and os.path.exists(jsonl_path):
        os.remove(jsonl_path)

    existing = read_jsonl(jsonl_path)
    done_ids = {str(r["id"]) for r in existing}
    todo = [it for it in items if str(it["id"]) not in done_ids]

    if not todo:
        print(
            f"[eval:{arm}] all {len(items)} items already completed, skipping",
            flush=True,
        )
        return {"arm": arm, "ran": 0, "skipped": len(done_ids), "wall_s": 0.0}

    print(
        f"[eval:{arm}] running {len(todo)} items ({len(done_ids)} resumed) with np={args.np}",
        flush=True,
    )

    locked = False
    srv: ManagedServer | None = None
    base_url = args.url or f"http://{args.host}:{args.port}"
    write_lock = threading.Lock()
    wall_t0 = time.perf_counter()

    try:
        if not args.no_server:
            if args.gpu_lock:
                if not acquire_gpu_lock():
                    raise RuntimeError(f"[{arm}] timed out waiting for {GPU_LOCK_PATH}")
                locked = True
            exe = resolve_server_exe(args.exe)
            srv = ManagedServer(
                arm,
                exe=exe,
                model=args.model,
                host=args.host,
                port=args.port,
                ctx_size=args.ctx_size,
                np_slots=args.np,
                ub=args.ub,
                log_dir=os.path.join(args.out, "logs"),
                vram_cap_mib=args.vram_cap_mib,
            )
            base_url = srv.url

        completed_now = 0
        with ThreadPoolExecutor(max_workers=max(1, args.np)) as pool:
            futures = {
                pool.submit(
                    eval_single_item,
                    base_url,
                    it,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                ): it
                for it in todo
            }
            for fut in as_completed(futures):
                if srv and srv.monitor.exceeded.is_set():
                    raise RuntimeError(
                        f"[{arm}] VRAM exceeded cap {args.vram_cap_mib} MiB "
                        f"(peak {srv.monitor.peak_mib} MiB)"
                    )
                rec = fut.result()
                with write_lock:
                    with open(jsonl_path, "a", encoding="utf-8", newline="\n") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    completed_now += 1
                    if completed_now % 10 == 0 or completed_now == len(todo):
                        elapsed = time.perf_counter() - wall_t0
                        print(
                            f"[eval:{arm}] {completed_now}/{len(todo)} done ({elapsed:.1f}s)",
                            flush=True,
                        )
    finally:
        if srv is not None:
            srv.stop()
        if locked:
            release_gpu_lock()

    wall_s = round(time.perf_counter() - wall_t0, 3)
    prev_wall = 0.0
    if not args.force and os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as fh:
                prev_wall = float(json.load(fh).get("wall_s", 0.0))
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"unreadable meta {meta_path} ({exc}); wall_s would be understated. "
                "Fix or delete it, or rerun with --force"
            ) from exc
    meta = {
        "arm": arm,
        "env": ARMS.get(arm, {}),
        "np": args.np,
        "wall_s": round(prev_wall + wall_s, 3),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(meta_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")

    return {"arm": arm, "ran": len(todo), "skipped": len(done_ids), "wall_s": wall_s}


# ---------------------------------------------------------------------------
# Early-exit mode (two-stage thinking budget sweep)
# ---------------------------------------------------------------------------


def eval_early_exit_item(
    base_url: str,
    item: dict[str, Any],
    budget: int,
    delimiters: dict[str, str],
    *,
    answer_tokens: int = DEFAULT_EARLY_EXIT_ANSWER_TOKENS,
    template_path: str = DEFAULT_CHAT_TEMPLATE,
    timeout: float | None = 600.0,
) -> dict[str, Any]:
    """Run two-stage thinking-budget generation via /completion using exact Inkling delimiters."""
    base_prompt = render_inkling_prompt(
        item["messages"],
        reasoning_effort=0.9,
        template_path=template_path,
    )
    think_open = delimiters["think_open"]
    think_close = delimiters["think_close"]
    content_open = delimiters["content_open"]
    think_to_content = delimiters["think_to_content"]
    end_message = delimiters["end_message"]
    end_sampling = delimiters["end_sampling"]

    t0 = time.perf_counter()

    stage1_prompt = base_prompt + think_open
    r1 = post_raw_completion(
        base_url,
        stage1_prompt,
        n_predict=budget,
        stop=[think_close, content_open, end_sampling],
        temperature=0.0,
        seed=1,
        cache_prompt=True,
        timeout=timeout,
    )
    thought_text = r1.get("content") or ""
    thought_text = thought_text.removesuffix(think_close)

    thought_tokens = int(
        r1.get("tokens_predicted")
        or (r1.get("timings") or {}).get("predicted_n")
        or estimate_tokens(thought_text)
    )
    stopped_limit = bool(r1.get("stopped_limit"))
    stopped_word = r1.get("stopping_word") or ""
    thought_finished_naturally = bool(
        (
            r1.get("stopped_eos")
            or r1.get("stopped_word")
            or stopped_word in (think_close, content_open, end_sampling)
        )
        and not stopped_limit
    )

    stage2_prompt = base_prompt + think_open + thought_text + think_to_content
    r2 = post_raw_completion(
        base_url,
        stage2_prompt,
        n_predict=answer_tokens,
        stop=[end_message, end_sampling],
        temperature=0.0,
        seed=1,
        cache_prompt=True,
        timeout=timeout,
    )
    content_text = (r2.get("content") or "").strip()
    answer_pred_tokens = int(
        r2.get("tokens_predicted")
        or (r2.get("timings") or {}).get("predicted_n")
        or estimate_tokens(content_text)
    )
    elapsed_s = round(time.perf_counter() - t0, 3)

    pred, correct = grade_numeric(
        content_text,
        item["gold"],
        exact_int=bool(item.get("exact_int", False)),
    )

    return {
        "id": item["id"],
        "suite": item["suite"],
        "budget": int(budget),
        "gold": item["gold"],
        "pred": pred,
        "correct": bool(correct),
        "thought_tokens": thought_tokens,
        "thought_finished_naturally": thought_finished_naturally,
        "answer_tokens": answer_pred_tokens,
        "completion_tokens": thought_tokens + answer_pred_tokens,
        "truncated": bool(r2.get("stopped_limit")),
        "elapsed_s": elapsed_s,
        "reasoning_text": thought_text[:400],
        "content_text": content_text,
    }


def run_early_exit_arm(
    arm: str,
    items: list[dict[str, Any]],
    budgets: list[int],
    args: argparse.Namespace,
) -> dict[str, Any]:
    os.makedirs(args.out, exist_ok=True)
    delimiters = parse_inkling_delimiters(args.chat_template)

    pending_by_budget: dict[int, tuple[str, list[dict[str, Any]]]] = {}
    total_todo = 0
    for b in budgets:
        path = os.path.join(args.out, f"early_exit_{arm}_B{b}.jsonl")
        if args.force and os.path.exists(path):
            os.remove(path)
        done_ids = {str(r["id"]) for r in read_jsonl(path)}
        todo = [it for it in items if str(it["id"]) not in done_ids]
        pending_by_budget[b] = (path, todo)
        total_todo += len(todo)

    if total_todo == 0:
        print(f"[early-exit:{arm}] all budgets complete, skipping", flush=True)
        return {"arm": arm, "ran": 0}

    locked = False
    srv: ManagedServer | None = None
    base_url = args.url or f"http://{args.host}:{args.port}"
    wall_t0 = time.perf_counter()

    try:
        if not args.no_server:
            if args.gpu_lock:
                if not acquire_gpu_lock():
                    raise RuntimeError(f"[{arm}] timed out waiting for {GPU_LOCK_PATH}")
                locked = True
            exe = resolve_server_exe(args.exe)
            srv = ManagedServer(
                arm,
                exe=exe,
                model=args.model,
                host=args.host,
                port=args.port,
                ctx_size=args.ctx_size,
                np_slots=args.np,
                ub=args.ub,
                log_dir=os.path.join(args.out, "logs"),
                vram_cap_mib=args.vram_cap_mib,
            )
            base_url = srv.url

        for b in budgets:
            path, todo = pending_by_budget[b]
            if not todo:
                continue
            print(
                f"[early-exit:{arm}] budget B={b}: running {len(todo)} items with np={args.np}",
                flush=True,
            )
            write_lock = threading.Lock()
            with ThreadPoolExecutor(max_workers=max(1, args.np)) as pool:
                futures = {
                    pool.submit(
                        eval_early_exit_item,
                        base_url,
                        it,
                        b,
                        delimiters,
                        answer_tokens=args.early_exit_answer_tokens,
                        template_path=args.chat_template,
                        timeout=args.timeout,
                    ): it
                    for it in todo
                }
                for fut in as_completed(futures):
                    if srv and srv.monitor.exceeded.is_set():
                        raise RuntimeError(
                            f"[{arm}] VRAM exceeded cap {args.vram_cap_mib} MiB"
                        )
                    rec = fut.result()
                    with write_lock:
                        with open(path, "a", encoding="utf-8", newline="\n") as fh:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        if srv is not None:
            srv.stop()
        if locked:
            release_gpu_lock()

    return {
        "arm": arm,
        "ran": total_todo,
        "wall_s": round(time.perf_counter() - wall_t0, 3),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--mode", choices=("eval", "early-exit", "summarize"), default="eval"
    )
    ap.add_argument(
        "--arms", default=None, help=f"Comma list of arms: {','.join(ARMS.keys())}"
    )
    ap.add_argument(
        "--suites", default=None, help="Comma list from gsm8k,graph_bfs,needle_chain."
    )
    ap.add_argument(
        "--budgets", default=",".join(str(b) for b in DEFAULT_EARLY_EXIT_BUDGETS)
    )
    ap.add_argument(
        "--early-exit-answer-tokens", type=int, default=DEFAULT_EARLY_EXIT_ANSWER_TOKENS
    )
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--panel-path", default=None)
    ap.add_argument("--chat-template", default=DEFAULT_CHAT_TEMPLATE)
    ap.add_argument("--exe", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--ctx-size", type=int, default=DEFAULT_CTX)
    ap.add_argument("--np", type=int, default=DEFAULT_NP)
    ap.add_argument("--ub", type=int, default=DEFAULT_UB)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--vram-cap-mib", type=int, default=DEFAULT_VRAM_CAP_MIB)
    ap.add_argument("--gpu-lock", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--no-server", action="store_true")
    ap.add_argument("--url", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.mode == "summarize":
        req_arms = (
            [a.strip() for a in args.arms.split(",") if a.strip()]
            if args.arms
            else None
        )
        summarize_eval(args.out, arms=req_arms)
        summarize_early_exit(args.out, arms=req_arms)
        return 0

    arm_list = (
        [a.strip() for a in args.arms.split(",") if a.strip()]
        if args.arms
        else ["stock3"]
    )
    for arm in arm_list:
        if arm not in ARMS:
            raise SystemExit(
                f"Unknown arm {arm!r}. Valid arms: {', '.join(ARMS.keys())}"
            )

    if args.suites:
        suite_list = [s.strip() for s in args.suites.split(",") if s.strip()]
    elif args.mode == "early-exit":
        suite_list = list(DEFAULT_EARLY_EXIT_SUITES)
    else:
        suite_list = list(DEFAULT_EVAL_SUITES)

    items = build_suites(suite_list, panel_path=args.panel_path)
    if args.limit is not None:
        capped: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        for it in items:
            s = it["suite"]
            if counts.get(s, 0) < args.limit:
                capped.append(it)
                counts[s] = counts.get(s, 0) + 1
        items = capped

    if args.mode == "eval":
        for arm in arm_list:
            run_eval_arm(arm, items, args)
        summarize_eval(args.out, arms=arm_list)
        return 0

    if args.mode == "early-exit":
        budgets = [int(b.strip()) for b in args.budgets.split(",") if b.strip()]
        for arm in arm_list:
            run_early_exit_arm(arm, items, budgets, args)
        summarize_early_exit(args.out, arms=arm_list)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
