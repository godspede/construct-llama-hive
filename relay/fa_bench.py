"""Correctness verification and speed benchmark harness for Inkling-2 fused CUDA FlashAttention.

Usage:
    python relay/fa_bench.py --mode verify
    python relay/fa_bench.py --mode speed --ub 64,256,512,1024 --np 1,4,8,16,32,64
    python relay/fa_bench.py --mode both

Never runs on GPU during pytest; GPU execution happens only when invoked directly.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import time
from typing import Any

from fa_bench_lib import (  # noqa: F401
    CLEAN_ENV_VARS,
    DEFAULT_CTRL_FILE,
    DEFAULT_CTX_PER_SLOT,
    DEFAULT_EXE,
    DEFAULT_MODEL,
    DEFAULT_NP_LIST,
    DEFAULT_N_PREDICT,
    DEFAULT_OUT,
    DEFAULT_PORT,
    DEFAULT_UB_LIST,
    DEFAULT_VRAM_LIMIT_MIB,
    LOCK_OWNER,
    LOCK_PATH,
    SHORT_PROMPTS,
    ManagedServer,
    VramMonitor,
    acquire_lock,
    avail_ram_mib,
    build_server_cmd,
    build_server_env,
    check_coherence,
    compare_generations,
    compare_logprobs,
    compare_step0_top_logprobs,
    estimate_vram_mib,
    extract_steps,
    format_speed_markdown,
    format_verify_markdown,
    make_long_prompt,
    post_json,
    read_tmlc,
    release_lock,
    run_completion,
    server_running,
    vram_mib,
)

# Verify-mode gate: step-0 mean KL must stay under this, on the small-context cases.
STEP0_MAX_MEAN_KL = 0.60
VERIFY_CTX = 4096
VERIFY_UB = 64
CASE_UB = 256
LONG_CTX = 8192
MULTI_CTX = 16384


# ---- verification mode -----------------------------------------------------------------------
def run_verify(args: argparse.Namespace) -> dict[str, Any]:
    os.makedirs(args.out, exist_ok=True)
    log_dir = os.path.join(args.out, "logs")
    long_prompt = make_long_prompt()
    cases: list[dict[str, Any]] = []

    def run_pair(
        case_name: str, prompts: list[str], ctx: int, np_: int, ub: int, parallel: bool
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        results: dict[int, list[dict[str, Any]]] = {}
        logs: dict[int, str] = {}
        for fa in (0, 1):
            srv = ManagedServer(
                args.exe,
                args.model,
                args.port,
                ctx=ctx,
                np_=np_,
                ub=ub,
                extra_env={"INKLING_FA_REL": str(fa)},
                log_path=os.path.join(log_dir, f"verify_{case_name}_fa{fa}.log"),
            )
            try:
                srv.wait_healthy()
                if parallel:
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=len(prompts)
                    ) as pool:
                        futs = [
                            pool.submit(run_completion, srv.url, p, args.n_predict)
                            for p in prompts
                        ]
                        results[fa] = [f.result() for f in futs]
                else:
                    results[fa] = [
                        run_completion(srv.url, p, args.n_predict, 10) for p in prompts
                    ]
                logs[fa] = srv.read_log()
            finally:
                srv.stop()

        mark_ok = "inkling2_fa_rel: off" in logs[0] and "inkling2_fa_rel: on" in logs[1]
        ref_steps = [s for comp in results[0] for s in extract_steps(comp)]
        tst_steps = [s for comp in results[1] for s in extract_steps(comp)]
        ref_toks = [t for comp in results[0] for t in (comp.get("tokens") or [])]
        tst_toks = [t for comp in results[1] for t in (comp.get("tokens") or [])]
        s0_cmp = compare_step0_top_logprobs(results[0], results[1])
        gen_cmp = compare_generations(ref_toks, tst_toks)
        n_pre = gen_cmp["prefix_match_len"]
        lp_pre = compare_logprobs(
            ref_steps[: max(1, n_pre)], tst_steps[: max(1, n_pre)]
        )
        passed = (
            mark_ok
            and s0_cmp["top1_agreement"] == 1.0
            and s0_cmp["mean_kl"] < STEP0_MAX_MEAN_KL
        )
        case_rec = {
            "name": case_name,
            "passed": passed,
            "log_marks_ok": mark_ok,
            "step0": s0_cmp,
            "logprobs": lp_pre,
            "generation": gen_cmp,
        }
        return case_rec, results[1]

    c_short, fused_short = run_pair(
        "short_np1", SHORT_PROMPTS, ctx=VERIFY_CTX, np_=1, ub=VERIFY_UB, parallel=False
    )
    cases.append(c_short)

    mid_prompts = [make_long_prompt(500), make_long_prompt(900)]
    c_mid, _ = run_pair(
        "swa_rel_span_np1",
        mid_prompts,
        ctx=VERIFY_CTX,
        np_=1,
        ub=CASE_UB,
        parallel=False,
    )
    cases.append(c_mid)

    c_long, _ = run_pair(
        "long_4k_np1", [long_prompt], ctx=LONG_CTX, np_=1, ub=CASE_UB, parallel=False
    )
    cases.append(c_long)

    multi_prompts = SHORT_PROMPTS + [
        "List three prime numbers greater than 50 and verify each is prime.",
        "Write a one-paragraph summary of how sliding window attention reduces KV cache size.",
    ]
    c_multi, _ = run_pair(
        "multi_np4", multi_prompts, ctx=MULTI_CTX, np_=4, ub=CASE_UB, parallel=True
    )
    cases.append(c_multi)

    # LOOP_CTRL_FILE blend=0.0 parity and blend=1.0 coherence
    if args.ctrl_file and os.path.exists(args.ctrl_file):
        for blend in (0.0, 1.0):
            tag = f"loop_ctrl_blend_{blend:.1f}"
            srv = ManagedServer(
                args.exe,
                args.model,
                args.port,
                ctx=VERIFY_CTX,
                np_=1,
                ub=VERIFY_UB,
                extra_env={
                    "INKLING_FA_REL": "1",
                    "LOOP_CTRL_FILE": args.ctrl_file,
                    "LOOP_CTRL_BLEND": str(blend),
                    "LOOP_CTRL_SCOPE": "all",
                },
                log_path=os.path.join(log_dir, f"verify_{tag}.log"),
            )
            try:
                srv.wait_healthy()
                comps = [
                    run_completion(srv.url, p, args.n_predict, 10)
                    for p in SHORT_PROMPTS
                ]
                log_txt = srv.read_log()
            finally:
                srv.stop()

            loaded_ok = "loop_ctrl_file: loaded 156/156 tensors" in log_txt
            if blend == 0.0:
                ref_steps = [s for comp in fused_short for s in extract_steps(comp)]
                tst_steps = [s for comp in comps for s in extract_steps(comp)]
                ref_toks = [
                    t for comp in fused_short for t in (comp.get("tokens") or [])
                ]
                tst_toks = [t for comp in comps for t in (comp.get("tokens") or [])]
                lp_cmp = compare_logprobs(ref_steps, tst_steps)
                gen_cmp = compare_generations(ref_toks, tst_toks)
                passed = (
                    loaded_ok
                    and lp_cmp["max_abs_diff"] == 0.0
                    and gen_cmp["exact_match"]
                )
                cases.append(
                    {
                        "name": tag,
                        "passed": passed,
                        "log_loaded_ok": loaded_ok,
                        "logprobs": lp_cmp,
                        "generation": gen_cmp,
                    }
                )
            else:
                cohs = [check_coherence(c.get("content", "")) for c in comps]
                cases.append(
                    {
                        "name": tag,
                        "passed": loaded_ok,
                        "advisory": not all(x["coherent"] for x in cohs),
                        "log_loaded_ok": loaded_ok,
                        "coherence": cohs,
                    }
                )

    report = {
        "mode": "verify",
        "exe": args.exe,
        "model": args.model,
        "passed": all(c["passed"] for c in cases),
        "cases": cases,
    }
    with open(os.path.join(args.out, "verify.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    md = format_verify_markdown(report)
    with open(os.path.join(args.out, "verify.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)
    return report


# ---- speed mode ------------------------------------------------------------------------------
def run_speed(args: argparse.Namespace) -> list[dict[str, Any]]:
    os.makedirs(args.out, exist_ok=True)
    log_dir = os.path.join(args.out, "logs")
    ub_list = [int(x) for x in args.ub.split(",") if x.strip()]
    np_list = [int(x) for x in args.np.split(",") if x.strip()]
    fa_list = [int(x) for x in args.fa_modes.split(",") if x.strip()]
    base_prompt = make_long_prompt(target_words=380)
    rows: list[dict[str, Any]] = []

    for ub in ub_list:
        for np_ in np_list:
            ctx = max(4096, np_ * args.ctx_per_slot)
            for fa in fa_list:
                tag = f"ub{ub}_np{np_}_fa{fa}"
                est = estimate_vram_mib(ctx, ub, fa)
                row: dict[str, Any] = {
                    "ub": ub,
                    "np": np_,
                    "ctx": ctx,
                    "fa_rel": fa,
                    "est_vram_mib": est,
                    "status": "ok",
                }
                if est > args.vram_limit:
                    row["status"] = "skipped_vram_est"
                    rows.append(row)
                    continue
                mon = VramMonitor(limit_mib=args.vram_limit)
                mon.start()
                srv: ManagedServer | None = None
                try:
                    srv = ManagedServer(
                        args.exe,
                        args.model,
                        args.port,
                        ctx=ctx,
                        np_=np_,
                        ub=ub,
                        extra_env={"INKLING_FA_REL": str(fa)},
                        log_path=os.path.join(log_dir, f"speed_{tag}.log"),
                    )
                    mon.proc = srv.proc
                    srv.wait_healthy()
                    if mon.over.is_set():
                        row["status"] = "vram_limit"
                    else:
                        prompts = [
                            f"Request #{i + 1}:\n{base_prompt}" for i in range(np_)
                        ]
                        t0 = time.perf_counter()
                        with concurrent.futures.ThreadPoolExecutor(
                            max_workers=np_
                        ) as pool:
                            futs = [
                                pool.submit(
                                    run_completion, srv.url, p, args.n_predict, 0
                                )
                                for p in prompts
                            ]
                            comps = [f.result() for f in futs]
                        wall_s = max(1e-6, time.perf_counter() - t0)
                        prompt_n = sum(c["timings"]["prompt_n"] for c in comps)
                        prompt_ms = sum(c["timings"]["prompt_ms"] for c in comps)
                        pred_n = sum(c["timings"]["predicted_n"] for c in comps)
                        pred_ms = sum(c["timings"]["predicted_ms"] for c in comps)
                        per_slot_dec = [
                            (t["predicted_n"] / (t["predicted_ms"] / 1000.0))
                            for c in comps
                            for t in [c["timings"]]
                            if t["predicted_ms"] > 0
                        ]
                        row.update(
                            {
                                "wall_s": round(wall_s, 3),
                                "prompt_tokens": prompt_n,
                                "predicted_tokens": pred_n,
                                "prefill_tps": round(prompt_n / (prompt_ms / 1000.0), 2)
                                if prompt_ms > 0
                                else None,
                                "decode_agg_tps": round(pred_n / wall_s, 2),
                                "decode_slot_med_tps": round(
                                    statistics.median(per_slot_dec), 2
                                )
                                if per_slot_dec
                                else None,
                                "decode_sum_tps": round(pred_n / (pred_ms / 1000.0), 2)
                                if pred_ms > 0
                                else None,
                            }
                        )
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    row["status"] = f"error:{type(exc).__name__}"
                    row["error"] = str(exc)[:240]
                finally:
                    if srv is not None:
                        srv.stop()
                    row["peak_vram_mib"] = mon.finish()
                    if mon.over.is_set():
                        row["status"] = "vram_limit"
                rows.append(row)

    with open(os.path.join(args.out, "speed.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {"mode": "speed", "exe": args.exe, "model": args.model, "rows": rows},
            fh,
            indent=2,
        )
    md = format_speed_markdown(rows)
    with open(os.path.join(args.out, "speed.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)
    return rows


# ---- CLI -------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Inkling-2 fused CUDA FlashAttention verify & speed benchmark harness."
    )
    p.add_argument("--mode", choices=("verify", "speed", "both"), default="verify")
    p.add_argument("--exe", default=DEFAULT_EXE)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--ctrl-file", default=DEFAULT_CTRL_FILE)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--vram-limit", type=int, default=DEFAULT_VRAM_LIMIT_MIB)
    p.add_argument("--ub", default=",".join(str(x) for x in DEFAULT_UB_LIST))
    p.add_argument("--np", default=",".join(str(x) for x in DEFAULT_NP_LIST))
    p.add_argument("--fa-modes", default="0,1")
    p.add_argument("--ctx-per-slot", type=int, default=DEFAULT_CTX_PER_SLOT)
    p.add_argument("--n-predict", type=int, default=DEFAULT_N_PREDICT)
    p.add_argument("--no-lock", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    locked = False
    if not args.no_lock:
        if not acquire_lock():
            print("Could not acquire GPU lock", file=sys.stderr)
            return 2
        locked = True
    try:
        rc = 0
        if args.mode in ("verify", "both"):
            rep = run_verify(args)
            if not rep["passed"]:
                rc = 1
        if args.mode in ("speed", "both"):
            rows = run_speed(args)
            if any(
                str(r["status"]).startswith("error:") or r["status"] == "vram_limit"
                for r in rows
            ):
                rc = 1
        return rc
    finally:
        if locked:
            release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
