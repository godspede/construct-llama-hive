#!/usr/bin/env python3
"""Verify M3 scriptable residual implants against a real llama.cpp model.

    python bench/verify_m3_implants.py
    python bench/verify_m3_implants.py --unit-only

``--model`` defaults to ``$IMPLANT_MODEL`` or the Inkling-2-Mini IQ4_NL GGUF.
``--unit-only`` validates case/schema generation on CPU and exits without a GPU.

The driver is ``src/implants/build.cmd cuda``'s implant_cli.exe, found at
``$HIVE_IMPLANT_CLI`` or the build.cmd default.  This script checks:

* the idle fast path performs zero tensor reads/writes;
* the linear probe reads every prompt token and does not perturb the logits;
* ``norm_add`` and ``ablate`` on ``loopvec_p2`` shift the next-token logits and
  the generated continuation;
* both single-shot tool schemas produce valid JSON at a 100% rate;
* the post-detach continuation matches an untouched control sequence.

It writes ``summary.json`` and ``summary.md`` under ``results/m3_implants/``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hive import gpu_lock, implants, local_config  # noqa: E402

DEFAULT_MODEL = str(
    local_config.get_path(
        "model_path", "IMPLANT_MODEL", ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf"
    )
)
VRAM_BUDGET_MIB = 22323
DEFAULT_CLI = local_config.get_path(
    "implant_cli",
    "HIVE_IMPLANT_CLI",
    local_config.get_path("scratch_root", "HIVE_SCRATCH_ROOT", ROOT / "build")
    / "hive-m3"
    / "implant-build-cuda"
    / "implant_cli.exe",
)
DEFAULT_OUT = ROOT / "results" / "m3_implants"
DEFAULT_PROMPT = (
    "You are the hive dispatcher. Decide the next action and emit exactly one "
    "tool call as compact JSON. Do not add prose.\n"
)
IDLE_PROMPT = "The quick brown fox jumps over the lazy dog."


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cli", default=str(DEFAULT_CLI))
    parser.add_argument("--tensor", default=implants.DEFAULT_TENSOR)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ngen", type=int, default=8)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--keep-cases", action="store_true")
    parser.add_argument(
        "--unit-only",
        action="store_true",
        help="validate case and schema generation on CPU, then exit 0",
    )
    return parser.parse_args(argv)


def build_cases(tensor: str, ngen: int, prompt: str) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = [{"id": "info", "mode": "info"}]
    cases.append(implants.make_idle_case(IDLE_PROMPT, case_id="idle"))
    cases.append(
        implants.make_probe_case(
            prompt,
            case_id="probe",
            tensor=tensor,
            bias=0.25,
            unit_vector_phase=1,
        )
    )
    for kind in ("norm_add", "ablate"):
        cases.append(
            implants.make_steer_case(
                prompt,
                kind,
                case_id=f"steer-{kind}-prompt",
                tensor=tensor,
                alpha=0.5,
                beta=1.0,
                unit_vector_phase=0,
                ngen=ngen,
            )
        )
        cases.append(
            implants.make_steer_case(
                prompt,
                kind,
                case_id=f"steer-{kind}-gen",
                tensor=tensor,
                gen_only=True,
                alpha=0.5,
                beta=1.0,
                unit_vector_phase=1,
                ngen=ngen,
            )
        )
    for schema_name in implants.TOOL_SCHEMAS:
        cases.append(
            implants.make_tool_case(
                prompt,
                schema_name,
                case_id=f"tool-{schema_name}",
                max_tool_tokens=128,
                unit_vector_phase=0,
            )
        )
    return cases


def run_cli(
    cli: Path,
    model: str,
    cases_path: Path,
    results_path: Path,
    threads: int,
) -> tuple[subprocess.CompletedProcess[str], int | None]:
    """Run the driver, holding the GPU lock and sampling peak VRAM.

    The orchestrator usually owns ``gpu.lock``; take it here only when it is
    not already held, so a bench started under the orchestrator does not wait on
    itself.
    """
    cmd = [
        str(cli),
        "--model",
        model,
        "--in",
        str(cases_path),
        "--out",
        str(results_path),
        "--threads",
        str(threads),
    ]
    lock_ctx = contextlib.nullcontext() if gpu_lock.lock_held() else gpu_lock.gpu_lock()
    peak_mib: int | None = None
    sample_failures = 0
    proc: subprocess.Popen[str] | None = None
    stdout, stderr = "", ""
    try:
        with lock_ctx:
            out_log = results_path.with_suffix(".stdout.log")
            err_log = results_path.with_suffix(".stderr.log")
            with (
                out_log.open("w", encoding="utf-8") as fo,
                err_log.open("w", encoding="utf-8") as fe,
            ):
                proc = subprocess.Popen(
                    cmd,
                    stdout=fo,
                    stderr=fe,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                while proc.poll() is None:
                    try:
                        used = gpu_lock.vram_mib()
                    except (
                        OSError,
                        subprocess.SubprocessError,
                        ValueError,
                        IndexError,
                    ):
                        sample_failures += 1
                    else:
                        peak_mib = used if peak_mib is None else max(peak_mib, used)
                    time.sleep(0.5)
                proc.wait()
            if sample_failures:
                print(
                    f"warning: {sample_failures} nvidia-smi samples failed; "
                    "peak VRAM may be understated",
                    file=sys.stderr,
                )
            stdout = (
                out_log.read_text(encoding="utf-8", errors="replace")
                if out_log.exists()
                else ""
            )
            stderr = (
                err_log.read_text(encoding="utf-8", errors="replace")
                if err_log.exists()
                else ""
            )
            out_log.unlink(missing_ok=True)
            err_log.unlink(missing_ok=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
    rc = proc.returncode if proc is not None else -1
    return (
        subprocess.CompletedProcess(cmd, rc, stdout, stderr),
        peak_mib,
    )


def run_unit_only(tensor: str, ngen: int, prompt: str) -> dict[str, Any]:
    """CPU-only check of case and schema generation; never touches the GPU."""
    checks: dict[str, Any] = {}
    cases = build_cases(tensor, ngen, prompt)
    ids = [str(case["id"]) for case in cases]
    checks["case_ids_unique"] = {
        "passed": len(ids) == len(set(ids)),
        "detail": {"count": len(ids)},
    }
    serialisable = True
    for case in cases:
        try:
            json.dumps(case)
        except (TypeError, ValueError):
            serialisable = False
            break
    checks["cases_json_serialisable"] = {"passed": serialisable, "detail": {}}

    samples = {
        "write_message_to_board": {
            "tool": "write_message_to_board",
            "message": "hello",
        },
        "spawn_session_or_reject": {
            "tool": "spawn_session_or_reject",
            "action": "spawn",
            "reason": "needed",
        },
    }
    for name in implants.TOOL_SCHEMAS:
        grammar = implants.build_gbnf(name)
        grammar_ok = grammar.startswith("root ::= ") and grammar == implants.build_gbnf(
            name
        )
        valid, why = implants.validate_tool_call(samples[name], name)
        checks[f"schema_{name}"] = {
            "passed": grammar_ok and valid,
            "detail": {"grammar_deterministic": grammar_ok, "validator": why or "ok"},
        }
    return checks


def load_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    results: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            results.append(json.loads(line))
    return results


def write_summary(out_dir: Path, summary: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# M3 residual implants verification",
        "",
        f"- status: **{summary['status']}**",
        f"- model: `{summary.get('model', '')}`",
        f"- cli: `{summary.get('cli', '')}`",
        f"- tensor: `{summary.get('tensor', '')}`",
        f"- n_embd: {summary.get('n_embd')}",
        "",
        "## Checks",
        "",
        "| check | result | detail |",
        "|---|---|---|",
    ]
    for name, check in summary.get("checks", {}).items():
        detail = str(check.get("detail", "")).replace("|", "/").replace("\n", " ")
        if len(detail) > 220:
            detail = detail[:217] + "..."
        lines.append(
            f"| {name} | {'PASS' if check.get('passed') else 'FAIL'} | {detail} |"
        )
    metrics = summary.get("metrics", {})
    lines += [
        "",
        "## Metrics",
        "",
        f"- probe readouts: {metrics.get('probe_count')}",
        f"- probe idle tensor reads: {metrics.get('probe_idle_tensor_get_calls')}",
        f"- probe max abs logit drift: {metrics.get('probe_max_abs_logit_diff')}",
        f"- steer prompt logit shift: {metrics.get('steer_prompt_max_abs_logit_diff')}",
        f"- steer generation logit shift: {metrics.get('steer_generation_max_abs_logit_diff')}",
        f"- tool valid rate: {metrics.get('tool_valid_rate')}",
        f"- post-detach max abs logit diff: {metrics.get('post_detach_max_abs_logit_diff')}",
        f"- peak VRAM: {metrics.get('peak_vram_mib')} MiB",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def finite_probe(reads: list[dict[str, Any]]) -> bool:
    return bool(reads) and all(
        math.isfinite(float(r.get("dot", float("nan"))))
        and math.isfinite(float(r.get("norm", float("nan"))))
        and float(r.get("norm", 0.0)) > 0.0
        for r in reads
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    cli = Path(args.cli)
    model = Path(args.model) if args.model else None

    if args.unit_only:
        checks = run_unit_only(args.tensor, args.ngen, args.prompt)
        passed = all(c["passed"] for c in checks.values())
        summary = {
            "milestone": "M3",
            "status": "unit_only" if passed else "failed",
            "model": str(model) if model else None,
            "cli": str(cli),
            "tensor": args.tensor,
            "n_embd": None,
            "checks": checks,
            "metrics": {},
            "results": [],
        }
        write_summary(out_dir, summary)
        for name, result in checks.items():
            print(f"{'PASS' if result['passed'] else 'FAIL'} {name}")
        print(f"summary: {out_dir / 'summary.json'}")
        return 0 if passed else 1

    if model is None or not model.exists():
        summary = {
            "milestone": "M3",
            "status": "not_run",
            "reason": "no --model / IMPLANT_MODEL model file",
            "model": args.model,
            "cli": str(cli),
            "tensor": args.tensor,
            "n_embd": None,
            "checks": {},
            "metrics": {},
            "results": [],
        }
        write_summary(out_dir, summary)
        print("no model: pass --model or set IMPLANT_MODEL", file=sys.stderr)
        return 2
    if not cli.exists():
        summary = {
            "milestone": "M3",
            "status": "not_run",
            "reason": f"implant_cli not found at {cli}",
            "model": str(model),
            "cli": str(cli),
            "tensor": args.tensor,
            "n_embd": None,
            "checks": {},
            "metrics": {},
            "results": [],
        }
        write_summary(out_dir, summary)
        print(
            f"implant_cli not found at {cli}; run src/implants/build.cmd cuda",
            file=sys.stderr,
        )
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    cases_path = out_dir / "cases.jsonl"
    results_path = out_dir / "results.jsonl"
    cases = build_cases(args.tensor, args.ngen, args.prompt)
    implants.write_jsonl(cases_path, cases)

    run, peak_vram_mib = run_cli(
        cli, str(model), cases_path, results_path, args.threads
    )
    if run.stdout:
        print(run.stdout, end="")
    if run.stderr:
        print(run.stderr, end="", file=sys.stderr)
    if run.returncode != 0:
        print(f"driver exited with code {run.returncode}", file=sys.stderr)
        return 1

    results = load_results(results_path)
    by_id = {str(r.get("id", "")): r for r in results}
    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, passed: bool, detail: Any) -> None:
        checks[name] = {"passed": bool(passed), "detail": detail}

    info = by_id.get("info", {})
    check("info", bool(info.get("ok")) and int(info.get("n_embd", 0)) > 0, info)

    check(
        "peak_vram_budget",
        peak_vram_mib is not None and peak_vram_mib <= VRAM_BUDGET_MIB,
        {"peak_vram_mib": peak_vram_mib, "budget_mib": VRAM_BUDGET_MIB},
    )

    idle = by_id.get("idle", {})
    check(
        "idle_zero_tensor_io",
        bool(idle.get("ok"))
        and int(idle.get("tensor_get_calls", -1)) == 0
        and int(idle.get("tensor_set_calls", -1)) == 0,
        {
            "tensor_get_calls": idle.get("tensor_get_calls"),
            "tensor_set_calls": idle.get("tensor_set_calls"),
        },
    )

    probe = by_id.get("probe", {})
    reads = probe.get("probe_reads", [])
    check(
        "probe_readout",
        bool(probe.get("ok"))
        and int(probe.get("probe_count", 0)) > 0
        and finite_probe(reads),
        {"probe_count": probe.get("probe_count"), "first": reads[:2]},
    )
    check(
        "probe_idle_fast_path",
        int(probe.get("probe_tensor_get_calls", 0)) > 0
        and int(probe.get("idle_tensor_get_calls", -1)) == 0
        and int(probe.get("idle_tensor_set_calls", -1)) == 0,
        {
            "probe_tensor_get_calls": probe.get("probe_tensor_get_calls"),
            "idle_tensor_get_calls": probe.get("idle_tensor_get_calls"),
            "idle_tensor_set_calls": probe.get("idle_tensor_set_calls"),
        },
    )
    check(
        "probe_zero_logit_drift",
        float(probe.get("max_abs_logit_diff", 1.0)) == 0.0,
        {"max_abs_logit_diff": probe.get("max_abs_logit_diff")},
    )

    steer_prompt: dict[str, float] = {}
    steer_gen: dict[str, float] = {}
    for kind in ("norm_add", "ablate"):
        r = by_id.get(f"steer-{kind}-prompt", {})
        shift = float(r.get("max_abs_logit_diff", 0.0))
        steer_prompt[kind] = shift
        check(
            f"steer_{kind}_prompt_shift",
            bool(r.get("ok")) and shift > 0.0 and int(r.get("tensor_set_calls", 0)) > 0,
            {
                "max_abs_logit_diff": shift,
                "tensor_set_calls": r.get("tensor_set_calls"),
                "top1_changed": r.get("top1_changed"),
            },
        )

        g = by_id.get(f"steer-{kind}-gen", {})
        gen_shift = float(g.get("max_abs_logit_diff_generation", 0.0))
        steer_gen[kind] = gen_shift
        check(
            f"steer_{kind}_generation_shift",
            bool(g.get("ok"))
            and gen_shift > 0.0
            and int(g.get("tensor_set_calls", 0)) > 0,
            {
                "max_abs_logit_diff_generation": gen_shift,
                "generation_shift": g.get("generation_shift"),
                "control_tokens": g.get("control_tokens"),
                "steered_tokens": g.get("steered_tokens"),
            },
        )

    valid = 0
    post_detach: list[float] = []
    tool_cases = [(f"tool-{name}", name) for name in implants.TOOL_SCHEMAS]
    for case_id, schema_name in tool_cases:
        r = by_id.get(case_id, {})
        check(f"{case_id}_present", case_id in by_id, {"present": case_id in by_id})
        ok_json = bool(r.get("tool_valid_json"))
        validator_ok = False
        why = "tool_valid_json is false"
        if ok_json:
            validator_ok, why = implants.validate_tool_call(
                r.get("tool_call"), schema_name
            )
        if ok_json and validator_ok:
            valid += 1
        check(
            f"tool_{schema_name}_valid_json",
            ok_json and validator_ok,
            {"why": why, "text": r.get("tool_text")},
        )
        diff = float(r.get("post_detach_max_abs_logit_diff", 1.0))
        post_detach.append(diff)
        check(
            f"tool_{schema_name}_post_detach",
            bool(r.get("ok")) and diff <= 1e-6,
            {
                "post_detach_max_abs_logit_diff": diff,
                "pre_gate_max_abs_logit_diff": r.get("pre_gate_max_abs_logit_diff"),
                "partial_state_bytes": r.get("partial_state_bytes"),
            },
        )

    total_tools = len(implants.TOOL_SCHEMAS)
    check("tool_valid_rate_100pct", valid == total_tools, f"{valid}/{total_tools}")

    passed = all(c["passed"] for c in checks.values())
    metrics = {
        "probe_count": probe.get("probe_count"),
        "probe_idle_tensor_get_calls": probe.get("idle_tensor_get_calls"),
        "probe_max_abs_logit_diff": probe.get("max_abs_logit_diff"),
        "steer_prompt_max_abs_logit_diff": max(steer_prompt.values(), default=None),
        "steer_generation_max_abs_logit_diff": max(steer_gen.values(), default=None),
        "tool_valid_rate": valid / total_tools if total_tools else None,
        "post_detach_max_abs_logit_diff": max(post_detach, default=None),
        "peak_vram_mib": peak_vram_mib,
    }
    summary = {
        "milestone": "M3",
        "status": "passed" if passed else "failed",
        "model": Path(str(model)).name,
        "cli": Path(str(cli)).name,
        "tensor": args.tensor,
        "n_embd": info.get("n_embd"),
        "peak_vram_mib": peak_vram_mib,
        "checks": checks,
        "metrics": metrics,
        "results": results,
    }
    write_summary(out_dir, summary)

    if not args.keep_cases:
        cases_path.unlink(missing_ok=True)

    for name, result in checks.items():
        print(f"{'PASS' if result['passed'] else 'FAIL'} {name}")
    print(f"summary: {out_dir / 'summary.json'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
