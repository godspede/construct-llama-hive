"""Markdown and JSON summary builders for cot_loop_eval."""

from __future__ import annotations
import json
import os
import re
import sys
import time
from typing import Any
from cot_config import ALL_SUITES, ARMS
from cot_server import _dedup_rows_by_id, read_jsonl


def _ordered_arms(
    discovered: list[str], requested: list[str] | None = None
) -> list[str]:
    if requested:
        return [a for a in requested if a in discovered]
    known = [a for a in ARMS if a in discovered]
    extra = sorted(a for a in discovered if a not in ARMS)
    return known + extra


def summarize_eval(out_dir: str, arms: list[str] | None = None) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    discovered: list[str] = []
    for fname in sorted(os.listdir(out_dir)):
        if fname.endswith(".jsonl") and not fname.startswith("early_exit_"):
            discovered.append(fname.removesuffix(".jsonl"))
    arm_list = _ordered_arms(discovered, arms)

    summary_arms: dict[str, Any] = {}
    for arm in arm_list:
        rows = _dedup_rows_by_id(read_jsonl(os.path.join(out_dir, f"{arm}.jsonl")))
        if not rows:
            continue
        meta_path = os.path.join(out_dir, f"{arm}.meta.json")
        wall_s: float | None = None
        if os.path.exists(meta_path):
            try:
                with open(meta_path, encoding="utf-8") as fh:
                    wall_s = float(json.load(fh).get("wall_s", 0.0))
            except (OSError, ValueError) as exc:
                print(
                    f"warning: unreadable meta {meta_path}: {exc}; wall_s falls back to the summed row elapsed_s",
                    file=sys.stderr,
                )
                wall_s = None
        if wall_s is None or wall_s <= 0.0:
            wall_s = round(sum(float(r.get("elapsed_s") or 0.0) for r in rows), 3)

        by_suite: dict[str, dict[str, Any]] = {}
        for s in ALL_SUITES:
            s_rows = [r for r in rows if r.get("suite") == s]
            n_ok = sum(1 for r in s_rows if r.get("correct"))
            n_tot = len(s_rows)
            by_suite[s] = {
                "correct": n_ok,
                "total": n_tot,
                "acc": round(n_ok / n_tot, 4) if n_tot else None,
            }

        tot_ok = sum(1 for r in rows if r.get("correct"))
        tot_n = len(rows)
        tot_tok = sum(int(r.get("completion_tokens") or 0) for r in rows)
        n_trunc = sum(1 for r in rows if r.get("truncated"))

        summary_arms[arm] = {
            "suites": by_suite,
            "overall_correct": tot_ok,
            "overall_total": tot_n,
            "overall_acc": round(tot_ok / tot_n, 4) if tot_n else 0.0,
            "mean_completion_tokens": round(tot_tok / tot_n, 1) if tot_n else 0.0,
            "total_completion_tokens": tot_tok,
            "truncation_count": n_trunc,
            "truncation_rate": round(n_trunc / tot_n, 4) if tot_n else 0.0,
            "wall_s": round(wall_s, 2),
            "agg_tok_s": round(tot_tok / wall_s, 1) if wall_s > 0 else 0.0,
        }

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "arms": summary_arms,
    }
    json_path = os.path.join(out_dir, "summary.json")
    with open(json_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    def _fmt_suite(d: dict[str, Any]) -> str:
        if not d["total"]:
            return "-"
        return f"{d['correct']}/{d['total']} ({d['acc'] * 100:.1f}%)"

    lines = [
        "# CoT + Multi-Hop Loop Eval Summary",
        "",
        f"| arm | {' | '.join(ALL_SUITES)} | overall | mean tok | trunc % | wall s | agg tok/s |",
        "|---|" + "---|" * (len(ALL_SUITES) + 6),
    ]
    for arm, st in summary_arms.items():
        overall = f"{st['overall_correct']}/{st['overall_total']} ({st['overall_acc'] * 100:.1f}%)"
        lines.append(
            f"| {arm} | "
            + "".join(f"{_fmt_suite(st['suites'][s])} | " for s in ALL_SUITES)
            + f"{overall} | {st['mean_completion_tokens']:.1f} | "
            f"{st['truncation_rate'] * 100:.1f}% | {st['wall_s']:.1f} | {st['agg_tok_s']:.1f} |"
        )
    md_path = os.path.join(out_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return payload


def summarize_early_exit(out_dir: str, arms: list[str] | None = None) -> dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    pat = re.compile(r"^early_exit_(.+)_B(\d+)\.jsonl$")
    found: dict[str, dict[int, str]] = {}
    for fname in sorted(os.listdir(out_dir)):
        m = pat.match(fname)
        if m:
            arm, budget = m.group(1), int(m.group(2))
            found.setdefault(arm, {})[budget] = os.path.join(out_dir, fname)

    if not found:
        return {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "rows": []}

    arm_list = _ordered_arms(list(found.keys()), arms)
    table_rows: list[dict[str, Any]] = []
    for arm in arm_list:
        for budget in sorted(found[arm]):
            rows = _dedup_rows_by_id(read_jsonl(found[arm][budget]))
            if not rows:
                continue
            by_suite: dict[str, Any] = {}
            for s in ALL_SUITES:
                s_rows = [r for r in rows if r.get("suite") == s]
                if s_rows:
                    ok = sum(1 for r in s_rows if r.get("correct"))
                    by_suite[s] = {
                        "correct": ok,
                        "total": len(s_rows),
                        "acc": round(ok / len(s_rows), 4),
                    }
            ok_all = sum(1 for r in rows if r.get("correct"))
            n_all = len(rows)
            mean_thought = sum(int(r.get("thought_tokens") or 0) for r in rows) / n_all
            nat_rate = (
                sum(1 for r in rows if r.get("thought_finished_naturally")) / n_all
            )
            table_rows.append(
                {
                    "arm": arm,
                    "budget": budget,
                    "suites": by_suite,
                    "overall_correct": ok_all,
                    "overall_total": n_all,
                    "overall_acc": round(ok_all / n_all, 4),
                    "mean_thought_tokens": round(mean_thought, 1),
                    "natural_finish_rate": round(nat_rate, 4),
                }
            )

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "rows": table_rows,
    }
    with open(
        os.path.join(out_dir, "early_exit_summary.json"),
        "w",
        encoding="utf-8",
        newline="\n",
    ) as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    lines = [
        "# Early-Exit Thinking-Budget Frontier Summary",
        "",
        "| arm | budget B | gsm8k | needle_chain | overall | mean thought tok | natural finish % |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in table_rows:

        def _fmt(s_name: str) -> str:
            d = r["suites"].get(s_name)
            if not d:
                return "-"
            return f"{d['correct']}/{d['total']} ({d['acc'] * 100:.1f}%)"

        ov = f"{r['overall_correct']}/{r['overall_total']} ({r['overall_acc'] * 100:.1f}%)"
        lines.append(
            f"| {r['arm']} | {r['budget']} | {_fmt('gsm8k')} | {_fmt('needle_chain')} | "
            f"{ov} | {r['mean_thought_tokens']:.1f} | {r['natural_finish_rate'] * 100:.1f}% |"
        )
    with open(
        os.path.join(out_dir, "early_exit_summary.md"),
        "w",
        encoding="utf-8",
        newline="\n",
    ) as fh:
        fh.write("\n".join(lines) + "\n")
    return payload
