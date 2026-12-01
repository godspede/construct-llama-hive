# ruff: noqa: E501
"""Tests for relay/swarm_bench.py against its CPU stub (--fake). No GPU, no llama-server, no lock."""

import json
from pathlib import Path
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pytest  # noqa: E402

# swarm_bench imports panel_reason, which loads the graders from a sibling loopaccel checkout that this repo does not ship.
if not os.path.exists(
    os.path.join(
        os.path.dirname(os.path.dirname(HERE)), "loopaccel", "sweep", "panel.py"
    )
):
    pytest.skip(
        "needs the loopaccel panel (sweep/panel.py) beside this repo",
        allow_module_level=True,
    )

import swarm_bench as SB  # noqa: E402


def run(tmp, *extra):
    out = str(tmp / "out")
    rc = SB.main(
        [
            "--fake",
            "--out",
            out,
            "--park-dir",
            str(tmp / "park"),
            "--n-prompts",
            "10",
            "--max-tokens",
            "40",
            "--park-sizes",
            "300,600",
            "--np-list",
            "1,4,32",
            "--place-prompts-np1",
            "3",
            *extra,
        ]
    )
    return rc, json.loads(Path(out, "swarm.json").read_text(encoding="utf-8")), out


def test_full_fake_run(tmp_path):
    rc, R, out = run(tmp_path)
    assert rc == 0
    assert [r["np"] for r in R["sweep"]] == [1, 4, 32]
    assert all(
        r["status"] == "ok" and r["n_req"] == 10 and r["gen_tok_s"] > 0
        for r in R["sweep"]
    )
    assert all(r["ttft_median_s"] <= r["latency_median_s"] for r in R["sweep"])
    det = {d["np"]: d for d in R["determinism"]}
    assert det[4]["share_identical"] == 1.0
    assert (
        det[32]["identical"] < det[32]["n"] or det[32]["n"] == 10
    )  # the stub diverges one prompt in five at -np 32 (if the 10 include any)
    for d in det[32]["diffs"]:
        assert d["first_diff_char"] > 0
    assert os.path.exists(os.path.join(out, "swarm_outputs.json"))
    names = {(r.get("placement"), r.get("probe")) for r in R["placement"]}
    assert ("ot_once", "ladder") in names and set(R["placement_fit"]) == {
        "all_gpu",
        "ncpumoe2",
        "ot_once",
    }
    assert (
        R["placement_fit"]["ot_once"]["largest_ctx_ok"]
        >= R["placement_fit"]["all_gpu"]["largest_ctx_ok"]
    )
    for r in R["park"]:
        assert r["status"] == "ok" and r["restored_equals_warm"] and r["file_bytes"] > 0
        assert (
            r["restored_followup_prompt_n"] < r["prompt_tokens"] / 4
        )  # the restore kept the prefix: only the new question is processed
    assert not os.listdir(tmp_path / "park")  # the parked files are removed


def test_determinism_detects_divergence():
    ref = {"a": "x" * 10, "b": "abc", "c": "same"}
    out = SB.compare(ref, {"a": "x" * 4 + "y" + "x" * 5, "b": "abc", "c": "same"})
    assert out["identical"] == 2 and out["diffs"] == [
        {"id": "a", "first_diff_char": 4, "len_ref": 10, "len_other": 10}
    ]
    assert (
        SB.compare(ref, {"b": "abcd"})["diffs"][0]["first_diff_char"] == 3
    )  # a prefix differs where the shorter ends


def test_budget_skips_not_overruns(tmp_path):
    rc, R, _ = run(tmp_path, "--budget-min", "0.01", "--only", "sweep,placement,park")
    assert rc == 0
    rows = R["sweep"] + R["placement"] + R["park"]
    assert rows and all(r["status"].startswith("skipped: time budget") for r in rows)


def test_vram_limit_skips_setting(tmp_path):
    rc, R, _ = run(tmp_path, "--vram-limit", "9500", "--only", "sweep")
    assert rc == 0
    # the stub's VRAM grows with -c: -np 1 at 8k is 9341 MiB, under the limit; -np 4 and 32 are over it and are skipped, not run
    assert [r["status"] for r in R["sweep"]][0] == "ok"
    assert all(
        r["status"].startswith("skipped: VRAM") and "gen_tok_s" not in r
        for r in R["sweep"][1:]
    )


def test_percentiles_and_regex():
    assert SB.pct([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 90) == 9 and SB.pct([], 90) is None
    import re

    rx = re.compile(SB.OT_ONCE.split("=")[0])
    assert rx.fullmatch("blk.0.ffn_down_exps.weight") and rx.fullmatch(
        "blk.23.ffn_gate_up_exps.weight"
    )
    assert not rx.fullmatch("blk.6.ffn_down_exps.weight") and not rx.fullmatch(
        "blk.17.ffn_gate_up_exps.weight"
    )
    assert not rx.fullmatch("blk.2.ffn_gate_inp.weight") and not rx.fullmatch(
        "blk.12.ffn_down_exps.weight"
    )
