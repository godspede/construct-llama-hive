# SPDX-License-Identifier: Apache-2.0
from bench import verify_m14_kv_infill as proof
from hive.arena import KvArena, gkv1_header, infill_plan
from pathlib import Path
import subprocess
import sys


def test_serializes_global_kv_operations() -> None:
    a = KvArena("model.gguf", n_seq_max=4)
    a.create(0, [1] * 1400)
    a.save_global_kv(0, "ram://doc_32k")
    a.inject_global_kv(0, "ram://doc_32k", scratch_seq=1)
    assert a.plan()[-2:] == [
        {
            "op": "save_global_kv",
            "seq_id": 0,
            "path": "ram://doc_32k",
            "bos_strip_tokens": 8,
        },
        {
            "op": "inject_global_kv",
            "dst_seq": 0,
            "path": "ram://doc_32k",
            "scratch_seq": 1,
            "keep_tail": 1024,
        },
    ]


def test_infill_split_boundaries() -> None:
    assert infill_plan(100, 32)["split_pos"] == 0
    assert infill_plan(1024, 32)["split_pos"] == 0
    p = infill_plan(1400, 32)
    assert (
        p["split_pos"] == 376
        and p["tail_start_after"] == 408
        and p["n_live_after"] == 1432
    )


def test_gkv1_accounting_contract() -> None:
    assert gkv1_header(32, 512) == {
        "magic": "GKV1",
        "version": 1,
        "n_cells": 32,
        "stream_bytes": 512,
        "bos_strip_tokens": 8,
    }


def test_gate_evaluator_pass_and_fail() -> None:
    good = proof.unit_summary()
    assert all(x["ok"] for x in proof.evaluate_summary(good))
    bad = dict(good, tail_degradation=0.1, cross_session_zero_prefill=False)
    assert not all(x["ok"] for x in proof.evaluate_summary(bad))


def test_zero_gpu_smoke() -> None:
    summary = proof.unit_summary()
    assert summary["zero_gpu"] and summary["ok"]


def test_cpp_global_nope_invariants() -> None:
    source = (
        Path(__file__).parents[1] / "src" / "kv_arena" / "kv_arena_cli.cpp"
    ).read_text(encoding="utf-8")
    assert "llama_memory_seq_rm(e.mem, seq, 0, strip)" in source
    assert "nvme_stream_load_path" in source
    assert "PipelinedStateWriteIo" in source
    assert "LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY" in source
    assert "e.logits_ok[dst] = false" in source
    assert "probe_base_kv(e, seq)" in source


def test_unit_cli_exit_zero(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "bench/verify_m14_kv_infill.py",
            "--mode",
            "unit",
            "--results",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "summary.json").is_file()
