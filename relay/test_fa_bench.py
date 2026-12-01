"""CPU-only unit tests for relay/fa_bench.py (no GPU or llama-server execution)."""

from __future__ import annotations

import os
import subprocess
import struct
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import fa_bench as FB  # noqa: E402


def test_cli_defaults_and_overrides():
    args = FB.build_parser().parse_args([])
    assert args.mode == "verify"
    assert args.exe == FB.DEFAULT_EXE
    assert args.model == FB.DEFAULT_MODEL
    assert args.ctrl_file == FB.DEFAULT_CTRL_FILE
    assert args.ub == "64,256,512,1024"
    assert args.np == "1,4,8,16,32,64"
    assert args.fa_modes == "0,1"
    assert args.port == 8191
    assert args.vram_limit == 22200
    assert FB.DEFAULT_PORT == 8191
    assert FB.DEFAULT_VRAM_LIMIT_MIB == 22200

    args2 = FB.build_parser().parse_args(
        [
            "--mode",
            "speed",
            "--ub",
            "64,256",
            "--np",
            "1,4",
            "--port",
            "9001",
            "--no-lock",
        ]
    )
    assert args2.mode == "speed"
    assert args2.ub == "64,256"
    assert args2.np == "1,4"
    assert args2.port == 9001
    assert args2.no_lock is True


def test_server_cmd_keeps_swa_default():
    cmd = FB.build_server_cmd("llama-server.exe", "model.gguf", 8192, 16384, 4, 256)
    assert "--swa-full" not in cmd
    assert "-ub" in cmd and cmd[cmd.index("-ub") + 1] == "256"
    assert "-np" in cmd and cmd[cmd.index("-np") + 1] == "4"
    assert "-lm" in cmd and cmd[cmd.index("-lm") + 1] == "none"
    assert "--cache-ram" in cmd and cmd[cmd.index("--cache-ram") + 1] == "0"
    assert "-lv" in cmd and cmd[cmd.index("-lv") + 1] == "4"


def test_server_env_strips_stale_loop_vars():
    base = {
        "PATH": "/bin",
        "LOOP_PASSES": "5",
        "LOOP_CTRL_FILE": "old.f32",
        "INKLING_FA_REL": "0",
    }
    env = FB.build_server_env(base, {"INKLING_FA_REL": "1"})
    assert env["PATH"] == "/bin"
    assert env["INKLING_FA_REL"] == "1"
    assert "LOOP_PASSES" not in env
    assert "LOOP_CTRL_FILE" not in env


def test_compare_logprobs_exact_and_divergent():
    ref = [
        {"id": 10, "logprob": -0.10},
        {"id": 20, "logprob": -0.50},
        {"id": 30, "logprob": -1.20},
    ]
    same = [
        {"id": 10, "logprob": -0.102},
        {"id": 20, "logprob": -0.495},
        {"id": 30, "logprob": -1.201},
    ]
    r = FB.compare_logprobs(ref, same)
    assert r["n_compared"] == 3
    assert r["top1_agreement"] == 1.0
    assert r["first_mismatch"] is None
    assert pytest.approx(r["max_abs_diff"], abs=1e-6) == 0.005
    assert pytest.approx(r["mean_abs_diff"], abs=1e-6) == (0.002 + 0.005 + 0.001) / 3

    diff = [
        {"id": 10, "logprob": -0.10},
        {"id": 99, "logprob": -0.80},
        {"id": 30, "logprob": -1.20},
    ]
    r2 = FB.compare_logprobs(ref, diff)
    assert r2["first_mismatch"] == 1
    assert pytest.approx(r2["top1_agreement"], abs=1e-6) == 2 / 3
    assert pytest.approx(r2["max_abs_diff"], abs=1e-6) == 0.30


def test_compare_generations_and_coherence():
    g_eq = FB.compare_generations([1, 2, 3], [1, 2, 3])
    assert g_eq["exact_match"] is True
    assert g_eq["prefix_match_len"] == 3
    assert g_eq["first_diff_idx"] is None

    g_diff = FB.compare_generations([1, 2, 3, 4], [1, 2, 9, 4])
    assert g_diff["exact_match"] is False
    assert g_diff["prefix_match_len"] == 2
    assert g_diff["first_diff_idx"] == 2
    assert g_diff["token_match_rate"] == 0.75

    good = FB.check_coherence(
        "Hash tables map keys through a hash function to array buckets in constant average time."
    )
    assert good["coherent"] is True

    bad = FB.check_coherence(
        "loop loop loop loop loop loop loop loop loop loop loop loop"
    )
    assert bad["coherent"] is False


def test_format_verify_and_speed_markdown():
    v_rep = {
        "exe": FB.DEFAULT_EXE,
        "model": FB.DEFAULT_MODEL,
        "passed": True,
        "cases": [
            {
                "name": "short_np1",
                "passed": True,
                "logprobs": {
                    "top1_agreement": 1.0,
                    "max_abs_diff": 0.0012,
                    "mean_abs_diff": 0.0004,
                },
                "generation": {"prefix_match_len": 64, "ref_len": 64, "test_len": 64},
            }
        ],
    }
    v_md = FB.format_verify_markdown(v_rep)
    assert "**PASS**" in v_md
    assert "| short_np1 |" in v_md
    assert "100.0%" in v_md

    rows = [
        {
            "ub": 256,
            "np": 4,
            "fa_rel": 0,
            "status": "ok",
            "prefill_tps": 500.0,
            "decode_agg_tps": 100.0,
            "peak_vram_mib": 19000,
        },
        {
            "ub": 256,
            "np": 4,
            "fa_rel": 1,
            "status": "ok",
            "prefill_tps": 1500.0,
            "decode_agg_tps": 180.0,
            "peak_vram_mib": 14500,
        },
    ]
    s_md = FB.format_speed_markdown(rows)
    assert "| 256 | 4 |" in s_md
    assert "3.00x" in s_md
    assert "1.80x" in s_md
    assert "14500" in s_md


@pytest.mark.skipif(
    not os.path.isfile(FB.DEFAULT_CTRL_FILE), reason="needs the local control file"
)
def test_tmlc_reader_synthetic_and_real(tmp_path):
    # Synthetic round-trip
    syn = tmp_path / "syn.f32"
    name = b"blk.6.loop_msg_query.weight"
    vals = [0.5, -1.25, 2.0, 0.0]
    with open(syn, "wb") as fh:
        fh.write(b"TMLC")
        fh.write(struct.pack("<II", 1, 1))
        fh.write(struct.pack("<H", len(name)))
        fh.write(name)
        fh.write(struct.pack("<I", len(vals)))
        fh.write(struct.pack("<4f", *vals))
    parsed = FB.read_tmlc(str(syn), load_values=True)
    assert parsed["version"] == 1
    assert parsed["n_tensors"] == 1
    assert parsed["tensors"][0]["name"] == "blk.6.loop_msg_query.weight"
    assert list(parsed["tensors"][0]["values"]) == pytest.approx(vals)

    # Real donor file on gpu-host
    assert os.path.isfile(FB.DEFAULT_CTRL_FILE), f"missing {FB.DEFAULT_CTRL_FILE}"
    real = FB.read_tmlc(FB.DEFAULT_CTRL_FILE, load_values=False)
    assert real["version"] == 1
    assert real["n_tensors"] == 156
    names = [t["name"] for t in real["tensors"]]
    assert "blk.6.loop_msg_query.weight" in names
    assert "blk.17.loop_ctrl_ffn_forget.weight" in names
    assert sum(1 for n in names if n.endswith("loop_msg_query.weight")) == 12
    assert sum(1 for n in names if "_ctrl_" in n) == 144


def test_long_prompt_length():
    p = FB.make_long_prompt()
    assert len(p.split()) >= 2800
    assert "Section 1:" in p


def test_estimate_vram_skips_wddm_spill():
    assert FB.estimate_vram_mib(262144, 1024, 0) > 22200
    assert FB.estimate_vram_mib(65536, 512, 1) < 22200
    assert FB.avail_ram_mib() > 0


@pytest.mark.skipif(
    not os.path.isfile(FB.DEFAULT_EXE), reason="needs the locally built llama-server"
)
def test_built_binary_runs():
    run = subprocess.run(
        [FB.DEFAULT_EXE, "--version"], capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 0, run.stderr


def test_release_lock_removes_owned_lock(tmp_path):
    lp = tmp_path / "gpu.lock"
    lp.write_text(f"{FB.LOCK_OWNER} 2026-11-27T23:00:00\n", encoding="utf-8")
    from fa_bench_lib import release_lock

    release_lock(str(lp))
    assert not lp.exists()
