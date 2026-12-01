"""Tests of the kvsplice driver on canned data: no model, no tool.  Run with pytest -p no:cacheprovider relay/kvsplice/test_run.py"""

import copy
import os
import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from hive import local_config as _lc  # noqa: E402

_SCRATCH = str(_lc.get_path("scratch_root", "HIVE_SCRATCH_ROOT", _REPO_ROOT / "build"))
# ruff: noqa: E501

import json  # noqa: E402
from collections import Counter  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402


import importlib.util as _ilu  # noqa: E402

import pytest  # noqa: E402

_needs_jinja2 = pytest.mark.skipif(
    _ilu.find_spec("jinja2") is None, reason="needs jinja2"
)


def test_cases_are_deterministic_and_distinct():
    a, b = run.make_splice_case(1, 4, 512, 3), run.make_splice_case(1, 4, 512, 3)
    assert a == b
    assert run.make_splice_case(2, 4, 512, 3) != a


def test_record_ids_unique_across_documents_and_answer_is_in_the_target_document():
    c = run.make_splice_case(1, 8, 512, 5)
    ids = [
        line.split(":")[0]
        for d in c["docs"]
        for line in d.split("\n")
        if line.startswith("record ")
    ]
    assert len(ids) == len(set(ids)) and len(c["docs"]) == 8
    m = c["meta"]
    line = f"record {m['record']}:"
    holders = [j for j, d in enumerate(c["docs"]) if line in d]
    assert holders == [m["target"]] == [5 % 8]
    assert c["answer"] in c["docs"][m["target"]] and str(m["record"]) in c["question"]


def test_target_cycles_over_every_document_position():
    cs = [run.make_splice_case(1, 4, 512, i) for i in range(100)]
    assert {c["meta"]["target"] for c in cs} == {0, 1, 2, 3}
    assert sum(c["meta"]["target"] == 0 for c in cs) == 25


def test_doc_length_follows_target_tokens():
    short, long = (
        run.make_splice_case(1, 2, 512, 0),
        run.make_splice_case(1, 2, 2048, 0),
    )
    assert len(long["docs"][0]) > 3 * len(short["docs"][0])
    assert all(d.endswith("\n\n") for d in short["docs"])


def test_exact_match_normalisation():
    assert run.exact_match("amber", "amber")
    assert run.exact_match("  Amber.\nbecause", "amber")
    assert run.exact_match("**63 kg**", "63 kg")
    assert run.exact_match('"QX-24"', "QX-24")
    assert not run.exact_match("amber and teal", "amber")
    assert not run.exact_match("", "amber")


def _row(K, T, target, R_list, full_ok, spl_ok, kl=0.1, agree=True):
    ans = "amber"
    return {
        "id": "x",
        "meta": {"K": K, "T": T, "target": target, "answer": ans},
        "full": {"text": ans if full_ok else "teal"},
        "splice": [
            {
                "R": R,
                "text": ans if spl_ok else "teal",
                "kl_first": kl,
                "top1_first": agree,
            }
            for R in R_list
        ],
    }


def test_summarize_splice_aggregates_by_setting_and_target():
    rows = [
        _row(2, 512, 0, [0, 64], True, True),
        _row(2, 512, 1, [0, 64], True, False, kl=0.3, agree=False),
        _row(2, 512, 1, [0, 64], False, False, kl=0.5),
    ]
    out = run.summarize_splice(rows)
    assert [(o["K"], o["T"], o["R"]) for o in out] == [(2, 512, 0), (2, 512, 64)]
    o = out[0]
    assert (
        o["n"] == 3
        and abs(o["acc_full"] - 2 / 3) < 1e-9
        and abs(o["acc_splice"] - 1 / 3) < 1e-9
    )
    assert abs(o["top1_agree"] - 2 / 3) < 1e-9 and abs(o["kl_mean"] - 0.3) < 1e-9
    assert o["by_target"]["0"] == {"n": 1, "acc_full": 1.0, "acc_splice": 1.0}
    assert o["by_target"]["1"] == {"n": 2, "acc_full": 0.5, "acc_splice": 0.0}


def test_summarize_skips_error_rows():
    assert run.summarize_splice([{"error": "boom"}]) == []
    assert run.gate_verdict([{"error": "boom", "id": "g"}])[0]["pass"] is False


def test_gate_verdict_threshold():
    base = {
        "id": "g",
        "splice": [
            {
                "identical_tokens": True,
                "max_logit_diff_first": 1e-4,
                "max_logit_diff_all_steps": 5e-4,
                "steps_compared": 32,
            }
        ],
    }
    assert run.gate_verdict([base])[0]["pass"] is True
    bad = copy.deepcopy(base)
    bad["splice"][0]["max_logit_diff_all_steps"] = 2e-3
    assert run.gate_verdict([bad])[0]["pass"] is False
    bad2 = copy.deepcopy(base)
    bad2["splice"][0]["identical_tokens"] = False
    assert run.gate_verdict([bad2])[0]["pass"] is False


def test_relocation_summary_and_timing_rows():
    rows = [
        {
            "p": 512,
            "variants": [
                {
                    "variant": "shifted_from_0",
                    "kl": 0.2,
                    "top1": True,
                    "max_logit_diff": 1.0,
                }
            ],
        },
        {
            "p": 512,
            "variants": [
                {
                    "variant": "shifted_from_0",
                    "kl": 0.4,
                    "top1": False,
                    "max_logit_diff": 3.0,
                }
            ],
        },
    ]
    r = run.summarize_relocation(rows)[0]
    assert (
        r["n"] == 2
        and abs(r["kl_mean"] - 0.3) < 1e-9
        and r["top1_agree"] == 0.5
        and r["max_logit_diff_mean"] == 2.0
    )
    t = run.timing_rows(
        [
            {
                "id": "t",
                "K": 4,
                "total_tokens": 4096,
                "full": {"t_prefill_s": 90.0, "t_tail_s": 10.0},
                "t_docs_parallel_s": 80.0,
                "splice": [
                    {"R": 64, "t_copy_s": 0.5, "t_repair_s": 9.5, "t_tail_s": 10.0}
                ],
            }
        ]
    )[0]
    assert (
        t["t_full_s"] == 100.0
        and t["t_splice_first_s"] == 100.0
        and t["t_splice_cached_docs_s"] == 20.0
        and t["speedup_cached"] == 5.0
    )


def test_multihop_case_cross_doc_and_both_directions():
    cs = [run.make_multihop_splice_case(1, 4, 512, i) for i in range(20)]
    assert cs[0] == run.make_multihop_splice_case(1, 4, 512, 0)
    assert cs[0] != run.make_multihop_splice_case(2, 4, 512, 0)
    lt = [c for c in cs if c["meta"]["src"] < c["meta"]["dst"]]
    gt = [c for c in cs if c["meta"]["src"] > c["meta"]["dst"]]
    assert len(lt) == 10 and len(gt) == 10
    for c in cs:
        m = c["meta"]
        assert m["src"] != m["dst"] and len(c["docs"]) == 4
        assert m["direction"] == ("src < dst" if m["src"] < m["dst"] else "src > dst")
        alias_str = f"alias {m['alias']} -> record {m['record']}."
        rec_prefix = f"record {m['record']}:"
        alias_docs = [j for j, d in enumerate(c["docs"]) if alias_str in d]
        rec_docs = [j for j, d in enumerate(c["docs"]) if rec_prefix in d]
        assert alias_docs == [m["src"]]
        assert rec_docs == [m["dst"]]
        assert c["answer"] in c["docs"][m["dst"]]
        assert m["alias"] in c["question"] and str(m["record"]) not in c["question"]


def test_multihop_requires_at_least_two_docs():
    import pytest

    with pytest.raises(ValueError):
        run.make_multihop_splice_case(1, 1, 512, 0)


def test_summarize_multihop_splits_direction_and_writes_summary(tmp_path):
    def mh_row(K, T, src, dst, R_list, full_ok, spl_ok, kl=0.1, agree=True):
        ans = "amber"
        return {
            "id": "mh",
            "meta": {
                "K": K,
                "T": T,
                "src": src,
                "dst": dst,
                "direction": "src < dst" if src < dst else "src > dst",
                "answer": ans,
            },
            "full": {"text": ans if full_ok else "teal"},
            "splice": [
                {
                    "R": R,
                    "text": ans if spl_ok else "teal",
                    "kl_first": kl,
                    "top1_first": agree,
                }
                for R in R_list
            ],
        }

    rows = [
        mh_row(2, 512, 0, 1, [0, 64], True, True, kl=0.1, agree=True),
        mh_row(2, 512, 0, 1, [0, 64], True, False, kl=0.3, agree=False),
        mh_row(2, 512, 1, 0, [0, 64], True, True, kl=0.2, agree=True),
        {"error": "boom"},
    ]
    out = run.summarize_multihop(rows)
    assert [(o["K"], o["T"], o["R"], o["direction"]) for o in out] == [
        (2, 512, 0, "src < dst"),
        (2, 512, 0, "src > dst"),
        (2, 512, 64, "src < dst"),
        (2, 512, 64, "src > dst"),
    ]
    assert (
        out[0]["n"] == 2 and out[0]["acc_full"] == 1.0 and out[0]["acc_splice"] == 0.5
    )
    assert (
        out[1]["n"] == 1 and out[1]["acc_full"] == 1.0 and out[1]["acc_splice"] == 1.0
    )

    d = str(tmp_path)
    with open(os.path.join(d, "multihop.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    res = run.write_summary(d, "note")
    text = _Path(d, "summary.md").read_text(encoding="utf-8")
    assert "## Cross-Doc Multi-Hop Splicing" in text
    assert "| 2 | 512 | 0 | src < dst | 2 | 100% | 50% |" in text
    assert "| 2 | 512 | 0 | src > dst | 1 | 100% | 100% |" in text
    assert len(res["multihop"]) == 4


def test_plan_sizes():
    g = run.plan("gpu")
    assert len(g["splice"]) == 3 * 2 * 100 and {tuple(c["R"]) for c in g["splice"]} == {
        (0, 64, 256)
    }
    assert len(g["multihop"]) == 2 * 2 * 20 and {
        tuple(c["R"]) for c in g["multihop"]
    } == {(0, 64, 256)}
    reloc_counts = Counter(c["p"] for c in g["relocation"])
    assert reloc_counts == {512: 8, 2048: 8, 8192: 8, 16384: 4, 32768: 4}
    assert [c["id"] for c in g["timing"]] == ["t-4k", "t-16k", "t-32k"]
    assert (
        run.plan("cpu")["gate"][0]["R"] == [0]
        and len(run.plan("cpu")["gate"][0]["docs"]) == 1
    )
    assert len(run.plan("gpu", n_splice=20)["splice"]) == 3 * 2 * 20


@_needs_jinja2
def test_cli_flags_forwarding_only_exe_no_swa_full_n_splice_profile(
    tmp_path, monkeypatch
):
    import pytest

    calls = []

    def fake_run_tool(
        exe, mode, cases_path, out_path, extra=(), env=None, proc_cb=None, timeout=None
    ):
        with open(cases_path, encoding="utf-8") as f:
            n_cases = sum(1 for line in f if line.strip())
        calls.append(
            {
                "exe": exe,
                "mode": mode,
                "fname": os.path.basename(out_path),
                "extra": list(extra),
                "n_cases": n_cases,
            }
        )
        return 0

    monkeypatch.setattr(run, "run_tool", fake_run_tool)

    rc = run.main(
        [
            "cpu-small",
            "--out",
            str(tmp_path / "run1"),
            "--exe",
            r"C:\custom\kvsplice.exe",
            "--no-swa-full",
            "--only",
            "splice,multihop",
            "--n-splice",
            "5",
            "--profile",
            "gpu",
        ]
    )
    assert rc == 0
    assert len(calls) == 2
    assert calls[0]["exe"] == r"C:\custom\kvsplice.exe"
    assert calls[0]["mode"] == "splice" and calls[0]["fname"] == "splice.jsonl"
    assert "--no-swa-full" in calls[0]["extra"]
    assert calls[0]["n_cases"] == 3 * 2 * 5
    assert calls[1]["mode"] == "splice" and calls[1]["fname"] == "multihop.jsonl"
    assert "--no-swa-full" in calls[1]["extra"]
    assert calls[1]["n_cases"] == 2 * 2 * 20

    calls.clear()
    fake_ps = type(
        "PS",
        (),
        {
            "NAME": "",
            "acquire_lock": staticmethod(lambda: True),
            "release_lock": staticmethod(lambda: None),
        },
    )
    monkeypatch.setitem(sys.modules, "panel_sweep", fake_ps)
    monkeypatch.setattr(run, "vram_mib", lambda: 1000)
    monkeypatch.setattr(run, "avail_ram_mib", lambda: 16384)

    rc = run.main(
        [
            "gpu",
            "--out",
            str(tmp_path / "run2"),
            "--exe",
            os.path.join(_SCRATCH, r"relay\kvsplice-build-cuda-fa\kvsplice.exe"),
            "--no-swa-full",
            "--only",
            "relocation,multihop",
            "--n-splice",
            "20",
            "--profile",
            "gpu",
        ]
    )
    assert rc == 0
    assert [c["fname"] for c in calls] == ["relocation.jsonl", "multihop.jsonl"]
    assert all(
        c["exe"] == os.path.join(_SCRATCH, r"relay\kvsplice-build-cuda-fa\kvsplice.exe")
        for c in calls
    )
    assert all("--no-swa-full" in c["extra"] for c in calls)
    assert calls[0]["n_cases"] == 32

    inp_dir = tmp_path / "inp"
    rc = run.main(
        [
            "inputs",
            "--out",
            str(inp_dir),
            "--profile",
            "gpu",
            "--only",
            "splice,multihop",
            "--n-splice",
            "3",
        ]
    )
    assert rc == 0
    written = sorted(p.name for p in inp_dir.iterdir())
    assert written == ["cases-multihop.jsonl", "cases-splice.jsonl"]
    assert (
        len((inp_dir / "cases-splice.jsonl").read_text(encoding="utf-8").splitlines())
        == 3 * 2 * 3
    )

    with pytest.raises(SystemExit):
        run.main(["cpu-small", "--out", str(tmp_path / "run3"), "--only", "bogus"])
    with pytest.raises(SystemExit):
        run.main(["cpu-small", "--out", str(tmp_path / "run4"), "--n-splice", "-1"])


def test_write_summary_on_canned_files(tmp_path):
    d = str(tmp_path)
    with open(os.path.join(d, "splice.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps(_row(2, 512, 0, [0], True, True)) + "\n")
    out = run.write_summary(d, "note")
    text = _Path(d, "summary.md").read_text(encoding="utf-8")
    assert "| 2 | 512 | 0 | 1 | 100% | 100% |" in text and out["splice"][0]["n"] == 1


@_needs_jinja2
def test_render_chat_puts_documents_inside_the_user_turn():
    head, tail = run.render_chat("What colour?")
    assert (
        head.endswith("<|message_user|><|content_text|>")
        and "Thinking effort level: 0<" in head
    )
    assert tail.startswith("What colour?<|end_message|>") and tail.endswith(
        run.ASSISTANT_OPEN
    )
    assert run.DOCS_MARK not in head + tail
    assert (
        "0.9" in run.render_chat("q", effort=None)[0]
        or "0.9" in run.render_chat("q", effort="high")[0]
    )


def test_gpu_limits_and_avail_ram():
    assert run.VRAM_LIMIT_MIB == 22200
    assert run.EXE_CUDA == os.path.join(
        _SCRATCH, r"relay\kvsplice-build-cuda-fa\kvsplice.exe"
    )
    ram = run.avail_ram_mib()
    assert isinstance(ram, int) and ram > 0


@_needs_jinja2
def test_gpu_flags_env_and_watchdog_guards(tmp_path, monkeypatch):
    import threading

    calls = []
    wait_for_kill = False

    class FakeProc:
        def __init__(self):
            self.killed = threading.Event()

        def kill(self):
            self.killed.set()

    def fake_run_tool(
        exe, mode, cases_path, out_path, extra=(), env=None, proc_cb=None, timeout=None
    ):
        p = FakeProc()
        if proc_cb:
            proc_cb(p)
        calls.append(
            {"exe": exe, "extra": list(extra), "env": dict(env or {}), "proc": p}
        )
        if wait_for_kill:
            p.killed.wait(timeout=2.0)
        return 0

    fake_ps = type(
        "PS",
        (),
        {
            "NAME": "",
            "acquire_lock": staticmethod(lambda: True),
            "release_lock": staticmethod(lambda: None),
        },
    )
    monkeypatch.setitem(sys.modules, "panel_sweep", fake_ps)
    monkeypatch.setattr(run, "run_tool", fake_run_tool)
    monkeypatch.setattr(run, "vram_mib", lambda: 1000)
    monkeypatch.setattr(run, "avail_ram_mib", lambda: 16384)
    monkeypatch.delenv("INKLING_FA_REL", raising=False)

    out1 = tmp_path / "g1"
    rc = run.main(
        ["gpu", "--out", str(out1), "--only", "relocation", "--n-splice", "1"]
    )
    assert rc == 0
    assert calls[0]["exe"] == os.path.join(
        _SCRATCH, r"relay\kvsplice-build-cuda-fa\kvsplice.exe"
    )
    ex = calls[0]["extra"]
    assert "--fa" in ex and "--no-mmap" in ex
    assert ex[ex.index("--ctk") + 1] == "q8_0"
    assert ex[ex.index("--ctv") + 1] == "q8_0"
    assert calls[0]["env"]["KVSPLICE_NGL"] == "99"
    assert calls[0]["env"]["INKLING_FA_REL"] == "1"

    calls.clear()
    monkeypatch.setenv("INKLING_FA_REL", "0")
    out2 = tmp_path / "g2"
    rc = run.main(
        [
            "gpu",
            "--out",
            str(out2),
            "--only",
            "relocation",
            "--ctk",
            "q4_0",
            "--ctv",
            "f16",
        ]
    )
    assert rc == 0
    ex2 = calls[0]["extra"]
    assert ex2[ex2.index("--ctk") + 1] == "q4_0"
    assert ex2[ex2.index("--ctv") + 1] == "f16"
    assert calls[0]["env"]["INKLING_FA_REL"] == "0"

    # Low available RAM triggers over.set() and kills child procs
    calls.clear()
    wait_for_kill = True
    monkeypatch.setattr(run, "avail_ram_mib", lambda: 4096)
    out3 = tmp_path / "g3"
    rc = run.main(["gpu", "--out", str(out3), "--only", "relocation"])
    assert rc == 0
    assert calls[0]["proc"].killed.is_set()
    assert "over=True" in (out3 / "gpu-peak-vram.txt").read_text(encoding="utf-8")
