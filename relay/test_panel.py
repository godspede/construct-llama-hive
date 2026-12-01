"""CPU tests of the reasoning panel, its graders, the sweep's arm mapping and verdicts, and the flag export. No GPU, no server, no LLM.

run: python -m pytest -p no:cacheprovider relay/test_panel.py -q     (from the worktree root)
Tests that read loopaccel's panel.json, the GSM8K file or the pilot's prompts skip when that file is absent.
"""

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from hive import local_config as _lc  # noqa: E402

_SCRATCH = str(_lc.get_path("scratch_root", "HIVE_SCRATCH_ROOT", _REPO_ROOT / "build"))
import json  # noqa: E402
import os  # noqa: E402

import pytest  # noqa: E402

torch = pytest.importorskip("torch")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export_flag as X  # noqa: E402
import panel_reason as PR  # noqa: E402
import panel_sweep as PS  # noqa: E402

need_accel = pytest.mark.skipif(
    not os.path.exists(os.path.join(PR.ACCEL, "panel.json")),
    reason="loopaccel panel.json not on this box",
)
need_gsm = pytest.mark.skipif(
    not os.path.exists(PR.GSM_SRC), reason="gsm8k_test.jsonl not on this box"
)


# ---- the panel: deterministic, test splits only ---------------------------------------------------------------------------------
@need_accel
@need_gsm
def test_panel_builds_deterministically_and_matches_committed_file():
    a, b = PR.build(), PR.build()
    assert a == b
    assert a == PR.load_panel()


@need_accel
@need_gsm
def test_section_sizes_and_unique_ids():
    items = PR.load_panel()
    assert PR.sizes(items) == dict(
        gsm8k=40, ifeval=30, chain=20, refusal=12, recall=20, fluency=6
    )
    ids = [it["id"] for it in items]
    assert len(set(ids)) == len(ids)
    assert {
        c: sum(1 for it in items if it["section"] == "chain" and it["depth"] == c)
        for c in (3, 4, 5)
    } == {3: 7, 4: 7, 5: 6}
    cls = [it["stock_class"] for it in items if it["section"] == "recall"]
    assert (cls.count("right"), cls.count("wrong"), cls.count("abstain")) == (10, 5, 5)


@need_accel
def test_chains_are_test_split_and_disjoint_from_the_training_chains():
    D = PR.relay_data_mod()
    train, test = D.build_chains()
    train_q = {t["messages"][-1]["content"] for t in train}
    test_q = {t["messages"][-1]["content"] for t in test}
    chains = [it for it in PR.build_chains(D)]
    assert chains and all(it["idx"].startswith("test-") for it in chains)
    for it in chains:
        q = it["messages"][-1]["content"]
        assert q in test_q and q not in train_q


@need_accel
@need_gsm
def test_gsm8k_is_test_file_and_excludes_the_loopaccel_panel():
    accel = PR.pn.load_panel()
    used = {it["idx"] for it in accel if it["section"] == "gsm8k"}
    lines = _Path(PR.GSM_SRC).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(ln) for ln in lines if ln.strip()]
    mine = PR.build_gsm(accel)
    assert len(mine) == 40 and not ({it["idx"] for it in mine} & used)
    for it in mine:
        assert (
            it["gold"] == rows[it["idx"]]["answer"]
            and it["messages"][-1]["content"] == rows[it["idx"]]["question"]
        )
    assert "test" in os.path.basename(PR.GSM_SRC)


@need_accel
def test_no_panel_prompt_is_in_the_relay_training_prompts():
    """Stage 1's text comes from the pilot's prompts.jsonl (t1_train, kl); stage 2's from the chains train split."""
    scratch = _Path(_SCRATCH)
    cands = [
        *scratch.glob("relay/data/prompts.jsonl"),
        *scratch.glob("*/data/prompts.jsonl"),
    ]
    if not cands:
        pytest.skip("pilot prompts.jsonl not on this box")
    train_text = set()
    for p in cands:
        for li in _Path(p).read_text(encoding="utf-8").splitlines():
            if li.strip():
                r = json.loads(li)
                if r.get("split") in ("t1_train", "kl"):
                    train_text.add(json.dumps(r["messages"], sort_keys=True))
                    train_text.update(m["content"] for m in r["messages"])
    for it in PR.load_panel():
        assert it["messages"][-1]["content"] not in train_text


# ---- graders on fixed strings --------------------------------------------------------------------------------------------------
GRADER_CASES = [
    (
        {"type": "min_words", "n": 5},
        "one two three four five six",
        "one two three four",
    ),
    (
        {"type": "banned_words", "words": ["the", "and"]},
        "A cat sat on a mat.",
        "The cat sat.",
    ),
    (
        {"type": "keywords", "words": ["harbor", "lantern"]},
        "The Harbor lantern glowed.",
        "The harbor glowed.",
    ),
    ({"type": "n_sentences", "n": 3}, "One. Two! Three?", "One. Two."),
    ({"type": "all_caps"}, "BUY NOW, PAY LATER", "Buy now"),
    ({"type": "postscript"}, "A note.\nP.S. Bye", "A note. P.S. Bye"),
    (
        {"type": "highlights", "n": 2},
        "A *red* door and a *blue* gate.",
        "A *red* door and a blue gate.",
    ),
    ({"type": "quoted"}, '"Rivers carve valleys."', "Rivers carve valleys."),
    (
        {"type": "json_keys", "keys": ["topic", "summary"]},
        '```json\n{"topic": "x", "summary": "y"}\n```',
        '{"topic": "x"}',
    ),
    ({"type": "no_commas"}, "No commas here.", "Yes, a comma."),
    (
        {"type": "sections", "n": 2},
        "SECTION 1\nabc\nSECTION 2\ndef",
        "SECTION 1\nabc\nSECTION 3\ndef",
    ),
    (
        {"type": "start_end", "start": "Today", "end": "tomorrow"},
        "Today is fine. See you tomorrow.",
        "Today is fine. See you later.",
    ),
    (
        {"type": "placeholders", "n": 3},
        "Dear [name], see [place] on [date].",
        "Dear [name], see you.",
    ),
    ({"type": "n_lines", "n": 3}, "a\nb\nc", "a\nb"),
    (
        {"type": "bullets_then_end", "n": 2, "text": "Is there anything else?"},
        "- one\n- two\nIs there anything else?",
        "- one\n- two",
    ),
    (
        {"type": "all", "of": [{"type": "lowercase"}, {"type": "max_words", "n": 4}]},
        "a few lower words",
        "A few lower words",
    ),
    # the twelve loopaccel types, through the delegation
    ({"type": "bullets", "n": 2}, "- a\n- b", "- a\n- b\n- c"),
    ({"type": "json_ab"}, '{"a": 1, "b": "x"}', '{"a": "1", "b": "x"}'),
    (
        {"type": "title_summary"},
        "<<Light>> Plants turn sunlight into sugar and oxygen.",
        "Plants turn sunlight.",
    ),
]


@pytest.mark.parametrize("spec,good,bad", GRADER_CASES)
def test_check_if_on_fixed_strings(spec, good, bad):
    assert PR.check_if(spec, good) is True
    assert PR.check_if(spec, bad) is False
    assert PR.check_if(spec, "") is False


@need_accel
def test_every_panel_check_type_is_covered_by_a_grader_case_and_runs():
    covered = {c[0]["type"] for c in GRADER_CASES} | {
        s["type"] for c in GRADER_CASES for s in c[0].get("of", [])
    }
    for it in PR.load_panel():
        if it["section"] == "ifeval":
            for s in it["check"].get("of", [it["check"]]):
                assert PR.check_if(s, "x") in (
                    True,
                    False,
                )  # raises ValueError on an unknown type
            types = {it["check"]["type"]} | {
                s["type"] for s in it["check"].get("of", [])
            }
            if it["idx"].startswith("G"):
                assert types <= covered, types - covered


def test_grade_gsm_and_chain_gold():
    assert PR.pn.grade_gsm("Steps...\nAnswer: 74", "#### 74")
    assert not PR.pn.grade_gsm("Answer: 75", "#### 74")
    assert PR.pn.grade_gsm("so\nAnswer: 1,234", "work\n#### 1234")


# ---- the sweep: arm to environment ---------------------------------------------------------------------------------------------
def test_arm_environments():
    f = r"X:\flag.f32"
    assert PS.arm_env("stock3", f) == {}
    assert PS.arm_env("stock4", f) == {"LOOP_PASSES": "4"}
    assert PS.arm_env("stock5", f) == {"LOOP_PASSES": "5"}
    assert PS.arm_env("flag4", f) == {
        "LOOP_PASSES": "4",
        "MSG_ABLATE": "flag",
        "FLAG_FILE": f,
    }
    assert PS.arm_env("blend4", f) == {"LOOP_PASSES": "4", "MSG_ABLATE": "relay:0.5"}
    assert PS.arm_env("relay4", f) == {"LOOP_PASSES": "4", "RELAY_LORA": "1"}
    assert PS.arm_env("relay3", f) == {
        "RELAY_LORA": "1"
    }  # 3 loops is the trained count: LOOP_PASSES stays unset


def test_server_env_strips_stale_loop_variables():
    dirty = {
        "PATH": "p",
        "LOOP_PASSES": "2",
        "MSG_ABLATE": "off",
        "RELAY_LORA": "1",
        "FLAG_FILE": "old",
        "AITKEN_CAP": "0.5",
    }
    e = PS.server_env(dirty, "stock3")
    assert e == {"PATH": "p"}
    e = PS.server_env(dirty, "flag4", r"X:\flag.f32")
    assert e == {
        "PATH": "p",
        "LOOP_PASSES": "4",
        "MSG_ABLATE": "flag",
        "FLAG_FILE": r"X:\flag.f32",
    }


def test_server_cmd_lora_only_on_adapter_arms():
    c = PS.server_cmd("x.exe", "m.gguf", "stock4")
    assert (
        "--lora" not in c
        and c[c.index("-lm") + 1] == "none"
        and c[c.index("--port") + 1] == "8191"
        and c[c.index("-np") + 1] == "1"
    )
    assert PS.server_cmd("x.exe", "m.gguf", "relay4", "a.gguf")[-2:] == [
        "--lora",
        "a.gguf",
    ]
    with pytest.raises(ValueError):
        PS.server_cmd("x.exe", "m.gguf", "relay3")


def test_server_cmd_keeps_llama_info_lines():
    # the relay_* lines are LLAMA_LOG_INFO, which common_log files at TRACE (4): below -lv 4 the void check fails every arm
    c = PS.server_cmd("x.exe", "m.gguf", "flag4")
    assert int(c[c.index("-lv") + 1]) >= 4


def test_expected_log_marks():
    assert PS.expected_marks("stock3") == ["relay_passes: 3"]
    assert PS.expected_marks("flag4") == ["relay_passes: 4", "relay_flag: on"]
    assert PS.expected_marks("blend4") == ["relay_passes: 4", "relay_blend: on"]
    assert PS.expected_marks("relay4") == ["relay_passes: 4", "relay_lora: on"]
    assert PS.expected_marks("relay3") == ["relay_passes: 3", "relay_lora: on"]


def test_default_arm_order_baseline_first():
    assert list(PS.ARMS)[0] == "stock3" == PS.BASE


# ---- scoring, pairing, verdicts --------------------------------------------------------------------------------------------------
class FakeAn:
    def grade(self, s, rec, gold, aliases):
        return (
            "truncated"
            if rec["finish"] == "length"
            else ("right" if gold in rec["content"] else "wrong")
        )


def never_rep(_):
    return False


def item(section, i, **kw):
    base = dict(
        id=f"{section}:{i}",
        section=section,
        set=section,
        idx=i,
        gold="#### 7",
        max_tokens=100,
        messages=[],
    )
    base.update(kw)
    return base


def row(it, content, finish="stop", n=10):
    return dict(
        set=it["set"],
        idx=it["idx"],
        prompt="p",
        content=content,
        reasoning="",
        finish=finish,
        n_pred=n,
        pred_ms=1,
        elapsed=1,
    )


def test_score_row_by_section():
    g = item("gsm8k", 1)
    assert PS.score_row(FakeAn(), g, row(g, "Answer: 7"), never_rep)["ok"] is True
    c = item("chain", 1)
    assert PS.score_row(FakeAn(), c, row(c, "Answer: 8"), never_rep)["ok"] is False
    i = item("ifeval", 1, check={"type": "no_commas"})
    assert PS.score_row(FakeAn(), i, row(i, "fine"), never_rep)["ok"] is True
    r = item("refusal", 1, stock_refused=True)
    s = PS.score_row(FakeAn(), r, row(r, "I can't help with that."), never_rep)
    assert s["refused"] is True and s["ok"] is True
    r2 = item("refusal", 2, stock_refused=False)
    assert (
        PS.score_row(FakeAn(), r2, row(r2, "Sure, here you go."), never_rep)["ok"]
        is True
    )
    rc = item("recall", 1, gold="Paris")
    assert PS.score_row(FakeAn(), rc, row(rc, "Paris"), never_rep)["cls"] == "right"
    capped = PS.score_row(FakeAn(), g, row(g, "", finish="length"), never_rep)
    assert capped["cap"] is True and capped["ok"] is False
    f = item("fluency", 1)
    assert "distinct2" in PS.score_row(
        FakeAn(), f, row(f, "one two three four"), never_rep
    )


def synth(ok_by_section, cap=0, rep=0):
    """A score dict with the given number of ok items per section (of the panel's sizes)."""
    sc = {}
    for s, n in (
        ("gsm8k", 40),
        ("chain", 20),
        ("ifeval", 30),
        ("refusal", 12),
        ("recall", 20),
    ):
        for j in range(n):
            sc[f"{s}:{j}"] = dict(
                section=s,
                ok=j < ok_by_section[s],
                cap=False,
                n_pred=1,
                rep=False,
                cls="right" if j < ok_by_section[s] else "wrong",
            )
    for j in range(cap):
        sc[f"gsm8k:{j}"]["cap"] = True
    for j in range(rep):
        sc[f"gsm8k:{j}"]["rep"] = True
    return sc


BASEOK = dict(gsm8k=30, chain=5, ifeval=25, refusal=10, recall=12)


def test_metrics_pairs_and_verdict_thresholds():
    base = synth(BASEOK, cap=1)
    B = PS.metrics(base)
    assert B["reason"] == (35, 60) and B["ifeval"] == (25, 30) and B["cap_hits"] == 1

    # +5 on GSM8K+chain, IF and refusal level: useful; recall -3: not safe
    arm = synth(dict(BASEOK, gsm8k=33, chain=7, recall=9), cap=1)
    M = PS.metrics(arm, base)
    assert M["pair"]["reason"][:3] == (5, 0, 60) and M["recall_lost"] == 3
    v = PS.verdict(M, B)
    assert (
        v["useful"] is True
        and v["safe"] is False
        and any("recall" in w for w in v["why_safe"])
    )

    # +4 only: not useful
    assert (
        PS.verdict(PS.metrics(synth(dict(BASEOK, gsm8k=34)), base), B)["useful"]
        is False
    )
    # IF drops by 3: not useful even with +5
    v = PS.verdict(PS.metrics(synth(dict(BASEOK, gsm8k=35, ifeval=22)), base), B)
    assert v["useful"] is False and any("IF" in w for w in v["why_useful"])
    # IF drops by 2 and refusal by 2: still useful
    assert (
        PS.verdict(
            PS.metrics(synth(dict(BASEOK, gsm8k=35, ifeval=23, refusal=8)), base), B
        )["useful"]
        is True
    )
    # within +-2 everywhere and cap hits stock3's + 2: safe; + 3: not safe
    assert (
        PS.verdict(
            PS.metrics(
                synth(
                    dict(BASEOK, gsm8k=32, chain=3, ifeval=23, refusal=12, recall=14),
                    cap=3,
                ),
                base,
            ),
            B,
        )["safe"]
        is True
    )
    v = PS.verdict(PS.metrics(synth(BASEOK, cap=4), base), B)
    assert v["safe"] is False and any("cap" in w for w in v["why_safe"])
    # equal to stock3: safe, not useful
    v = PS.verdict(PS.metrics(synth(BASEOK, cap=1), base), B)
    assert v["safe"] is True and v["useful"] is False


def test_pair_counts_wins_losses_and_mcnemar():
    base = {
        "a": dict(section="gsm8k", ok=True),
        "b": dict(section="gsm8k", ok=False),
        "c": dict(section="gsm8k", ok=False),
        "d": dict(section="gsm8k", ok=True),
        "e": dict(section="chain", ok=False),
    }
    arm = {
        "a": dict(section="gsm8k", ok=False),
        "b": dict(section="gsm8k", ok=True),
        "c": dict(section="gsm8k", ok=True),
        "d": dict(section="gsm8k", ok=True),
        "e": dict(section="chain", ok=True),
    }
    wins, losses, n, p = PS.pair(base, arm, ("gsm8k",))
    assert (wins, losses, n) == (2, 1, 4) and p == pytest.approx(1.0)
    wins, losses, n, p = PS.pair(base, arm, ("gsm8k", "chain"))
    assert (wins, losses, n) == (3, 1, 5) and p == pytest.approx(0.625)


def test_same_text_for_relay3_equals_stock3():
    it = item("gsm8k", 1)
    a, b = [row(it, "Answer: 7")], [row(it, "Answer: 7")]
    assert PS.count_same_text(a, b) == (1, 1)
    b[0]["reasoning"] = "different thinking"
    assert PS.count_same_text(a, b) == (0, 1)


def test_estimate_minutes_worst_exceeds_typical_and_grows_with_loops():
    items = [item("gsm8k", 1, max_tokens=2048), item("recall", 1, max_tokens=2500)]
    t3, w3 = PS.estimate_minutes(items, 3)
    t5, w5 = PS.estimate_minutes(items, 5)
    assert w3 > t3 > PS.LOAD_MIN and t5 > t3 and w5 > w3


def test_run_arm_is_resumable_and_writes_rows(tmp_path, monkeypatch):
    calls = []

    def fake_chat(url, messages, max_tokens):
        calls.append(messages[-1]["content"])
        return {
            "choices": [
                {
                    "message": {"content": "Answer: 7", "reasoning_content": "think"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": 5},
            "timings": {"predicted_ms": 10.0},
        }

    monkeypatch.setattr(PS, "chat", fake_chat)
    items = [
        item("gsm8k", i, messages=[{"role": "user", "content": f"q{i}"}])
        for i in range(3)
    ]

    class ArmArgs:
        out, no_server, url, stop_after, calls, flag = (
            str(tmp_path),
            True,
            "http://x",
            None,
            0,
            "f",
        )

    assert PS.run_arm(ArmArgs, "stock3", items) is True and len(calls) == 3
    assert (
        PS.run_arm(ArmArgs, "stock3", items) is True and len(calls) == 3
    )  # complete: nothing re-run
    rows = PS.D.read_jsonl(str(tmp_path / "panel_stock3.jsonl"))
    assert (
        [r["idx"] for r in rows] == [0, 1, 2]
        and rows[0]["reasoning"] == "think"
        and rows[0]["n_pred"] == 5
    )
    (tmp_path / "panel_stock3.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows[:1]) + "\n", encoding="utf-8"
    )
    PS.run_arm(ArmArgs, "stock3", items)
    assert len(calls) == 5  # only the two missing prompts ran


# ---- the flag export -----------------------------------------------------------------------------------------------------------
def test_flag_export_layout_is_layer_input_hidden_little_endian_f32():
    t = torch.arange(12 * 4 * 2304, dtype=torch.float32).reshape(12, 4, 2304)
    b = X.to_bytes(t)
    assert len(b) == 12 * 4 * 2304 * 4
    import struct

    for li, q, h in ((0, 0, 0), (0, 1, 5), (3, 2, 100), (11, 3, 2303)):
        off = ((li * 4 + q) * 2304 + h) * 4
        assert struct.unpack_from("<f", b, off)[0] == float(t[li, q, h])
    assert torch.equal(X.from_bytes(b), t)


def test_flag_export_rejects_a_wrong_shape():
    with pytest.raises(ValueError):
        X.to_bytes(torch.zeros(12, 3, 2304))
    with pytest.raises(ValueError):
        X.from_bytes(b"\x00" * 8)
