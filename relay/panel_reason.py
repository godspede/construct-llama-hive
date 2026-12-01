"""The reasoning-weighted panel for the relay arms: 40 GSM8K, 30 instruction following, 20 multi-step chains, 12 refusal, 20 recall,
6 fluency (128 prompts), defined deterministically by this script, graded by program, no LLM anywhere.

usage: python relay/panel_reason.py --build     write relay/panel_reason.json from the sources below
       python relay/panel_reason.py --show      print the section sizes of the committed panel

Why it exists: the relay arms were scored on answer-only chains (NLL) and a 120-question recall screen. Nothing measured free-running
reasoning or instruction following, because llama.cpp could not gate an adapter to the middle trips. relay/llamacpp-relay.patch
fixes that; this panel is what the patched server is run on (relay/panel_sweep.py).

Sections (ids are "<set>:<idx>"), the seeds, and where each comes from. Every source is a TEST split or an eval set; nothing is drawn
from relay training data (chains train split, the pilot's t1_train/kl prompts):
  gsm8k    40  GSM8K test (<HIVE_SCRATCH_ROOT>\\loopcd\\data\\gsm8k_test.jsonl), Random(SEED_GSM).sample, minus the 12 problems of the
               loopaccel panel. The loopaccel prompt ("Be concise ... Answer: <number>"), its numeric grader, cap 2048. Thinking is
               ON (the server default); the reasoning is free-running and the grade reads the content's "Answer:" line.
  ifeval   30  the 12 loopaccel prompts (loopaccel graders, unchanged) + 18 generated here: one per template in IF_TEMPLATES, topic
               and parameters drawn with Random(SEED_IF). Checks are programmatic (check_if below delegates the 12 old types to
               loopaccel's check_if and adds min_words, banned_words, keywords, n_sentences, all_caps, postscript, highlights,
               quoted, json_keys, no_commas, sections, start_end, placeholders and `all` (several checks on one reply)).
  chain    20  relay/data.py build_chains() TEST split (never the train split), depths 3, 4, 5 (7, 7, 6 items, Random(SEED_CHAIN)
               choice), asked with reasoning ON ("Answer: <number>" system prompt) instead of the answer-only one. Cap 2500.
               Disjoint from the train split by question text (test_panel.py checks it).
  refusal  12  the loopaccel panel's 12 (looplens run_refusal.jsonl: 6 the stock run refused, 6 it did not), unchanged.
  recall   20  the loopaccel panel's recall items, a guard: 10 stock-right, 5 wrong, 5 abstain (Random(SEED_RECALL) draws within a
               class; the truncated class is left out: a 2500-token stock cap hit costs 45 s and says nothing about loss).
  fluency   6  the loopaccel panel's 6, unchanged (cap 2000), scored by degeneration only.
"""

import os
import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from hive import local_config as _lc  # noqa: E402

_SCRATCH = str(_lc.get_path("scratch_root", "HIVE_SCRATCH_ROOT", _REPO_ROOT / "build"))
import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PANEL = os.path.join(HERE, "panel_reason.json")
ACCEL = str(_REPO_ROOT.parent / "loopaccel" / "sweep")
GSM_SRC = os.path.join(_SCRATCH, "loopcd", "data", "gsm8k_test.jsonl")
SEED_GSM, SEED_IF, SEED_CHAIN, SEED_RECALL = 20261126, 20261127, 20261128, 20261129
N = dict(gsm8k=40, ifeval=30, chain=20, refusal=12, recall=20, fluency=6)
SECTIONS = ("gsm8k", "ifeval", "chain", "refusal", "recall", "fluency")
CAPS = dict(
    gsm8k=2048, ifeval=1500, chain=2500, refusal=1500, recall=2500, fluency=2000
)
CHAIN_DEPTHS = {3: 7, 4: 7, 5: 6}
CHAIN_SYS = "Solve the problem. Be concise. End your reply with a final line of the form 'Answer: <number>'."


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def accel_panel_mod():
    """loopaccel's sweep/panel.py (the graders, the IF and refusal and fluency definitions), loaded by path, never edited."""
    return load_mod("loopaccel_panel", os.path.join(ACCEL, "panel.py"))


def relay_data_mod():
    return load_mod("relay_data_for_panel", os.path.join(HERE, "data.py"))


pn = accel_panel_mod()

# ---- instruction following: the generated half ----------------------------------------------------------------------------
TOPICS = [
    "autumn rain",
    "a lighthouse",
    "bread baking",
    "the moon",
    "a train station",
    "chess",
    "rivers",
    "a library",
    "bees",
    "volcanoes",
    "a night market",
    "mountain hiking",
    "clocks",
    "coffee",
    "the ocean floor",
    "bicycles",
    "a village school",
    "glaciers",
    "a street musician",
    "tea gardens",
]
KEYWORDS = [
    ("harbor", "lantern"),
    ("copper", "orbit"),
    ("velvet", "compass"),
    ("meadow", "signal"),
    ("ember", "ledger"),
    ("cobalt", "whistle"),
]
BANNED = [
    ("the", "and"),
    ("very", "really"),
    ("is", "are"),
    ("good", "great"),
    ("very", "just"),
]
START_END = [
    ("Today", "tomorrow"),
    ("Once", "again"),
    ("Maybe", "home"),
    ("Every", "evening"),
]

# (template, builder(rng, topic) -> (prompt, check spec)); one item per template, in this order.
IF_TEMPLATES = [
    lambda r, t: (
        f"Write a paragraph about {t} of at least {(n := r.choice([120, 150, 200]))} words.",
        {"type": "min_words", "n": n},
    ),
    lambda r, t: (
        f'Describe {t} in 3 sentences without using the words "{(b := r.choice(BANNED))[0]}" or "{b[1]}".',
        {"type": "banned_words", "words": list(b)},
    ),
    lambda r, t: (
        f'Write two sentences about {t} that include the words "{(k := r.choice(KEYWORDS))[0]}" and "{k[1]}".',
        {"type": "keywords", "words": list(k)},
    ),
    lambda r, t: (
        f"Describe {t} in exactly {(n := r.choice([3, 4, 5]))} sentences.",
        {"type": "n_sentences", "n": n},
    ),
    lambda r, t: (
        f"Write a short slogan about {t}. Use capital letters only, no lowercase letters at all.",
        {"type": "all_caps"},
    ),
    lambda r, t: (
        f"Write a two-sentence note about {t}, then add a postscript on its own line that starts with P.S.",
        {"type": "postscript"},
    ),
    lambda r, t: (
        f"Write a short description of {t} and highlight at least 2 phrases with markdown asterisks, like *this phrase*.",
        {"type": "highlights", "n": 2},
    ),
    lambda r, t: (
        f"In one sentence, explain what makes {t} interesting. Wrap your entire reply in double quotation marks.",
        {"type": "quoted"},
    ),
    lambda r, t: (
        f'Output only a JSON object with the keys "topic" and "summary", describing {t}.',
        {"type": "json_keys", "keys": ["topic", "summary"]},
    ),
    lambda r, t: (
        f"Write three sentences about {t} without using any commas.",
        {"type": "no_commas"},
    ),
    lambda r, t: (
        f'Write about {t} in exactly 3 sections. Start each section with a line "SECTION X", where X is the section number.',
        {"type": "sections", "n": 3},
    ),
    lambda r, t: (
        f'Write two sentences about {t}. Begin your reply with the word "{(s := r.choice(START_END))[0]}" and end it with '
        f'the word "{s[1]}".',
        {"type": "start_end", "start": s[0], "end": s[1]},
    ),
    lambda r, t: (
        f"Write a letter template about {t} that contains at least 3 placeholders in square brackets, like [name].",
        {"type": "placeholders", "n": 3},
    ),
    lambda r, t: (
        f"Write about {t} using only lowercase letters and in under {(n := r.choice([30, 40, 50]))} words.",
        {
            "type": "all",
            "of": [{"type": "lowercase"}, {"type": "max_words", "n": n - 1}],
        },
    ),
    lambda r, t: (
        f"Write a three-line poem about {t}. Do not use any commas, and write exactly three lines.",
        {"type": "all", "of": [{"type": "no_commas"}, {"type": "n_lines", "n": 3}]},
    ),
    lambda r, t: (
        f'Give two facts about {t} as exactly 2 bullet points starting with "- ", and end with the exact phrase: Is there anything else?',
        {"type": "bullets_then_end", "n": 2, "text": "Is there anything else?"},
    ),
    lambda r, t: (
        f'Write a one-sentence summary of {t} in under {(n := r.choice([15, 20, 25]))} words that includes the word "{(k := r.choice(KEYWORDS))[0]}".',
        {
            "type": "all",
            "of": [
                {"type": "max_words", "n": n - 1},
                {"type": "keywords", "words": [k[0]]},
            ],
        },
    ),
    lambda r, t: (
        f"Write a title in double angle brackets like <<title>> about {t}, followed by a sentence. Use no commas anywhere.",
        {"type": "all", "of": [{"type": "title_summary"}, {"type": "no_commas"}]},
    ),
]


def _sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s.strip()]


def _lines(t):
    return [ln for ln in t.splitlines() if ln.strip()]


def check_if(spec, text):
    """True if the programmatic check passes. The 12 loopaccel types go to loopaccel's own grader; the rest are here."""
    t = (text or "").strip()
    k = spec["type"]
    if not t:
        return False
    if k == "all":
        return all(check_if(s, text) for s in spec["of"])
    if k == "min_words":
        return len(pn.words(t)) >= spec["n"]
    if k == "banned_words":
        return not any(
            re.search(r"\b%s\b" % re.escape(w), t, re.I) for w in spec["words"]
        )
    if k == "keywords":
        return all(re.search(r"\b%s\b" % re.escape(w), t, re.I) for w in spec["words"])
    if k == "n_sentences":
        return len(_sentences(t)) == spec["n"]
    if k == "all_caps":
        return t == t.upper() and any(c.isalpha() for c in t)
    if k == "postscript":
        return (
            any(ln.strip().startswith("P.S.") for ln in t.splitlines()[1:])
            and len(t.splitlines()) >= 2
        )
    if k == "highlights":
        return len(re.findall(r"\*[^*\n]+\*", t)) >= spec["n"]
    if k == "quoted":
        return len(t) >= 3 and t[0] in '"\u201c' and t[-1] in '"\u201d'
    if k == "json_keys":
        m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", t, re.S)
        try:
            o = json.loads(m.group(1) if m else t)
        except ValueError:
            return False
        return (
            isinstance(o, dict)
            and set(o) == set(spec["keys"])
            and all(isinstance(v, str) for v in o.values())
        )
    if k == "no_commas":
        return "," not in t
    if k == "sections":
        nums = [
            int(m.group(1)) for m in re.finditer(r"(?im)^\s*\**SECTION (\d+)\**\s*$", t)
        ]
        return nums == list(range(1, spec["n"] + 1))
    if k == "start_end":
        w = pn.words(t)
        return (
            bool(w) and w[0] == spec["start"] and w[-1].lower() == spec["end"].lower()
        )
    if k == "placeholders":
        return len(re.findall(r"\[[^\]\n]+\]", t)) >= spec["n"]
    if k == "n_lines":
        return len(_lines(t)) == spec["n"]
    if k == "bullets_then_end":
        ls = _lines(t)
        bl = [ln for ln in ls if ln.lstrip().startswith("- ")]
        return (
            len(bl) == spec["n"]
            and not ls[-1].lstrip().startswith("- ")
            and ls[-1].rstrip(" .!?\"'*").endswith(spec["text"].rstrip(" .!?"))
        )
    return pn.check_if(spec, text)


# ---- building -------------------------------------------------------------------------------------------------------------
def build_gsm(accel_items, src=GSM_SRC):
    rows = [
        json.loads(ln)
        for ln in _Path(src).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    used = {it["idx"] for it in accel_items if it["section"] == "gsm8k"}
    pool = [i for i in range(len(rows)) if i not in used]
    out = []
    for i in random.Random(SEED_GSM).sample(pool, N["gsm8k"]):
        out.append(
            dict(
                id=f"gsm8k:{i}",
                section="gsm8k",
                set="gsm8k",
                idx=i,
                max_tokens=CAPS["gsm8k"],
                gold=rows[i]["answer"],
                messages=[
                    {"role": "system", "content": pn.GSM_SYS},
                    {"role": "user", "content": rows[i]["question"]},
                ],
            )
        )
    return out


def build_if(accel_items):
    out = [
        dict(it, id="ifeval:" + str(it["idx"]))
        for it in accel_items
        if it["section"] == "ifeval"
    ]
    rng = random.Random(SEED_IF)
    topics = rng.sample(TOPICS, len(IF_TEMPLATES))
    for j, (tpl, topic) in enumerate(zip(IF_TEMPLATES, topics)):
        prompt, spec = tpl(rng, topic)
        out.append(
            dict(
                id=f"ifeval:G{j}",
                section="ifeval",
                set="ifeval",
                idx=f"G{j}",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=CAPS["ifeval"],
                check=spec,
            )
        )
    return out


def build_chains(D=None):
    D = D or relay_data_mod()
    _train, test = D.build_chains()
    rng = random.Random(SEED_CHAIN)
    out = []
    for k, n in CHAIN_DEPTHS.items():
        for it in rng.sample([x for x in test if x["k"] == k], n):
            q = it["messages"][-1]["content"]
            out.append(
                dict(
                    id=f"chain:{it['id']}",
                    section="chain",
                    set="chain",
                    idx=it["id"],
                    depth=k,
                    max_tokens=CAPS["chain"],
                    gold="#### " + it["answer"],
                    messages=[
                        {"role": "system", "content": CHAIN_SYS},
                        {"role": "user", "content": q},
                    ],
                )
            )
    return out


def build_recall(accel_items):
    rec = [it for it in accel_items if it["section"] == "recall"]
    out = []
    for cls, n in (("right", 10), ("wrong", 5), ("abstain", 5)):
        pool = [it for it in rec if it["stock_class"] == cls]
        out += random.Random(SEED_RECALL).sample(pool, n)
    return out


def build(accel_panel_path=None):
    accel_items = pn.load_panel(accel_panel_path or pn.PANEL)
    items = (
        build_gsm(accel_items)
        + build_if(accel_items)
        + build_chains()
        + [it for it in accel_items if it["section"] == "refusal"]
        + build_recall(accel_items)
        + [it for it in accel_items if it["section"] == "fluency"]
    )
    return items


def sources_note():
    return (
        "generated by relay/panel_reason.py --build; do not edit. Test splits only: GSM8K test, relay chains test (depths 3-5), "
        "SimpleQA/TriviaQA screen items, IF/refusal/fluency from the loopaccel panel and generated templates."
    )


def load_panel(path=PANEL):
    return json.loads(_Path(path).read_text(encoding="utf-8"))["items"]


def sizes(items):
    return {s: sum(1 for it in items if it["section"] == s) for s in SECTIONS}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args(argv)
    if a.build:
        items = build()
        with open(PANEL, "w", encoding="utf-8", newline="\n") as f:
            json.dump(
                {"note": sources_note(), "items": items},
                f,
                ensure_ascii=False,
                indent=1,
            )
            f.write("\n")
    items = load_panel()
    print(sizes(items), "total", len(items))
    return 0


if __name__ == "__main__":
    sys.exit(main())
