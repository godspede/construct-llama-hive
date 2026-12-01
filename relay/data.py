"""Relay data, all built by program (no LLM grades anything):

  chains       stage 2's task: reversed arithmetic chains answered with the number only. Depth k = the number of serial steps
               the answer needs; the statements come last-first, so reading left to right resolves nothing early.
  transcripts  training text: the stock model's own default-effort replies (thinking + answer) to prompts that are in no
               campaign eval set (the pilot's prompts.jsonl); capped replies are kept. GPU: starts a llama-server under
               the GPU lock. The puzzle and the previews do not use these: they read `replay_items` (loopmsg's transcripts).
  gsm          GSM8K as answer-only items ({question, answer "... #### n"} rows). From the test split on disk it is a
               transfer eval for evals.py chains (never trained on); a train split, if the operator supplies one, could train.

usage: python relay/data.py chains [--out DIR]
       python relay/data.py transcripts [--n 200] [--cap 1024]          (GPU)
       python relay/data.py gsm --src <HIVE_SCRATCH_ROOT>\\loopcd\\data\\gsm8k_test.jsonl [--out DIR]
Files land in RELAY_ROOT\\data (default <HIVE_SCRATCH_ROOT>\\relay\\data).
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
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import zlib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lora"))

RELAY_ROOT = os.environ.get("RELAY_ROOT", os.path.join(_SCRATCH, r"relay"))
DATA = os.path.join(RELAY_ROOT, "data")
SEED = 20261125
CHAIN_SYS = "Reply with the final number only. No words, no working."
TRAIN_DEPTHS, TEST_DEPTHS = (2, 3, 4, 5), (1, 2, 3, 4, 5, 6)
N_TRAIN_PER_DEPTH, N_TEST_PER_DEPTH = 300, 60
NAMES = "abcdefghjkmnpqrstuvwxyz"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


# ---- chains -------------------------------------------------------------------------------------------------------------
def chain_item(rng, k):
    """One chain of k steps over k+1 variables, values kept in 0..999. The text lists the last statement first."""
    names = rng.sample(NAMES, k + 1)
    val = rng.randint(2, 9)
    lines = [f"{names[0]} = {val}"]
    for i in range(1, k + 1):
        while True:
            op, c = rng.choice("+-*"), rng.randint(2, 9)
            new = val + c if op == "+" else val - c if op == "-" else val * c
            if 0 <= new <= 999:
                break
        lines.append(f"{names[i]} = {names[i - 1]} {op} {c}")
        val = new
    text = ". ".join(reversed(lines)) + f". What is {names[k]}?"
    return {
        "k": k,
        "messages": [
            {"role": "system", "content": CHAIN_SYS},
            {"role": "user", "content": text},
        ],
        "answer": str(val),
        "target": str(val),
    }


def build_chains(seed=SEED):
    """(train, test): disjoint by question text; test also holds depths the training never saw (1 and 6)."""
    rng = random.Random(seed)
    seen, test, train = set(), [], []
    for split, depths, n, out in (
        ("test", TEST_DEPTHS, N_TEST_PER_DEPTH, test),
        ("train", TRAIN_DEPTHS, N_TRAIN_PER_DEPTH, train),
    ):
        for k in depths:
            got = 0
            while got < n:
                it = chain_item(rng, k)
                q = it["messages"][-1]["content"]
                if q in seen:
                    continue
                seen.add(q)
                out.append(dict(it, id=f"{split}-k{k}-{got}", split=split))
                got += 1
    return train, test


NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def number_of(text):
    """The first number in a reply, commas dropped, a trailing .0 dropped; None when there is none."""
    m = NUM.search(text or "")
    if not m:
        return None
    s = m.group(0).replace(",", "")
    return s[:-2] if s.endswith(".0") else s


def answer_ok(reply, answer):
    return number_of(reply) == number_of(answer)


def mcnemar(a_ok, b_ok):
    """Exact two-sided McNemar on paired right/wrong lists: (only a right, only b right, p)."""
    from math import comb

    b = sum(x and not y for x, y in zip(a_ok, b_ok))
    c = sum(y and not x for x, y in zip(a_ok, b_ok))
    n = b + c
    p = (
        1.0
        if n == 0
        else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)
    )
    return b, c, p


# ---- GSM8K answer-only (optional) --------------------------------------------------------------------------------------------
def build_gsm(src, exclude_questions=()):
    ex = {q.strip() for q in exclude_questions}
    out = []
    for i, r in enumerate(read_jsonl(src)):
        if r["question"].strip() in ex or "####" not in r["answer"]:
            continue
        ans = number_of(r["answer"].rsplit("####", 1)[1])
        if ans is None:
            continue
        out.append(
            {
                "id": f"gsm-{i}",
                "k": 0,
                "messages": [
                    {"role": "system", "content": CHAIN_SYS},
                    {"role": "user", "content": r["question"]},
                ],
                "answer": ans,
                "target": ans,
                "split": "train",
            }
        )
    return out


# ---- encoding -----------------------------------------------------------------------------------------------------------
def encode(tok, messages, reply=None, reasoning=None, effort=None):
    """(ids, n_prompt). effort None = the template's default (0.9), "none" = answer-only. With a reply, ids = prompt + the
    assistant turn as the template renders it (its thinking block first when `reasoning` is given)."""
    kw = {} if effort is None else {"reasoning_effort": effort}
    prompt = tok.apply_chat_template(messages, tokenize=False, **kw)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    if reply is None:
        return p_ids, len(p_ids)
    turn = {"role": "assistant", "content": reply}
    if reasoning:
        turn["reasoning_content"] = reasoning
    full = tok.apply_chat_template(messages + [turn], tokenize=False, **kw)
    if not full.startswith(prompt):
        raise ValueError(
            "the template renders the prompt differently with an assistant turn"
        )
    return p_ids + tok(full[len(prompt) :], add_special_tokens=False)["input_ids"], len(
        p_ids
    )


def answer_prefix(tok, messages, effort="none"):
    """Prompt ids plus the forced start of an answer-only turn (up to and including <|content_text|>), so every arm, stock
    included, must answer without a thinking block."""
    ids, n_prompt = encode(tok, messages, "0", effort=effort)
    mark = tok.convert_tokens_to_ids("<|content_text|>")
    for i in range(n_prompt, len(ids)):
        if ids[i] == mark:
            return ids[: i + 1]
    raise ValueError("no <|content_text|> in the rendered assistant turn")


def held_out(pid):
    """One transcript in five is never trained on: the puzzle statistics and the previews are scored on those."""
    return zlib.crc32(str(pid).encode()) % 5 == 0


def encode_file(tok, path, kind, limit=None, max_len=None, split=None):
    """kind "task": {messages, target} at effort none. kind "transcript": {messages, reasoning, content} at the default effort.
    split "train" | "held" keeps that side of `held_out` (transcripts only); None keeps every row."""
    out = []
    rows = read_jsonl(path)
    if split is not None:
        rows = sorted(
            (r for r in rows if held_out(r["pid"]) == (split == "held")),
            key=lambda r: str(r["pid"]),
        )
    for r in rows[:limit]:
        if kind == "task":
            ids, n = encode(tok, r["messages"], r["target"], effort="none")
        else:
            ids, n = encode(
                tok, r["messages"], r["content"], reasoning=r.get("reasoning") or None
            )
            if (
                r.get("finish") == "length"
            ):  # a capped reply: drop the turn end the template added
                ids = ids[: n + r["n_pred"]]
        if max_len and len(ids) > max_len:
            ids = ids[:max_len]
        if len(ids) > n:
            out.append((ids, n))
    return out


REPLAY_DUMP = os.environ.get(
    "RELAY_REPLAY_DUMP", os.path.join(_SCRATCH, "loopmsg", "dump")
)
STOCK_RUNS = os.environ.get(
    "RELAY_STOCK_RUNS", str(_REPO_ROOT.parent / "looplens" / "results")
)


def replay_items(tok, dump=REPLAY_DUMP, runs=STOCK_RUNS, max_len=None):
    """The transcripts loopmsg replayed for MSGSTAT (its dump's meta.jsonl), rebuilt as token ids from the stock replies on
    record (looplens run_{simpleqa,triviaqa}.jsonl), so the statistics here are on MSGSTAT's own text and nothing is
    generated. A transcript is kept only when its prompt length equals the dump's n_prompt and its reply covers the dump's
    n_gen tokens; it is then cut to exactly n_prompt + n_gen (a capped reply has no end of turn). These questions are eval
    questions: use them for the puzzle and the previews, never for training.
    Returns (items [(ids, n_prompt)], metas [{set, idx, cls, n_gen}], report {kept, no_source, prompt_differs, reply_short})."""
    from pilot_common import SQA_SYS

    src = {
        (r["set"], str(r["idx"])): r
        for name in ("simpleqa", "triviaqa")
        for r in read_jsonl(os.path.join(runs, f"run_{name}.jsonl"))
    }
    items, metas, rep = (
        [],
        [],
        {"kept": 0, "no_source": 0, "prompt_differs": 0, "reply_short": 0},
    )
    for m in read_jsonl(os.path.join(dump, "meta.jsonl")):
        r = src.get((m["set"], str(m["idx"])))
        if r is None:
            rep["no_source"] += 1
            continue
        messages = [
            {"role": "system", "content": SQA_SYS},
            {"role": "user", "content": r["prompt"]},
        ]
        ids, n_prompt = encode(
            tok, messages, r["content"], reasoning=r.get("reasoning") or None
        )
        if n_prompt != m["n_prompt"]:
            rep["prompt_differs"] += 1
            continue
        if len(ids) - n_prompt < m["n_gen"]:
            rep["reply_short"] += 1
            continue
        ids = ids[: n_prompt + m["n_gen"]]
        if max_len:
            ids = ids[:max_len]
        items.append((ids, n_prompt))
        metas.append(
            {"set": m["set"], "idx": m["idx"], "cls": m["cls"], "n_gen": m["n_gen"]}
        )
        rep["kept"] += 1
    return items, metas, rep


def fake_items(n, seed, vocab=300, lo=8, hi=24):
    """Random token sequences for the CPU pipeline run: [(ids, n_prompt)]."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        L = rng.randint(lo, hi)
        out.append(
            ([rng.randint(1, vocab - 1) for _ in range(L)], rng.randint(2, L - 3))
        )
    return out


# ---- transcripts (GPU) ------------------------------------------------------------------------------------------------
def make_transcripts(n, cap, out_path):
    from concurrent.futures import ThreadPoolExecutor
    import pilot_common as P

    prompts = [
        p
        for p in P.read_jsonl(os.path.join(P.DATA, "prompts.jsonl"))
        if p["split"] in ("t1_train", "kl")
    ][:n]
    done = (
        {r["pid"] for r in read_jsonl(out_path)} if os.path.exists(out_path) else set()
    )
    todo = [p for p in prompts if p["pid"] not in done]
    print(f"{len(done)} done, {len(todo)} to generate", flush=True)
    if not todo:
        return
    os.makedirs(os.path.join(RELAY_ROOT, "logs"), exist_ok=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    def one(p):
        r = P.record(P.chat(p["messages"], cap))
        # a capped reply is kept: long reasoning is where extra loops fail, and teacher-forced text needs no end of turn
        if (r["content"] + r["reasoning"]).strip():
            P.append_jsonl(
                out_path,
                {
                    "pid": p["pid"],
                    "messages": p["messages"],
                    "reasoning": r["reasoning"],
                    "content": r["content"],
                    "n_pred": r["n_pred"],
                    "finish": r["finish"],
                },
            )

    with P.GpuLock(owner="looprelay transcripts"):
        with P.Server(
            os.path.join(RELAY_ROOT, "logs", "server_transcripts.log"), np_=4, ctx=32768
        ):
            with ThreadPoolExecutor(
                4
            ) as ex:  # training text, not a scored arm, so np=4 is fine
                list(ex.map(one, todo))
    n_rows = len(read_jsonl(out_path)) if os.path.exists(out_path) else 0
    print(f"{n_rows} transcripts in {out_path}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("chains", "transcripts", "gsm"))
    ap.add_argument("--out", default=DATA)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--src")
    a = ap.parse_args(argv)
    if a.cmd == "chains":
        train, test = build_chains()
        write_jsonl(os.path.join(a.out, "chains_train.jsonl"), train)
        write_jsonl(os.path.join(a.out, "chains_test.jsonl"), test)
        print(f"chains: {len(train)} train, {len(test)} test in {a.out}")
    elif a.cmd == "gsm":
        rows = build_gsm(a.src)
        write_jsonl(os.path.join(a.out, "gsm_answer_only.jsonl"), rows)
        print(f"gsm: {len(rows)} answer-only items")
    else:
        make_transcripts(a.n, a.cap, os.path.join(a.out, "transcripts.jsonl"))


if __name__ == "__main__":
    main()
