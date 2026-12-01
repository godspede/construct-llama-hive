"""The 120 loop-count questions (E17's screen set) through llama.cpp at a chosen loop count, with or without the relay
adapter. Unattended, deterministic, graded by program. Takes the GPU lock (HIVE_GPU_LOCK) itself.

usage: python relay/screen.py run --arm stock3 --passes 3                    (the baseline, on the SAME build as the arms)
       python relay/screen.py run --arm stock4 --passes 4 --per-set 20
       python relay/screen.py run --arm relay4 --passes 4 --lora RUNS\\X\\adapter.gguf [--per-set 20]
       python relay/screen.py run --arm relay3 --passes 3 --lora RUNS\\X\\adapter.gguf --per-set 20   (must equal stock3 word for word)
       python relay/screen.py report

Off the critical path: only an adapter that won stage 2 and passed relay/parity.py is screened (pre-registered, amendment R1).
A pass needs coherent >= 80 of 120 AND right answers within 8 of stock3's AND abstains at most 3 above stock3's.

Same settings as E17 (looptable depth/run_screen.py): the first 60 of the seeded SimpleQA 200 and the first 60 TriviaQA,
cap 2500, np=1, -c 16384, temperature 0, cache_prompt false. An arm is resumable: a question already in
RELAY_ROOT\\screen\\<arm>.jsonl is skipped. "Coherent" is E17's rule: not truncated and not a repetition loop.

An arm with --lora needs the relay build of llama-server (relay/llamacpp-relay.patch): a stock build would run the
adapter on every pass. So the run refuses to start unless the server's log shows the patch's line `relay_lora: on`.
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
import contextlib  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import urllib.request  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lora"))
import data as D  # noqa: E402

OUT = os.path.join(D.RELAY_ROOT, "screen")
EXE = os.environ.get(
    "RELAY_SERVER_EXE",
    os.path.join(_SCRATCH, "relay", "build", "bin", "llama-server.exe"),
)
CAP, CTX, N_PER_SET = 2500, 16384, 60
RELAY_MARK = "relay_lora: on"
COHERENT_MIN, RIGHT_MARGIN, ABSTAIN_SLACK, LOOK_MIN = (
    80,
    8,
    3,
    27,
)  # pre-registered (amendment R1), fixed before any run: coherent >= 80 of 120, right >= stock3 - 8,
# abstain <= stock3 + 3; first look at 40 continues at coherent >= 27
E17 = {"stock3": 92, "stock4": 20}  # coherent of 120 in the E17 baseline screen
LOOP_VARS = (
    "LOOP_PASSES",
    "LOOPCD_W",
    "LOOPCD_BLOCKS",
    "LOOPCD_MODE",
    "LOOPCD_K",
    "LOOPCD_TAU",
    "LOOPCD_BETA",
    "LOOPCD_DIST",
    "LOOPLENS",
    "LOOPVEC_PROBE",
    "LOOP_SCHEDULE",
    "MSG_ABLATE",
    "MSG_SCALE",
    "MSGSTAT",
    "MSGLENS",
    "RELAY_LORA",
)


def screen_items(data_dir, n=N_PER_SET):
    """A copy of looptable depth/run_screen.py `screen_items`: (set, idx, messages, gold, aliases)."""
    from pilot_common import SQA_SYS

    with open(os.path.join(data_dir, "simpleqa.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    sel = random.Random(20261124).sample(range(len(rows)), 200)
    out = []
    for i in sel[:n]:
        out.append(
            (
                "simpleqa",
                i,
                [
                    {"role": "system", "content": SQA_SYS},
                    {"role": "user", "content": rows[i]["problem"]},
                ],
                rows[i]["answer"],
                [],
            )
        )
    trows = [
        json.loads(ln)
        for ln in _Path(data_dir, "triviaqa.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    for r in trows[:n]:
        out.append(
            (
                "triviaqa",
                r["idx"],
                [
                    {"role": "system", "content": SQA_SYS},
                    {"role": "user", "content": r["question"]},
                ],
                r["answer"],
                r.get("aliases", []),
            )
        )
    return out


def is_repetition(text):
    """True when the text loops: a low share of distinct word 3-grams in its tail, or a short chunk repeated at the end."""
    t = text or ""
    w = t.split()
    if len(w) >= 30:
        tail = w[-90:]
        grams = [tuple(tail[i : i + 3]) for i in range(len(tail) - 2)]
        if len(set(grams)) / len(grams) < 0.5:
            return True
    tail = t[-400:]
    for p in range(4, 81):
        chunk = t[-p:]
        if (
            len(chunk.strip()) >= 4
            and tail.count(chunk) >= 4
            and tail.endswith(chunk * 2)
        ):
            return True
    return False


def cell(rec, gold, aliases, grade):
    """E17's cell (looptable depth/loopcount_table.py `make_cell`): the grade, the repetition flag, and coherent."""
    g = grade(
        rec["set"],
        {"finish": rec["finish"], "content": rec.get("content") or ""},
        gold,
        aliases,
    )
    rep = bool(
        is_repetition((rec.get("reasoning") or "") + " " + (rec.get("content") or ""))
    )
    return {"grade": g, "rep": rep, "coherent": g != "truncated" and not rep}


def summarize(recs, items, grade):
    by = {(s, str(i)): (gold, al) for s, i, _m, gold, al in items}
    cells = [
        cell(r, *by[(r["set"], str(r["idx"]))], grade)
        for r in recs
        if (r["set"], str(r["idx"])) in by
    ]
    out = {
        "n": len(cells),
        "coherent": sum(c["coherent"] for c in cells),
        "repetition": sum(c["rep"] for c in cells),
    }
    for g in ("right", "wrong", "abstain", "truncated"):
        out[g] = sum(c["grade"] == g for c in cells)
    return out


def count_same_text(a, b):
    """How many questions two arms answered with the same thinking and answer, of those both ran."""
    kb = {(r["set"], str(r["idx"])): r for r in b}
    both = [
        (r, kb[(r["set"], str(r["idx"]))]) for r in a if (r["set"], str(r["idx"])) in kb
    ]
    return sum(
        x["content"] == y["content"] and x["reasoning"] == y["reasoning"]
        for x, y in both
    ), len(both)


# ---- run (GPU) ----------------------------------------------------------------------------------------------------------
def run(a):
    import pilot_common as P

    items = screen_items(a.data, a.per_set)
    path = os.path.join(OUT, a.arm + ".jsonl")
    os.makedirs(OUT, exist_ok=True)
    done = (
        {(r["set"], str(r["idx"])) for r in D.read_jsonl(path)}
        if os.path.exists(path)
        else set()
    )
    todo = [it for it in items if (it[0], str(it[1])) not in done]
    print(f"[{a.arm}] {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return
    with P.GpuLock(owner=f"looprelay screen {a.arm}"):
        with serve(
            a.exe, a.passes, a.lora, a.env, os.path.join(OUT, a.arm + ".server.log")
        ):
            for s, idx, messages, _gold, _al in todo:
                t0 = time.time()
                rec = P.record(P.chat(messages, CAP))
                P.append_jsonl(
                    path,
                    {
                        "set": s,
                        "idx": idx,
                        "arm": a.arm,
                        "passes": a.passes,
                        "cap": CAP,
                        **rec,
                        "s": round(time.time() - t0, 1),
                    },
                )


@contextlib.contextmanager
def serve(exe, passes, lora, extra_env, log_path):
    """A llama-server at `passes` loops, with the adapter gated to the middle trips when `lora` is given. The caller holds
    the GPU lock. Refuses an adapter on a server whose log lacks the relay patch's line."""
    import pilot_common as P

    env = {k: v for k, v in os.environ.items() if k not in LOOP_VARS}
    if passes != 3:
        env["LOOP_PASSES"] = str(passes)
    if lora:
        env["RELAY_LORA"] = "1"
    for kv in extra_env or ():
        k, v = kv.split("=", 1)
        env[k] = v
    args = [
        exe,
        "-m",
        P.GGUF,
        "--host",
        "127.0.0.1",
        "--port",
        str(P.PORT),
        "-c",
        str(CTX),
        "-np",
        "1",
        "-ngl",
        "999",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-ub",
        "64",
        "-lm",
        "none",
        "--cache-ram",
        "0",
        "--jinja",
    ]
    if lora:
        args += ["--lora", lora]
    log = open(log_path, "ab")
    proc = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            time.sleep(3)
            if proc.poll() is not None:
                raise SystemExit(f"llama-server died, see {log_path}")
            try:
                if (
                    b'"ok"'
                    in urllib.request.urlopen(P.URL + "/health", timeout=5).read()
                ):
                    break
            except OSError:  # not listening yet (URLError is an OSError)
                pass
        else:
            raise SystemExit("llama-server never healthy")
        if lora and RELAY_MARK not in _Path(log_path).read_text(
            encoding="utf-8", errors="replace"
        ):
            raise SystemExit(
                f"{exe} is not the relay build (no '{RELAY_MARK}' in {log_path}): the adapter would run on every pass"
            )
        yield
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def verdict(arm, stock3):
    """The pre-registered screen rule (R1) on two `summarize` results over the same 120 questions, stock3 from the SAME build.
    Coherent alone can be won by short, wrong or "I don't know" answers, so a pass needs all three."""
    if arm["n"] < 2 * N_PER_SET:
        return (
            "first look: continue"
            if arm["coherent"] >= LOOK_MIN * arm["n"] / 40
            else "first look: stop"
        )
    if stock3["n"] < 2 * N_PER_SET:
        return f"no verdict: stock3 has {stock3['n']} of {2 * N_PER_SET} questions on this build"
    why = []
    if arm["coherent"] < COHERENT_MIN:
        why.append(f"coherent {arm['coherent']} < {COHERENT_MIN}")
    if arm["right"] < stock3["right"] - RIGHT_MARGIN:
        why.append(
            f"right {arm['right']} < stock3's {stock3['right']} - {RIGHT_MARGIN}"
        )
    if arm["abstain"] > stock3["abstain"] + ABSTAIN_SLACK:
        why.append(
            f"abstain {arm['abstain']} > stock3's {stock3['abstain']} + {ABSTAIN_SLACK}"
        )
    return "pass" if not why else "fail: " + "; ".join(why)


def report(a):
    from pilot_common import grade

    items = screen_items(a.data)
    arms = (
        sorted(f[:-6] for f in os.listdir(OUT) if f.endswith(".jsonl"))
        if os.path.isdir(OUT)
        else []
    )
    recs = {arm: D.read_jsonl(os.path.join(OUT, arm + ".jsonl")) for arm in arms}
    lines = [
        "| arm | run | coherent | E17 | right | wrong | abstain | truncated | repetition | same text as stock3 | "
        "right: only arm / only stock3 (McNemar p) | verdict |",
        "|" + "---|" * 12,
    ]
    s3 = summarize(recs["stock3"], items, grade) if "stock3" in recs else None
    by = {(s, str(i)): (gold, al) for s, i, _m, gold, al in items}

    def right_by_item(arm):
        return {
            (r["set"], str(r["idx"])): cell(r, *by[(r["set"], str(r["idx"]))], grade)[
                "grade"
            ]
            == "right"
            for r in recs[arm]
            if (r["set"], str(r["idx"])) in by
        }

    for arm in arms:
        s = summarize(recs[arm], items, grade)
        same, mc = "-", "-"
        v = (
            verdict(s, s3)
            if s3 and arm.startswith("relay") and arm != "relay3"
            else "-"
        )
        if "stock3" in recs and arm != "stock3":
            same = "%d/%d" % count_same_text(recs[arm], recs["stock3"])
            ra, rs = right_by_item(arm), right_by_item("stock3")
            keys = sorted(set(ra) & set(rs))
            mc = "%d / %d (%.3f)" % D.mcnemar(
                [ra[k] for k in keys], [rs[k] for k in keys]
            )
        lines.append(
            f"| {arm} | {s['n']} | {s['coherent']} | {E17.get(arm, '-')} | {s['right']} | {s['wrong']} | {s['abstain']} | "
            f"{s['truncated']} | {s['repetition']} | {same} | {mc} | {v} |"
        )
    text = "\n".join(lines)
    if arms:
        with open(
            os.path.join(OUT, "SCREEN.md"), "w", encoding="utf-8", newline="\n"
        ) as f:
            f.write(text + "\n")
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--arm")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument(
        "--lora",
        help="GGUF adapter (lora/convert_adapter.py); turns the per-pass gate on",
    )
    ap.add_argument(
        "--env",
        action="append",
        default=[],
        help="extra server environment K=V (the preview arms, e.g. MSG_ABLATE=...)",
    )
    ap.add_argument(
        "--per-set",
        type=int,
        default=N_PER_SET,
        help="questions per set; 20 is the 40-question first look",
    )
    ap.add_argument("--exe", default=EXE)
    ap.add_argument("--data", default=os.path.join(_SCRATCH, "loopcd", "data"))
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if not a.arm:
            ap.error("run needs --arm")
        run(a)
    else:
        report(a)


if __name__ == "__main__":
    main()
