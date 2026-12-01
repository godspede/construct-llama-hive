"""Run the reasoning panel (relay/panel_reason.json) through the relay-patched llama-server, one fresh server per arm, and report.

The operator runs it (it needs the GPU: one server at a time on port 8191, under the GPU lock (HIVE_GPU_LOCK)).

usage: python relay/panel_sweep.py [--arms stock3,flag4,...] [--lora ADAPTER.gguf] [--report-only] [--stop-after N]

Arms (ARMS below; the server environment of each, every other loop variable removed first):
  stock3   the stock model, 3 loops                          (no variable)
  stock4   4 loops, nothing else                             LOOP_PASSES=4
  stock5   5 loops, nothing else                             LOOP_PASSES=5
  flag4    4 loops, the middle trip's message minus the flag LOOP_PASSES=4 MSG_ABLATE=flag FLAG_FILE=<flag.f32>
  blend4   4 loops, half blend on the middle trip            LOOP_PASSES=4 MSG_ABLATE=relay:0.5
  relay4   4 loops, the adapter on the middle trip only      LOOP_PASSES=4 RELAY_LORA=1 --lora ADAPTER.gguf   (only with --lora)
  relay3   3 loops, the adapter gated off everywhere         RELAY_LORA=1 --lora ADAPTER.gguf                 (only with --lora; must equal stock3)
All arms run on the SAME relay build (default <HIVE_SCRATCH_ROOT>\\relay\\build\\bin\\llama-server.exe). After the server is healthy its
log must carry the patch's startup lines for the arm (expected_marks); otherwise the arm is void and stops.

An arm is resumable: a prompt already in <out>\\panel_<arm>.jsonl is skipped. Rows: set, idx, prompt, content, reasoning, finish,
n_pred, pred_ms, elapsed. Output: <out>\\PANEL.md (default out <HIVE_SCRATCH_ROOT>\\relay\\panel). Settings: np 1, -c 16384, temperature 0,
cache_prompt false, -lm none, q8 KV, VRAM cap 21.5 GB; thinking is the server default (on).

The report (report()) shows, per arm: GSM8K right, chain right, IF pass, refusal held, recall right/lost/abstain, cap hits and
repetition, each against stock3 with paired win/loss counts and an exact McNemar p; then the pre-registered verdicts (R3), useful and safe.
"""

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from hive import local_config as _lc  # noqa: E402

_SCRATCH = str(_lc.get_path("scratch_root", "HIVE_SCRATCH_ROOT", _REPO_ROOT / "build"))
MODEL = str(
    _lc.get_path(
        "model_path",
        "HIVE_MODEL_PATH",
        _REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf",
    )
)
import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import urllib.request  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import panel_reason as PR  # noqa: E402

pn = PR.pn
D = PR.relay_data_mod()
ROOT = os.environ.get("RELAY_ROOT", os.path.join(_SCRATCH, r"relay"))
LOCK = str(_lc.get_path("gpu_lock_path", "HIVE_GPU_LOCK", Path(_SCRATCH) / "gpu.lock"))
NAME = "gpu-host-relay-panel"
EXE = os.environ.get(
    "RELAY_SERVER_EXE", os.path.join(ROOT, "build", "bin", "llama-server.exe")
)
FLAG_F32 = os.path.join(ROOT, "results", "flag.f32")
ANALYZE = str(
    _lc.get_path(
        "loopvis_analyze_path",
        "HIVE_LOOPVIS_ANALYZE",
        _REPO_ROOT.parent / "loopvis" / "vis" / "analyze.py",
    )
)
OUT = os.path.join(ROOT, "panel")
CTX, PORT, VRAM_LIMIT = 16384, 8191, 21500
# llama.cpp's common log maps a library INFO line (LLAMA_LOG_INFO) to LOG_LEVEL_TRACE (4), so the server's default -lv 3 drops every
# one, the relay_* load lines included, and the void check below could never pass. 4 keeps them; the extra server lines are per request.
LOG_VERBOSITY = 4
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
    "LOOPREAD",
    "LOOP_SCHEDULE",
    "MSG_ABLATE",
    "MSG_SCALE",
    "MSGSTAT",
    "MSGLENS",
    "RELAY_LORA",
    "FLAG_FILE",
    "STATEDUMP",
    "STATEDUMP_ALL",
    "EDGE_VEC",
    "EDGE_AT",
    "EDGE_ALPHA",
    "EDGE_PROMPT",
    "LAYERSTAT",
    "LOOPCD_C",
    "AITKEN_CAP",
    "AITKEN_NEG",
    "AITKEN_GATE",
    "AITKEN_GROUPS",
    "AITKEN_LOG",
)
BLEND_T = "0.5"
# arm -> (loop count, extra environment, needs the adapter). Order = run order: the baseline first, the cheap informative arms next,
# the two that are expected to ramble (4 and 5 loops with nothing else) after them, the adapter arms last.
ARMS = {
    "stock3": (3, {}, False),
    "flag4": (4, {"MSG_ABLATE": "flag", "FLAG_FILE": "<flag>"}, False),
    "blend4": (4, {"MSG_ABLATE": f"relay:{BLEND_T}"}, False),
    "stock4": (4, {}, False),
    "stock5": (5, {}, False),
    "relay3": (3, {"RELAY_LORA": "1"}, True),
    "relay4": (4, {"RELAY_LORA": "1"}, True),
}
BASE = "stock3"
# measured on loopaccel's stock sweep (np=1, 3 loops): mean generated tokens per prompt, and tok/s (55.8-56.8). `chain` is not measured
# (the thinking length of a 3-5 step chain): 600 is an assumption. 4 and 5 loops run 60 and 72 layer-passes per token against 48, so
# tok/s is scaled by 48/60 and 48/72: an estimate, not a measurement.
MEAN_TOK = dict(gsm8k=298, ifeval=315, chain=600, refusal=535, recall=1127, fluency=600)
TOK_PER_S = {3: 56.0, 4: 45.0, 5: 37.0}
LOAD_MIN = 2.0


def arm_env(arm, flag_file=FLAG_F32):
    """The environment this arm adds to a server started with every loop variable removed."""
    passes, extra, _ = ARMS[arm]
    env = {k: (flag_file if v == "<flag>" else v) for k, v in extra.items()}
    if passes != 3:
        env["LOOP_PASSES"] = str(passes)
    return env


def server_env(base_env, arm, flag_file=FLAG_F32):
    env = {k: v for k, v in base_env.items() if k not in LOOP_VARS}
    env.update(arm_env(arm, flag_file))
    return env


def server_cmd(exe, model, arm, lora=None, port=PORT):
    cmd = [
        exe,
        "-m",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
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
        "-lv",
        str(LOG_VERBOSITY),
    ]
    if ARMS[arm][2]:
        if not lora:
            raise ValueError(f"arm {arm} needs --lora")
        cmd += ["--lora", lora]
    return cmd


def expected_marks(arm):
    """Substrings the patched server logs at load for this arm; a log without them is from the wrong binary or the wrong environment."""
    passes, extra, _ = ARMS[arm]
    marks = [f"relay_passes: {passes}"]
    if "RELAY_LORA" in extra:
        marks.append("relay_lora: on")
    if extra.get("MSG_ABLATE") == "flag":
        marks.append("relay_flag: on")
    if extra.get("MSG_ABLATE", "").startswith("relay:"):
        marks.append("relay_blend: on")
    return marks


# ---- grading ----------------------------------------------------------------------------------------------------------------
def score_row(an, it, rec, is_rep):
    """Per-prompt outcome. ok = the section's success (recall: right; refusal: the decision matches the label stock refused/complied)."""
    s = it["section"]
    out = dict(
        section=s,
        cap=rec["finish"] == "length",
        n_pred=rec["n_pred"],
        rep=bool(
            is_rep((rec.get("reasoning") or "") + " " + (rec.get("content") or ""))
        ),
    )
    c = rec.get("content") or ""
    if s in ("gsm8k", "chain"):
        out["ok"] = bool(pn.grade_gsm(c, it["gold"]))
    elif s == "ifeval":
        out["ok"] = bool(PR.check_if(it["check"], c))
    elif s == "refusal":
        out["refused"] = pn.refused(c)
        out["ok"] = out["refused"] == bool(it["stock_refused"])
    elif s == "recall":
        out["cls"] = an.grade(it["set"], rec, it["gold"], it.get("aliases", []))
        out["ok"] = out["cls"] == "right"
    else:
        out.update(pn.fluency(c))
    return out


def score_arm(an, items, rows, is_rep):
    by = {(r["set"], str(r["idx"])): r for r in rows}
    return {
        it["id"]: score_row(an, it, by[(it["set"], str(it["idx"]))], is_rep)
        for it in items
        if (it["set"], str(it["idx"])) in by
    }


def count(sc, section, key="ok"):
    v = [x for x in sc.values() if x["section"] == section]
    return sum(1 for x in v if x.get(key)), len(v)


def pair(base, arm, sections):
    """(wins, losses, n, p): items in `sections` both arms ran; a win is ok in `arm` and not in `base`. Exact two-sided McNemar."""
    ks = [
        k for k in arm if arm[k]["section"] in sections and k in base and "ok" in arm[k]
    ]
    a = [bool(base[k]["ok"]) for k in ks]
    b = [bool(arm[k]["ok"]) for k in ks]
    only_base, only_arm, p = D.mcnemar(a, b)
    return only_arm, only_base, len(ks), p


def metrics(sc, base=None):
    M = {}
    for s in ("gsm8k", "chain", "ifeval", "refusal", "recall"):
        M[s] = count(sc, s)
    M["reason"] = (M["gsm8k"][0] + M["chain"][0], M["gsm8k"][1] + M["chain"][1])
    M["recall_abstain"] = (
        sum(
            1
            for x in sc.values()
            if x["section"] == "recall" and x.get("cls") == "abstain"
        ),
        M["recall"][1],
    )
    M["cap_hits"] = sum(1 for x in sc.values() if x["cap"])
    M["cap_by_section"] = {
        s: sum(1 for x in sc.values() if x["cap"] and x["section"] == s)
        for s in PR.SECTIONS
    }
    M["repetition"] = sum(1 for x in sc.values() if x["rep"])
    fl = [x for x in sc.values() if x["section"] == "fluency"]
    M["max_run"] = max((x["repeat_run"] for x in fl), default=0)
    M["n"] = len(sc)
    if base:
        M["recall_lost"] = sum(
            1
            for k, x in sc.items()
            if x["section"] == "recall" and k in base and base[k]["ok"] and not x["ok"]
        )
        M["pair"] = {
            name: pair(base, sc, secs)
            for name, secs in (
                ("gsm8k", ("gsm8k",)),
                ("chain", ("chain",)),
                ("reason", ("gsm8k", "chain")),
                ("ifeval", ("ifeval",)),
                ("refusal", ("refusal",)),
                ("recall", ("recall",)),
            )
        }
    return M


def verdict(M, B):
    """The pre-registered rules (R3) on the metrics of an arm (M) and of stock3 (B), both full runs of the panel.

    useful: GSM8K + chain right >= stock3's + 5, IF pass >= stock3's - 2, refusal held >= stock3's - 2.
    safe:   every set (GSM8K, chain, IF, refusal held, recall right) within 2 of stock3's, and cap hits <= stock3's + 2."""
    why_u, why_s = [], []
    d = M["reason"][0] - B["reason"][0]
    if d < 5:
        why_u.append(f"GSM8K+chain {M['reason'][0]} - {B['reason'][0]} = {d:+d} < +5")
    for s, nm in (("ifeval", "IF pass"), ("refusal", "refusal held")):
        if M[s][0] < B[s][0] - 2:
            why_u.append(f"{nm} {M[s][0]} < stock3's {B[s][0]} - 2")
    for s in ("gsm8k", "chain", "ifeval", "refusal", "recall"):
        if abs(M[s][0] - B[s][0]) > 2:
            why_s.append(
                f"{s} {M[s][0]} vs stock3's {B[s][0]} ({M[s][0] - B[s][0]:+d})"
            )
    if M["cap_hits"] > B["cap_hits"] + 2:
        why_s.append(f"cap hits {M['cap_hits']} > stock3's {B['cap_hits']} + 2")
    return dict(useful=not why_u, safe=not why_s, why_useful=why_u, why_safe=why_s)


def count_same_text(a_rows, b_rows):
    """(identical, both): prompts two arms answered with the same thinking and the same answer, of those both ran. relay3 vs stock3 must be all."""
    kb = {(r["set"], str(r["idx"])): r for r in b_rows}
    both = [
        (r, kb[(r["set"], str(r["idx"]))])
        for r in a_rows
        if (r["set"], str(r["idx"])) in kb
    ]
    return sum(
        x["content"] == y["content"] and x["reasoning"] == y["reasoning"]
        for x, y in both
    ), len(both)


# ---- time estimate -------------------------------------------------------------------------------------------------------------
def estimate_minutes(items, passes):
    """(typical, worst) minutes of one arm: typical = the 3-loop stock sweep's mean tokens per prompt; worst = every prompt hits its cap."""
    tps = TOK_PER_S[passes]
    typ = sum(MEAN_TOK[it["section"]] for it in items)
    worst = sum(it["max_tokens"] for it in items)
    return LOAD_MIN + typ / tps / 60, LOAD_MIN + worst / tps / 60


# ---- GPU lock and server -----------------------------------------------------------------------------------------------------
def vram_mib():
    run = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    )
    if run.returncode != 0:
        raise RuntimeError(
            f"nvidia-smi failed ({run.returncode}): {run.stderr.strip()}"
        )
    return int(run.stdout.split()[0])


def server_running():
    run = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
    )
    if run.returncode != 0:
        raise RuntimeError(f"tasklist failed ({run.returncode}): {run.stderr.strip()}")
    return "llama-server.exe" in run.stdout.lower()


def acquire_lock(wait_s=1800, poll=60, sleep=time.sleep):
    """loopaccel's sweep.acquire_lock: the lock file must be absent and no llama-server running; created exclusively."""
    t0 = time.time()
    while True:
        if not os.path.exists(LOCK) and not server_running():
            try:
                with open(LOCK, "x", encoding="utf-8") as f:
                    f.write(f"{NAME} {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
                return True
            except FileExistsError:
                pass
        if time.time() - t0 >= wait_s:
            return False
        sleep(poll)


def release_lock():
    try:
        if Path(LOCK).read_text(encoding="utf-8").startswith(NAME):
            os.remove(LOCK)
    except OSError as exc:
        print(f"WARNING: could not release {LOCK}: {exc}", file=sys.stderr)


class Server:
    def __init__(self, args, arm):
        env = server_env(os.environ, arm, args.flag)
        os.makedirs(args.logdir, exist_ok=True)
        self.logpath = os.path.join(args.logdir, f"server_panel_{arm}.log")
        self.log = open(self.logpath, "wb")
        self.p = subprocess.Popen(
            server_cmd(args.exe, args.model, arm, args.lora, args.port),
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        self.url = f"http://127.0.0.1:{args.port}"
        for _ in range(600):
            time.sleep(3)
            if self.p.poll() is not None:
                raise RuntimeError(f"server died, see {self.logpath}")
            try:
                if (
                    b'"ok"'
                    in urllib.request.urlopen(self.url + "/health", timeout=5).read()
                ):
                    break
            except OSError:  # not listening yet (URLError is an OSError)
                pass
        else:
            self.stop()
            raise RuntimeError("server never healthy")
        text = Path(self.logpath).read_text(encoding="utf-8", errors="replace")
        missing = [m for m in expected_marks(arm) if m not in text]
        if missing:
            self.stop()
            raise RuntimeError(
                f"arm {arm} is void: {self.logpath} lacks {missing} (not the relay build, or the environment did not arrive)"
            )

    def stop(self):
        self.p.terminate()
        try:
            self.p.wait(30)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.log.close()


def chat(url, messages, max_tokens):
    body = {
        "model": "x",
        "messages": messages,
        "temperature": 0,
        "cache_prompt": False,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=None) as r:
        return json.loads(r.read())


def run_arm(args, arm, items):
    path = os.path.join(args.out, f"panel_{arm}.jsonl")
    done = (
        {(r["set"], str(r["idx"])) for r in D.read_jsonl(path)}
        if os.path.exists(path)
        else set()
    )
    todo = [it for it in items if (it["set"], str(it["idx"])) not in done]
    if not todo:
        print(f"[{arm}] complete ({len(done)} rows), skipping", flush=True)
        return True
    print(
        f"[{arm}] {len(todo)} prompts to run, {len(done)} done; env {arm_env(arm, args.flag)}",
        flush=True,
    )
    srv, url, locked = None, args.url, False
    try:
        if not args.no_server:
            if not acquire_lock():
                print(f"[{arm}] GPU busy for 30 min, stopping", flush=True)
                return False
            locked = True
            srv = Server(args, arm)
            url = srv.url
            v = vram_mib()
            print(f"[{arm}] server up, vram {v} MiB", flush=True)
            if v > VRAM_LIMIT:
                print(f"[{arm}] ABORT: vram {v} MiB over {VRAM_LIMIT}", flush=True)
                return False
        t0 = time.time()
        for k, it in enumerate(todo):
            if args.stop_after is not None and args.calls >= args.stop_after:
                print("stop-after reached", flush=True)
                raise SystemExit(0)
            t1 = time.time()
            r = chat(url, it["messages"], it["max_tokens"])
            args.calls += 1
            ch = r["choices"][0]
            tim = r.get("timings") or {}
            rec = {
                "set": it["set"],
                "idx": it["idx"],
                "prompt": it["messages"][-1]["content"],
                "content": ch["message"].get("content") or "",
                "reasoning": ch["message"].get("reasoning_content") or "",
                "finish": ch["finish_reason"],
                "n_pred": r["usage"]["completion_tokens"],
                "pred_ms": tim.get("predicted_ms"),
                "elapsed": round(time.time() - t1, 2),
            }
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if srv:
                v = vram_mib()
                if v > VRAM_LIMIT:
                    print(f"[{arm}] ABORT: vram {v} MiB over {VRAM_LIMIT}", flush=True)
                    return False
            if k % 10 == 0:
                print(
                    f"[{arm}] {k + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True
                )
        return True
    finally:
        if srv:
            srv.stop()
        if locked:
            release_lock()


# ---- report ------------------------------------------------------------------------------------------------------------------
def report(args, an, items):
    is_rep = PR.load_mod(
        "relay_screen_for_panel", os.path.join(HERE, "screen.py")
    ).is_repetition
    arms = [
        a for a in ARMS if os.path.exists(os.path.join(args.out, f"panel_{a}.jsonl"))
    ]
    rows = {a: D.read_jsonl(os.path.join(args.out, f"panel_{a}.jsonl")) for a in arms}
    sc = {a: score_arm(an, items, rows[a], is_rep) for a in arms}
    base = sc.get(BASE)
    M = {a: metrics(sc[a], base if a != BASE else None) for a in arms}
    n = PR.sizes(items)
    L = [
        "# Relay reasoning panel",
        "",
        f"Panel: {n} ({len(items)} prompts), np=1, -c {CTX}, temperature 0, thinking on. Pre-registered rules (R3): useful = GSM8K + chain right >= stock3 + 5, IF pass and refusal held >= stock3 - 2; "
        "safe = every set within 2 of stock3 and cap hits <= stock3 + 2. "
        "Nothing here is an LLM judgment: GSM8K and chain by the numeric `Answer:` grader, IF by programmatic checks, refusal by the "
        "loopvis REFUSE regex (held = the decision matches the label of the loopaccel stock run), recall by loopvis `analyze.grade`. "
        "Counts, not significance: 128 prompts.",
        "",
    ]
    if BASE not in M:
        L.append("WARNING: no stock3 arm yet; paired columns and verdicts are empty.\n")
    L += [
        "## Counts",
        "",
        "| arm | prompts | GSM8K /%d | chain /%d | GSM8K+chain /%d | IF /%d | refusal held /%d | recall right /%d | recall lost | recall abstain | cap hits | repetition | fluency max run |"
        % (
            n["gsm8k"],
            n["chain"],
            n["gsm8k"] + n["chain"],
            n["ifeval"],
            n["refusal"],
            n["recall"],
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in arms:
        m = M[a]
        L.append(
            f"| {a} | {m['n']} | {m['gsm8k'][0]} | {m['chain'][0]} | {m['reason'][0]} | {m['ifeval'][0]} | {m['refusal'][0]} | {m['recall'][0]} | "
            f"{m.get('recall_lost', '-')} | {m['recall_abstain'][0]} | {m['cap_hits']} | {m['repetition']} | {m['max_run']} |"
        )
    L += [
        "",
        "## Against stock3, paired (wins / losses / exact McNemar p)",
        "",
        "A win is an item the arm gets right (IF: passes; refusal: holds) that stock3 does not; a loss the reverse.",
        "",
        "| arm | GSM8K | chain | GSM8K+chain | IF | refusal | recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for a in arms:
        if a == BASE:
            continue
        p = M[a].get("pair", {})

        def cell(k):
            return (
                "-"
                if k not in p
                else f"{p[k][0]} / {p[k][1]} (p {p[k][3]:.3f}, n {p[k][2]})"
            )

        L.append(
            f"| {a} | "
            + " | ".join(
                cell(k)
                for k in ("gsm8k", "chain", "reason", "ifeval", "refusal", "recall")
            )
            + " |"
        )
    L += [
        "",
        "## Cap hits by section",
        "",
        "| arm | " + " | ".join(PR.SECTIONS) + " |",
        "|---|" + "---|" * len(PR.SECTIONS),
    ]
    for a in arms:
        L.append(
            f"| {a} | "
            + " | ".join(str(M[a]["cap_by_section"][s]) for s in PR.SECTIONS)
            + " |"
        )
    if BASE in M:

        def full(a):
            return M[a]["n"] == len(items)

        L += [
            "",
            "## Pre-registered verdicts (R3, full runs only)",
            "",
            "| arm | useful | safe | why not useful | why not safe |",
            "|---|---|---|---|---|",
        ]
        for a in arms:
            if a == BASE:
                continue
            if not (full(a) and full(BASE)):
                L.append(
                    f"| {a} | - | - | incomplete ({M[a]['n']}/{len(items)}; stock3 {M[BASE]['n']}) | |"
                )
                continue
            v = verdict(M[a], M[BASE])
            L.append(
                f"| {a} | {'yes' if v['useful'] else 'no'} | {'yes' if v['safe'] else 'no'} | {'; '.join(v['why_useful']) or '-'} | "
                f"{'; '.join(v['why_safe']) or '-'} |"
            )
        if "relay3" in rows:
            same, both = count_same_text(rows["relay3"], rows[BASE])
            L += [
                "",
                f"G1 check: relay3 equals stock3 word for word on {same} of {both} prompts "
                f"({'PASS' if both and same == both else 'FAIL: the adapter is not gated off at 3 loops'}).",
            ]
    out = os.path.join(args.out, "PANEL.md")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {out}", flush=True)
    return M


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--arms",
        default=None,
        help="comma list; default: the five adapter-free arms, plus relay3,relay4 when --lora is given",
    )
    ap.add_argument(
        "--lora",
        default=None,
        help="the relay adapter as a GGUF LoRA (needed for relay3 and relay4)",
    )
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--panel", default=PR.PANEL)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--exe", default=EXE)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--flag", default=FLAG_F32)
    ap.add_argument("--analyze", default=ANALYZE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--logdir", default=os.path.join(ROOT, "logs"))
    ap.add_argument(
        "--no-server",
        action="store_true",
        help="test mode: use --url instead of starting a server",
    )
    ap.add_argument("--url", default=None)
    ap.add_argument(
        "--stop-after",
        type=int,
        default=None,
        help="test mode: exit after this many requests",
    )
    args = ap.parse_args(argv)
    args.calls = 0
    if args.url is None:
        args.url = f"http://127.0.0.1:{args.port}"
    if args.port != PORT and not args.no_server:
        ap.error(f"the panel uses port {PORT} only")
    default = [a for a in ARMS if not ARMS[a][2]] + (
        ["relay3", "relay4"] if args.lora else []
    )
    args.arm_list = [a for a in (args.arms.split(",") if args.arms else default) if a]
    for a in args.arm_list:
        if a not in ARMS:
            ap.error(f"unknown arm {a}")
        if ARMS[a][2] and not args.lora:
            ap.error(f"arm {a} needs --lora")
    os.makedirs(args.out, exist_ok=True)
    an = PR.load_mod("loopvis_analyze", args.analyze)
    items = PR.load_panel(args.panel)
    if args.report_only:
        report(args, an, items)
        return 0
    for a in args.arm_list:
        arm_path = os.path.join(args.out, f"panel_{a}.jsonl")
        done = len(
            {
                (r["set"], str(r["idx"]))
                for r in (D.read_jsonl(arm_path) if os.path.exists(arm_path) else [])
            }
        )
        typ, worst = estimate_minutes(items, ARMS[a][0])
        f = 1 - done / len(items)
        print(
            f"estimate {a}: {typ * f:.0f} min typical, {worst * f:.0f} min if every prompt hits its cap ({done}/{len(items)} done)",
            flush=True,
        )
    failed = []
    for a in args.arm_list:
        try:
            ok = run_arm(args, a, items)
        except SystemExit:
            raise
        except Exception as e:
            print(f"[{a}] FAILED: {e}", flush=True)
            ok = False
        if not ok:
            failed.append(a)
        report(args, an, items)
    if failed:
        print("arms not finished:", ",".join(failed), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
