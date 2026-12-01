"""One-command GPU benchmark of serving many Inkling 2 Mini agents from ONE llama-server.

The operator runs it (it needs the GPU, one server at a time on port 8191, under the GPU lock (HIVE_GPU_LOCK), which it takes itself):

    python relay/swarm_bench.py                      # everything, 60 minute budget, writes <scratch-root>/relay/swarm/swarm.json
    python relay/swarm_bench.py --only sweep,park    # sections: sweep (1 concurrency + 2 determinism), park (4), placement (3)
    python relay/swarm_bench.py --fake               # whole driver against a CPU stub server (tests; no GPU, no lock)

Sections: 1 concurrency sweep over -np, 2 determinism of the sweep's outputs against -np 1 (free: same runs), 3 expert placement
(all on card / --n-cpu-moe 2 / -ot routed experts of the run-once layers 0-5 and 18-23 in RAM), 4 slot save/restore to the NVMe.
The time budget skips whatever it cannot finish with a row whose status starts "skipped". Any setting whose VRAM after load (or
at any poll) exceeds --vram-limit (default 22.5 GiB) is stopped and recorded as skipped; nothing here ever raises the limit.
"""

import os
import sys
from pathlib import Path as Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from hive import local_config as _lc  # noqa: E402

_SCRATCH = str(_lc.get_path("scratch_root", "HIVE_SCRATCH_ROOT", _REPO_ROOT / "build"))
# ruff: noqa: E501  (long comments and docstring lines, as in panel_sweep.py)
import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import urllib.request  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import panel_reason as PR  # noqa: E402
import panel_sweep as PS  # noqa: E402  (GPU lock, server environment, the default relay build)

PS.NAME = "gpu-host-swarm-bench"  # the lock file's owner string; PS.release_lock only removes a lock that starts with it
OUT = os.path.join(_SCRATCH, "relay", "swarm")
PARK_DIR = str(Path(_SCRATCH) / "swarm-park")
PORT = 8191
VRAM_LIMIT_MIB = 23040  # 22.5 GiB
NP_LIST = (1, 4, 8, 16, 32)
ONCE_LAYERS = tuple(range(0, 6)) + tuple(
    range(18, 24)
)  # layers that run once; 6-17 are the looped core (3 passes)
OT_ONCE = (
    r"blk\.("
    + "|".join(str(i) for i in ONCE_LAYERS)
    + r")\.ffn_(down|gate_up)_exps\.weight=CPU"
)
PLACEMENTS = {
    "all_gpu": [],
    "ncpumoe2": ["--n-cpu-moe", "2"],
    "ot_once": ["-ot", OT_ONCE],
}
LADDER_SLOT_CTX = (
    8192,
    16384,
    32768,
    65536,
)  # per-slot context rungs at -np 16 for "largest np x context that fits"
LADDER_NP = 16
SECTIONS = (
    "sweep",
    "park",
    "placement",
)  # run order: cheapest information first, the slow placement runs last
FAKE = {"vram": 0}


# ---- measurement helpers ----------------------------------------------------------------------------------------------------
def vram_mib():
    if FAKE.get("on"):
        return FAKE["vram"]
    return PS.vram_mib()


def pct(xs, q):
    """Nearest-rank percentile; None for an empty list."""
    if not xs:
        return None
    s = sorted(xs)
    return s[max(0, min(len(s) - 1, int(-(-q * len(s) // 100)) - 1))]


def med(xs):
    return statistics.median(xs) if xs else None


MAX_PROBE_FAILURES = 3
try:
    import psutil
except ImportError:  # host RSS is then reported as unavailable
    psutil = None
_PROBE_ERRORS = (OSError, subprocess.SubprocessError, ValueError, IndexError) + (
    (psutil.Error,) if psutil is not None else ()
)


class Monitor(threading.Thread):
    """Polls VRAM (nvidia-smi) and the server process tree's resident memory; sets `over` when VRAM passes the limit."""

    def __init__(self, pid, limit, every=1.0):
        super().__init__(daemon=True)
        self.pid, self.limit, self.every = pid, limit, every
        self.peak_vram = self.peak_rss = None
        self.failures = 0
        self.consecutive_failures = 0
        self.over = threading.Event()
        self.stop_ev = threading.Event()

    def rss_mib(self):
        """Resident MiB of the process tree, or None without psutil; psutil.Error propagates to `run`, which records it."""
        if psutil is None:
            return None
        p = psutil.Process(self.pid) if self.pid else psutil.Process()
        return (
            sum(q.memory_info().rss for q in [p] + p.children(recursive=True)) // 2**20
        )

    def sample(self):
        v = vram_mib()
        self.peak_vram = v if self.peak_vram is None else max(self.peak_vram, v)
        rss = self.rss_mib()
        if rss is not None:
            self.peak_rss = rss if self.peak_rss is None else max(self.peak_rss, rss)
        if v > self.limit:
            self.over.set()

    def run(self):
        while not self.stop_ev.is_set():
            try:
                self.sample()
                self.consecutive_failures = 0
            except _PROBE_ERRORS:
                self.failures += 1
                self.consecutive_failures += 1
                # An unreadable probe must not read as "safe": the watchdog fails closed.
                if self.consecutive_failures >= MAX_PROBE_FAILURES:
                    self.over.set()
            self.stop_ev.wait(self.every)

    def finish(self):
        self.stop_ev.set()
        self.join(5)


# ---- servers: the real one and the CPU stub --------------------------------------------------------------------------------
def server_cmd(args, np_, ctx, extra, port):
    cmd = [
        args.exe,
        "-m",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(ctx),
        "-np",
        str(np_),
        "-ngl",
        "999",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-ub",
        str(args.ub),
        "-lm",
        "none",
        "--cache-ram",
        "0",
        "--jinja",
        "-lv",
        "3",
    ]
    return cmd + list(extra)


class RealServer:
    def __init__(self, args, tag, np_, ctx, extra=()):
        os.makedirs(args.logdir, exist_ok=True)
        self.logpath = os.path.join(args.logdir, f"server_swarm_{tag}.log")
        self.log = open(self.logpath, "wb")
        env = PS.server_env(
            os.environ, "stock3"
        )  # every loop variable removed: stock 3 loops, like panel_sweep's stock3 arm
        self.cmd = server_cmd(args, np_, ctx, extra, args.port)
        self.p = subprocess.Popen(
            self.cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT
        )
        self.pid = self.p.pid
        self.url = f"http://127.0.0.1:{args.port}"

    def wait_healthy(self, tries=600):
        for _ in range(tries):
            time.sleep(3)
            if self.p.poll() is not None:
                raise RuntimeError(
                    f"server died at load, see {self.logpath}: {self.tail()}"
                )
            try:
                if (
                    b'"ok"'
                    in urllib.request.urlopen(self.url + "/health", timeout=5).read()
                ):
                    return
            except OSError:  # URLError and timeouts: not up yet
                pass
        raise RuntimeError("server never healthy")

    def tail(self):
        try:
            t = (
                Path(self.logpath)
                .read_text(encoding="utf-8", errors="replace")
                .strip()
                .splitlines()
            )
        except OSError as exc:
            return f"<server log unreadable: {exc}>"
        bad = [x for x in t if re.search(r"error|fail|out of memory|alloc", x, re.I)]
        return " | ".join((bad or t)[-3:])[:300]

    def stop(self):
        self.p.terminate()
        try:
            self.p.wait(30)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.log.close()


class Stub:
    """A tiny llama-server look-alike for --fake: /health, streaming /v1/chat/completions, /tokenize, /completion, /slots."""

    def __init__(self, np_, ctx, slot_dir=None):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        stub = self
        self.np, self.ctx, self.slot_dir = np_, ctx, slot_dir
        self.cache = {}

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def body(self):
                n = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(n) or b"{}")

            def send(self, obj, code=200):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                self.send({"status": "ok"})

            def do_POST(self):
                path, _, q = self.path.partition("?")
                b = self.body()
                if path == "/tokenize":
                    t = b["content"]
                    self.send({"tokens": [ord(c) % 997 + 1 for c in t]})
                elif path == "/v1/chat/completions":
                    stub.chat(self, b)
                elif path == "/completion":
                    self.send(stub.completion(b))
                elif path.startswith("/slots/"):
                    self.send(
                        stub.slot(int(path.rsplit("/", 1)[1]), q.split("=")[1], b)
                    )
                else:
                    self.send({}, 404)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.pid = None
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def words(self, messages, max_tokens):
        h = sum(ord(c) * (i + 1) for i, c in enumerate(json.dumps(messages))) % 100003
        n = min(max_tokens, 30 + h % 20)
        w = [f"w{(h * (i + 3)) % 97}" for i in range(n)]
        if self.np >= 32 and h % 5 == 0 and n > 22:
            w[22] = (
                "DIFF"  # the stub's "batch noise": a prompt in five diverges from -np 1 at word 22
            )
        return w

    def chat(self, hnd, b):
        ws = self.words(b["messages"], b.get("max_tokens", 64))
        hnd.send_response(200)
        hnd.send_header("Content-Type", "text/event-stream")
        hnd.end_headers()
        for i, w in enumerate(ws):
            ch = {
                "choices": [
                    {
                        "delta": {
                            "reasoning_content" if i < len(ws) // 2 else "content": w
                            + " "
                        }
                    }
                ]
            }
            hnd.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
            hnd.wfile.flush()
            time.sleep(0.001)
        n_prompt = len(json.dumps(b["messages"])) // 4
        fin = {
            "choices": [{"delta": {}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": len(ws)},
            "timings": {
                "prompt_n": n_prompt,
                "prompt_ms": n_prompt * 2.0,
                "predicted_n": len(ws),
                "predicted_ms": len(ws) * 20.0,
            },
        }
        hnd.wfile.write(f"data: {json.dumps(fin)}\n\ndata: [DONE]\n\n".encode())

    def completion(self, b):
        p = list(b["prompt"])
        slot = b.get("id_slot", 0)
        c = self.cache.get(slot, []) if b.get("cache_prompt") else []
        k = 0
        while k < min(len(c), len(p)) and c[k] == p[k]:
            k += 1
        n = b.get("n_predict", 8)
        seed = sum(p) % 991
        out = [(seed + i * 31) % 1000 for i in range(n)]
        self.cache[slot] = p + out[:-1]
        return {
            "tokens": out,
            "timings": {
                "prompt_n": len(p) - k,
                "prompt_ms": (len(p) - k) * 1.5,
                "predicted_n": n,
            },
        }

    def slot(self, i, action, b):
        if action == "erase":
            self.cache.pop(i, None)
            return {"id_slot": i, "n_erased": 1}
        path = os.path.join(self.slot_dir, b["filename"])
        if action == "save":
            c = self.cache.get(i, [])
            with open(path, "w", encoding="utf-8") as f:
                json.dump(c, f)
            return {
                "id_slot": i,
                "filename": b["filename"],
                "n_saved": len(c),
                "timings": {"save_ms": 1.0},
            }
        with open(path, encoding="utf-8") as fh:
            self.cache[i] = json.load(fh)
        return {
            "id_slot": i,
            "filename": b["filename"],
            "n_restored": len(self.cache[i]),
            "timings": {"restore_ms": 1.0},
        }

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class FakeServer:
    def __init__(self, args, tag, np_, ctx, extra=()):
        slot_dir = None
        if "--slot-save-path" in extra:
            slot_dir = extra[list(extra).index("--slot-save-path") + 1]
            os.makedirs(slot_dir, exist_ok=True)
        self.stub = Stub(np_, ctx, slot_dir)
        self.url, self.pid, self.logpath = self.stub.url, None, "(stub)"
        FAKE["vram"] = (
            9000
            + ctx // 24
            - (4000 if "-ot" in extra else 0)
            - (1500 if "--n-cpu-moe" in extra else 0)
        )

    def wait_healthy(self, tries=0):
        pass

    def tail(self):
        return ""

    def stop(self):
        self.stub.stop()


def make_server(args, tag, np_, ctx, extra=()):
    return (FakeServer if args.fake else RealServer)(args, tag, np_, ctx, extra)


# ---- the request driver ------------------------------------------------------------------------------------------------------
def post(url, path, body, timeout=3600):
    req = urllib.request.Request(
        url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def stream_chat(url, messages, max_tokens):
    """One streamed chat request, temperature 0, no prompt cache. Returns text, timings and token counts."""
    body = {
        "model": "x",
        "messages": messages,
        "temperature": 0,
        "cache_prompt": False,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.time()
    ttft, parts, usage, tim, finish, chunks = None, [], {}, {}, None, 0
    with urllib.request.urlopen(req, timeout=None) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            tim = ev.get("timings") or tim
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                s = (d.get("reasoning_content") or "") + (d.get("content") or "")
                if s:
                    chunks += 1
                    if ttft is None:
                        ttft = time.time() - t0
                    parts.append(s)
                finish = ch.get("finish_reason") or finish
    return {
        "text": "".join(parts),
        "ttft": ttft,
        "latency": time.time() - t0,
        "finish": finish,
        "n_gen": usage.get("completion_tokens") or tim.get("predicted_n") or chunks,
        "n_prompt": usage.get("prompt_tokens") or tim.get("prompt_n") or 0,
        "prompt_ms": tim.get("prompt_ms"),
        "prompt_n_timed": tim.get("prompt_n"),
    }


def pick_prompts(items, n):
    """n evenly spaced panel items (not the fluency set), the same on every run, with their messages."""
    pool = [it for it in items if it["section"] != "fluency"]
    if n >= len(pool):
        return pool
    return [pool[int(i * len(pool) / n)] for i in range(n)]


def run_wave(url, prompts, workers, max_tokens, over=None):
    """Send every prompt through `workers` concurrent requests. Returns (records by id, wall seconds)."""
    from concurrent.futures import ThreadPoolExecutor

    recs = {}

    def one(it):
        if over is not None and over.is_set():
            return it["id"], None
        return it["id"], stream_chat(url, it["messages"], max_tokens)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, r in ex.map(one, prompts):
            if r is not None:
                recs[k] = r
    return recs, time.time() - t0


def summarize(recs, wall):
    r = list(recs.values())
    gen = sum(x["n_gen"] for x in r)
    pn = sum(x["n_prompt"] for x in r)
    pms = [x for x in r if x["prompt_ms"]]
    return {
        "n_req": len(r),
        "wall_s": round(wall, 2),
        "gen_tokens": gen,
        "gen_tok_s": round(gen / wall, 2) if wall else None,
        "prompt_tokens": pn,
        "prompt_tok_s": round(
            sum(x["prompt_n_timed"] or 0 for x in pms)
            / (sum(x["prompt_ms"] for x in pms) / 1000),
            1,
        )
        if pms
        else None,
        "latency_median_s": round(med([x["latency"] for x in r]) or 0, 3),
        "latency_p90_s": round(pct([x["latency"] for x in r], 90) or 0, 3),
        "ttft_median_s": round(
            med([x["ttft"] for x in r if x["ttft"] is not None]) or 0, 3
        ),
        "ttft_p90_s": round(
            pct([x["ttft"] for x in r if x["ttft"] is not None], 90) or 0, 3
        ),
        "cap_hits": sum(1 for x in r if x["finish"] == "length"),
    }


# ---- budget ----------------------------------------------------------------------------------------------------------------
class Budget:
    def __init__(self, minutes, clock=time.time):
        self.clock, self.end = clock, clock() + minutes * 60

    def left_min(self):
        return (self.end - self.clock()) / 60

    def allows(self, need_min):
        return self.left_min() >= need_min


def est_minutes(args, np_, n_req):
    """Rough minutes for one setting: a load, then n_req x max_tokens at ~40 tok/s a stream, scaling to ~8 streams."""
    return (
        args.load_min
        + n_req * args.max_tokens / (40.0 * min(max(np_, 1), 8)) / 60 * 1.3
    )


def skipped(section, name, why, **kw):
    return dict(section=section, name=name, status="skipped: " + why, **kw)


# ---- one measured setting ----------------------------------------------------------------------------------------------------
def measure(
    args, budget, section, name, np_, slot_ctx, extra, n_req, outputs=None, run=True
):
    """Start a server for (np_, slot_ctx, extra), check VRAM, optionally drive n_req prompts, stop. Returns the result row.

    run=False only loads (the fit probes of section 3). Status is "ok", "skipped: ..." (budget or VRAM over the limit) or "failed: ..."."""
    ctx = np_ * slot_ctx
    row = dict(
        section=section,
        name=name,
        np=np_,
        slot_ctx=slot_ctx,
        ctx=ctx,
        extra=list(extra),
    )
    need = est_minutes(args, np_, n_req if run else 0)
    if not budget.allows(need):
        return dict(
            row,
            status=f"skipped: time budget ({budget.left_min():.0f} min left, setting needs ~{need:.0f})",
        )
    row["vram_before_mib"] = vram_mib()
    srv = mon = None
    try:
        t0 = time.time()
        srv = make_server(
            args, f"{section}_{name}_np{np_}_c{slot_ctx}", np_, ctx, extra
        )
        mon = Monitor(srv.pid, args.vram_limit)
        mon.start()
        try:
            srv.wait_healthy()
        except RuntimeError as e:
            row.update(
                status="failed: " + str(e)[:300], load_s=round(time.time() - t0, 1)
            )
            return row
        row["load_s"] = round(time.time() - t0, 1)
        mon.sample()
        row["vram_after_load_mib"] = vram_mib()
        if row["vram_after_load_mib"] > args.vram_limit:
            row.update(
                status=f"skipped: VRAM {row['vram_after_load_mib']} MiB after load is over the {args.vram_limit} MiB limit"
            )
            return row
        if run:
            prompts = pick_prompts(args.items, n_req)
            recs, wall = run_wave(srv.url, prompts, np_, args.max_tokens, mon.over)
            row.update(summarize(recs, wall))
            if outputs is not None:
                outputs[f"{name}_np{np_}"] = {k: v["text"] for k, v in recs.items()}
            if len(recs) < len(prompts):
                row["status"] = (
                    f"skipped: VRAM passed the limit during the run, {len(recs)}/{len(prompts)} requests done"
                )
        row.setdefault("status", "ok")
        return row
    finally:
        if mon:
            mon.finish()
            row["vram_peak_mib"] = mon.peak_vram
            row["host_rss_peak_mib"] = mon.peak_rss
        if srv:
            srv.stop()
            settle(args, row.get("vram_before_mib", 0))


def settle(args, base):
    """Wait for the card to release the server's memory before the next measurement (so vram_before is honest)."""
    if args.fake:
        return
    for _ in range(30):
        if vram_mib() <= base + 600:
            return
        time.sleep(2)


# ---- sections ------------------------------------------------------------------------------------------------------------------
def compare(ref, other):
    """Token-for-token is not available over the chat API; the text is: identical share and, for the rest, the first differing character."""
    ks = [k for k in ref if k in other]
    diffs = []
    for k in ks:
        a, b = ref[k], other[k]
        if a != b:
            i = next(
                (j for j in range(min(len(a), len(b))) if a[j] != b[j]),
                min(len(a), len(b)),
            )
            diffs.append(
                {"id": k, "first_diff_char": i, "len_ref": len(a), "len_other": len(b)}
            )
    return {
        "n": len(ks),
        "identical": len(ks) - len(diffs),
        "share_identical": round((len(ks) - len(diffs)) / len(ks), 4) if ks else None,
        "diffs": diffs,
    }


def determinism(outputs, nps):
    ref = outputs.get("sweep_np1")
    if not ref:
        return [{"status": "skipped: no -np 1 reference run"}]
    out = []
    for n in nps:
        o = outputs.get(f"sweep_np{n}")
        if o and n != 1:
            out.append(dict(np=n, vs_np=1, **compare(ref, o)))
    return out


def sec_sweep(args, budget, R, outputs):
    for n in args.np_list:
        row = measure(
            args,
            budget,
            "sweep",
            "sweep",
            n,
            args.slot_ctx,
            (),
            args.n_prompts,
            outputs,
        )
        R["sweep"].append(row)
        save(args, R, outputs)
    R["determinism"] = determinism(outputs, args.np_list)
    save(args, R, outputs)


def sec_placement(args, budget, R, outputs):
    for pname in args.placements:
        extra = PLACEMENTS[pname]
        row = measure(
            args,
            budget,
            "placement",
            pname,
            1,
            args.slot_ctx,
            extra,
            args.place_prompts_np1,
            outputs,
        )
        R["placement"].append(dict(row, placement=pname))
        save(args, R, outputs)
        fit = 0
        for k, slot in enumerate(LADDER_SLOT_CTX):
            row = dict(
                measure(
                    args,
                    budget,
                    "placement",
                    pname,
                    LADDER_NP,
                    slot,
                    extra,
                    LADDER_NP,
                    outputs,
                    run=(k == 0),
                ),
                placement=pname,
                probe="ladder",
            )  # the first rung also runs 16 prompts at -np 16 (the tok/s); the rest only load, to see whether it fits
            R["placement"].append(row)
            save(args, R, outputs)
            if row["status"] != "ok":
                break
            fit = row["ctx"]
        R["placement_fit"][pname] = {
            "largest_ctx_ok": fit,
            "np": LADDER_NP,
            "slot_ctx": fit // LADDER_NP if fit else 0,
        }
        save(args, R, outputs)


def tokenize(url, text, special=False):
    return post(url, "/tokenize", {"content": text, "add_special": special})["tokens"]


def filler(n_tokens):
    """Text of at least n_tokens tokens that does not repeat (numbered records)."""
    return "\n".join(
        f"Record {i}: the sensor reading was {(i * 7919) % 10007} at station {(i * 31) % 997}."
        for i in range(n_tokens // 8 + 50)
    )


def sec_park(args, budget, R, outputs):
    sizes = args.park_sizes
    slot = max(sizes) + 2048
    need = est_minutes(args, 2, 0) + sum(s / 500 / 60 * 3 for s in sizes) + 1
    if not budget.allows(need):
        R["park"].append(
            skipped(
                "park",
                "park",
                f"time budget ({budget.left_min():.0f} min left, needs ~{need:.0f})",
            )
        )
        return
    os.makedirs(args.park_dir, exist_ok=True)
    srv = mon = None
    row0 = dict(section="park", np=2, slot_ctx=slot, vram_before_mib=vram_mib())
    try:
        srv = make_server(
            args, "park", 2, 2 * slot, ["--slot-save-path", args.park_dir]
        )
        mon = Monitor(srv.pid, args.vram_limit)
        mon.start()
        try:
            srv.wait_healthy()
        except RuntimeError as e:
            R["park"].append(dict(row0, status="failed: " + str(e)[:300]))
            return
        mon.sample()
        if vram_mib() > args.vram_limit:
            R["park"].append(
                dict(
                    row0,
                    status=f"skipped: VRAM {vram_mib()} MiB after load is over the limit",
                )
            )
            return
        url = srv.url
        base = tokenize(url, filler(max(sizes)), special=True)
        q1 = tokenize(url, "\n\nIn one sentence, what was the first record?")
        q2 = tokenize(url, "\n\nNow state the last record number you saw.")
        for size in sizes:
            R["park"].append(
                dict(row0, **park_one(args, url, base[:size], q1, q2, size))
            )
            save(args, R, outputs)
    finally:
        if mon:
            mon.finish()
        if srv:
            srv.stop()
        for f in os.listdir(args.park_dir) if os.path.isdir(args.park_dir) else ():
            if f.startswith("swarm_park_"):
                try:
                    os.remove(os.path.join(args.park_dir, f))
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    print(f"warning: could not remove {f}: {exc}", file=sys.stderr)


def comp(url, tokens, n):
    return post(
        url,
        "/completion",
        {
            "prompt": tokens,
            "n_predict": n,
            "temperature": 0,
            "cache_prompt": True,
            "id_slot": 0,
            "return_tokens": True,
        },
    )


def park_one(args, url, p, q1, q2, size):
    """Prefill p+q1 and generate, save the slot; then a warm control continuation, an erase + restore + the same continuation, and a
    cold continuation (erase, re-prefill everything). Warm and restored must produce the same tokens."""
    n = args.park_gen
    fname = f"swarm_park_{size}.bin"
    post(url, "/slots/0?action=erase", {})
    t = time.time()
    r1 = comp(url, p + q1, n)
    prefill_s = time.time() - t
    gen1 = r1["tokens"]
    t = time.time()
    sv = post(url, "/slots/0?action=save", {"filename": fname})
    save_s = time.time() - t
    path = os.path.join(args.park_dir, fname)
    size_b = os.path.getsize(path) if os.path.exists(path) else None
    follow = p + q1 + gen1 + q2
    warm = comp(url, follow, n)
    post(url, "/slots/0?action=erase", {})
    t = time.time()
    rs = post(url, "/slots/0?action=restore", {"filename": fname})
    restore_s = time.time() - t
    res = comp(url, follow, n)
    post(url, "/slots/0?action=erase", {})
    t = time.time()
    cold = comp(url, follow, n)
    cold_s = time.time() - t
    return {
        "name": f"park_{size}",
        "prompt_tokens": len(p) + len(q1),
        "status": "ok",
        "prefill_s": round(prefill_s, 2),
        "save_s": round(save_s, 3),
        "restore_s": round(restore_s, 3),
        "cold_reprefill_s": round(cold_s, 2),
        "file_bytes": size_b,
        "n_saved": sv.get("n_saved"),
        "n_restored": rs.get("n_restored"),
        "restored_followup_prompt_n": (res.get("timings") or {}).get("prompt_n"),
        "warm_followup_prompt_n": (warm.get("timings") or {}).get("prompt_n"),
        "restored_equals_warm": res["tokens"] == warm["tokens"],
        "cold_equals_warm": cold["tokens"] == warm["tokens"],
        "first_diff_restored_vs_warm": first_diff(res["tokens"], warm["tokens"]),
        "first_diff_cold_vs_warm": first_diff(cold["tokens"], warm["tokens"]),
    }


def first_diff(a, b):
    if a == b:
        return None
    return next(
        (i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b))
    )


# ---- main -------------------------------------------------------------------------------------------------------------------
def save(args, R, outputs):
    os.makedirs(args.out, exist_ok=True)
    R["elapsed_min"] = round((time.time() - R["_t0"]) / 60, 1)
    out = {k: v for k, v in R.items() if not k.startswith("_")}
    for path, obj in (
        (os.path.join(args.out, "swarm.json"), out),
        (os.path.join(args.out, "swarm_outputs.json"), outputs),
    ):
        with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, indent=1, ensure_ascii=False)
        os.replace(path + ".tmp", path)


def summary(R):
    L = [
        "",
        "np  status    gen tok/s  prompt tok/s  lat med/p90 s  ttft med s  vram peak MiB  rss peak MiB",
    ]
    for r in R["sweep"]:
        L.append(
            f"{r.get('np'):>3} {r['status'][:9]:<9} {r.get('gen_tok_s')}  {r.get('prompt_tok_s')}  {r.get('latency_median_s')}/"
            f"{r.get('latency_p90_s')}  {r.get('ttft_median_s')}  {r.get('vram_peak_mib')}  {r.get('host_rss_peak_mib')}"
        )
    for d in R["determinism"]:
        L.append(
            f"determinism np {d.get('np')} vs 1: {d.get('identical')}/{d.get('n')} identical {d.get('status', '')}"
        )
    for r in R["placement"]:
        L.append(
            f"placement {r.get('placement')} np {r.get('np')} c {r.get('ctx')}: {r['status'][:40]} gen {r.get('gen_tok_s')} tok/s, vram {r.get('vram_after_load_mib')}"
        )
    for r in R["park"]:
        L.append(
            f"park {r.get('name')}: {r['status'][:40]} save {r.get('save_s')} s restore {r.get('restore_s')} s file {r.get('file_bytes')} "
            f"same {r.get('restored_equals_warm')}"
        )
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--only",
        default=",".join(SECTIONS),
        help="comma list of: " + ", ".join(SECTIONS),
    )
    ap.add_argument(
        "--budget-min",
        type=float,
        default=60.0,
        help="total minutes; settings that do not fit are skipped, not run",
    )
    ap.add_argument("--np-list", default=",".join(map(str, NP_LIST)))
    ap.add_argument(
        "--slot-ctx", type=int, default=8192, help="context per slot: -c is np x this"
    )
    ap.add_argument(
        "--n-prompts",
        type=int,
        default=32,
        help="panel prompts per sweep setting (same set at every -np)",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=192,
        help="generation cap per request (thinking is on, so most cap)",
    )
    ap.add_argument("--ub", type=int, default=64)
    ap.add_argument("--placements", default=",".join(PLACEMENTS))
    ap.add_argument("--place-prompts-np1", type=int, default=8)
    ap.add_argument("--park-sizes", default="8192,32768")
    ap.add_argument("--park-gen", type=int, default=32)
    ap.add_argument("--park-dir", default=PARK_DIR)
    ap.add_argument(
        "--vram-limit",
        type=int,
        default=VRAM_LIMIT_MIB,
        help="MiB; a setting over it is stopped and skipped",
    )
    ap.add_argument(
        "--load-min",
        type=float,
        default=2.5,
        help="budget estimate for one server load",
    )
    ap.add_argument("--panel", default=PR.PANEL)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--exe", default=PS.EXE)
    ap.add_argument("--model", default=PS.MODEL)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--logdir", default=os.path.join(PS.ROOT, "logs"))
    ap.add_argument(
        "--fake",
        action="store_true",
        help="drive a CPU stub server instead of llama-server (no GPU, no lock)",
    )
    args = ap.parse_args(argv)
    args.np_list = [int(x) for x in args.np_list.split(",") if x]
    args.park_sizes = [int(x) for x in args.park_sizes.split(",") if x]
    args.placements = [x for x in args.placements.split(",") if x]
    bad = [x for x in args.placements if x not in PLACEMENTS]
    only = [x for x in args.only.split(",") if x]
    if bad or [x for x in only if x not in SECTIONS]:
        ap.error(
            f"unknown placement {bad} or section; sections are {SECTIONS}, placements {tuple(PLACEMENTS)}"
        )
    FAKE["on"] = args.fake
    args.items = PR.load_panel(args.panel)
    R = {
        "_t0": time.time(),
        "meta": {
            "exe": args.exe,
            "model": args.model,
            "slot_ctx": args.slot_ctx,
            "n_prompts": args.n_prompts,
            "max_tokens": args.max_tokens,
            "ub": args.ub,
            "budget_min": args.budget_min,
            "vram_limit_mib": args.vram_limit,
            "fake": args.fake,
            "ot_once": OT_ONCE,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "sweep": [],
        "determinism": [],
        "placement": [],
        "placement_fit": {},
        "park": [],
    }
    outputs = {}
    locked = False
    try:
        if not args.fake:
            if not PS.acquire_lock():
                print("GPU busy for 30 min, stopping", flush=True)
                return 2
            locked = True
        budget = Budget(args.budget_min)  # the clock starts once the lock is ours
        for s in SECTIONS:
            if s not in only:
                continue
            print(f"== {s} ({budget.left_min():.0f} min left)", flush=True)
            {"sweep": sec_sweep, "park": sec_park, "placement": sec_placement}[s](
                args, budget, R, outputs
            )
    finally:
        save(args, R, outputs)
        if locked:
            PS.release_lock()
    print(summary(R))
    print(f"wrote {os.path.join(args.out, 'swarm.json')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
