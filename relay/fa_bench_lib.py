"""Library helpers, TMLC reader, metrics, and ManagedServer for fa_bench."""

from __future__ import annotations
import array
import ctypes
import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Any

from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from hive import local_config as _lc  # noqa: E402

_SCRATCH = _lc.get_path("scratch_root", "HIVE_SCRATCH_ROOT", _REPO_ROOT / "build")

DEFAULT_EXE = str(
    _lc.get_path(
        "llama_server_exe",
        "FA_BENCH_EXE",
        _SCRATCH / "relay-fa" / "build" / "bin" / "llama-server.exe",
    )
)
DEFAULT_MODEL = str(
    _lc.get_path(
        "model_path",
        "FA_BENCH_MODEL",
        _REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf",
    )
)
DEFAULT_CTRL_FILE = str(
    _lc.get_path(
        "ctrl_file", "FA_BENCH_CTRL_FILE", _SCRATCH / "relay" / "tml_varloop_ctrl.f32"
    )
)
DEFAULT_OUT = str(_SCRATCH / "relay-fa" / "bench")
LOCK_PATH = str(_lc.get_path("gpu_lock_path", "HIVE_GPU_LOCK", _SCRATCH / "gpu.lock"))
LOCK_OWNER = "gpu-host-fa-bench"

DEFAULT_PORT = 8191
DEFAULT_VRAM_LIMIT_MIB = 22200
DEFAULT_UB_LIST = (64, 256, 512, 1024)
DEFAULT_NP_LIST = (1, 4, 8, 16, 32, 64)
DEFAULT_CTX_PER_SLOT = 4096
DEFAULT_N_PREDICT = 64

CLEAN_ENV_VARS = (
    "INKLING_FA_REL",
    "LOOP_PASSES",
    "LOOP_GAIN_SCALE",
    "LOOP_GAIN_SCOPE",
    "LOOP_CTRL_FILE",
    "LOOP_CTRL_BLEND",
    "LOOP_CTRL_SCOPE",
    "FLAG_FILE",
    "FLAG_SCALE",
    "MSG_ABLATE",
    "MSG_SCALE",
    "MSGSTAT",
    "MSGLENS",
    "RELAY_LORA",
    "LOOPCD_W",
    "LOOPCD_MODE",
)

SHORT_PROMPTS = [
    "Explain in two concise sentences why hash tables achieve O(1) average lookup.",
    "Solve step by step: a train leaves at 08:00 at 60 km/h and another at 09:00 at 90 km/h from the same station. When do they meet?",
]


def make_long_prompt(target_words: int = 3100) -> str:
    """Build a deterministic ~4096-token prompt exceeding both n_swa=512 and n_relative_extent=1024."""
    chunks = [
        "Section {idx}: In archival records of northern shipping lanes, ledger entry {code} records "
        "cargo weight {wt} tonnes departed port {port} under captain {cap} with barometer {bar} hPa.\n"
        for idx in range(1, 1 + max(1, target_words // 28))
    ]
    body = "".join(
        c.format(
            idx=i + 1,
            code=1000 + (i * 37) % 8999,
            wt=120 + (i * 19) % 400,
            port=("Bergen", "Trondheim", "Aarhus", "Visby")[i % 4],
            cap=("Halvor", "Sigrid", "Leif", "Astrid")[i % 4],
            bar=990 + (i * 7) % 35,
        )
        for i, c in enumerate(chunks)
    )
    return (
        "Read the following shipping ledger carefully.\n\n"
        + body
        + "\nQuestion: Which port appeared in Section 1 and what was its ledger entry code? Reply concisely."
    )


# ---- TMLC binary reader ----------------------------------------------------------------------
def read_tmlc(path: str, load_values: bool = False) -> dict[str, Any]:
    """Read a TMLC v1 binary loop-controller weight file."""
    with open(path, "rb") as fh:
        header = fh.read(12)
        if len(header) != 12:
            raise ValueError(f"{path}: truncated TMLC header ({len(header)} bytes)")
        magic = header[:4]
        if magic != b"TMLC":
            raise ValueError(f"{path}: bad magic {magic!r}, expected b'TMLC'")
        version, n_tensors = struct.unpack("<II", header[4:12])
        if version != 1:
            raise ValueError(f"{path}: unsupported TMLC version {version}")

        tensors: list[dict[str, Any]] = []
        total_floats = 0
        for idx in range(n_tensors):
            raw_len = fh.read(2)
            if len(raw_len) != 2:
                raise ValueError(f"{path}: truncated name_len at tensor {idx}")
            (name_len,) = struct.unpack("<H", raw_len)
            if name_len >= 2:
                peek2 = fh.read(2)
                if len(peek2) != 2:
                    raise ValueError(f"{path}: truncated name at tensor {idx}")
                if peek2 == b"\x00\x00":
                    name_bytes = fh.read(name_len)
                else:
                    name_bytes = peek2 + fh.read(name_len - 2)
            else:
                name_bytes = fh.read(name_len)
            if len(name_bytes) != name_len:
                raise ValueError(f"{path}: truncated name at tensor {idx}")
            name = name_bytes.decode("ascii")
            raw_nf = fh.read(4)
            if len(raw_nf) != 4:
                raise ValueError(f"{path}: truncated n_floats for {name}")
            (n_floats,) = struct.unpack("<I", raw_nf)
            n_bytes = n_floats * 4
            raw_data = fh.read(n_bytes)
            if len(raw_data) != n_bytes:
                raise ValueError(
                    f"{path}: truncated payload for {name} ({len(raw_data)} vs {n_bytes})"
                )
            entry: dict[str, Any] = {"name": name, "n_floats": n_floats}
            if load_values:
                vals = array.array("f")
                vals.frombytes(raw_data)
                entry["values"] = vals
            tensors.append(entry)
            total_floats += n_floats

        trailing = fh.read(1)
        if trailing:
            raise ValueError(
                f"{path}: unexpected trailing bytes after {n_tensors} tensors"
            )

    return {
        "path": path,
        "version": version,
        "n_tensors": n_tensors,
        "total_floats": total_floats,
        "tensors": tensors,
    }


# ---- comparison & coherence metrics ----------------------------------------------------------
def compare_logprobs(
    ref_steps: list[dict[str, Any]],
    test_steps: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare per-step top-1 logprob records between reference (FA_REL=0) and test (FA_REL=1).

    Each step dict may contain:
      - 'id' or 'tok_str' (token identifier)
      - 'logprob' (float)
      - optional 'top_logprobs': list of {'id': ..., 'logprob': ...}
    """
    n = min(len(ref_steps), len(test_steps))
    if n == 0:
        return {
            "n_compared": 0,
            "max_abs_diff": 0.0,
            "mean_abs_diff": 0.0,
            "top1_agreement": 1.0 if len(ref_steps) == len(test_steps) else 0.0,
            "first_mismatch": None,
        }

    diffs: list[float] = []
    top1_matches = 0
    first_mismatch: int | None = None

    for i in range(n):
        r, t = ref_steps[i], test_steps[i]
        r_tok = r.get("id", r.get("tok_str", r.get("token")))
        t_tok = t.get("id", t.get("tok_str", t.get("token")))
        if r_tok == t_tok:
            top1_matches += 1
        elif first_mismatch is None:
            first_mismatch = i

        r_lp = r.get("logprob")
        t_lp = t.get("logprob")
        if (
            r_lp is not None
            and t_lp is not None
            and math.isfinite(r_lp)
            and math.isfinite(t_lp)
        ):
            diffs.append(abs(float(r_lp) - float(t_lp)))

    return {
        "n_compared": n,
        "max_abs_diff": max(diffs) if diffs else 0.0,
        "mean_abs_diff": (sum(diffs) / len(diffs)) if diffs else 0.0,
        "top1_agreement": top1_matches / n,
        "first_mismatch": first_mismatch,
    }


def compare_generations(
    ref_tokens: list[Any], test_tokens: list[Any]
) -> dict[str, Any]:
    """Compare two generated token sequences."""
    n_min = min(len(ref_tokens), len(test_tokens))
    n_max = max(len(ref_tokens), len(test_tokens))
    first_diff = None
    for i in range(n_min):
        if ref_tokens[i] != test_tokens[i]:
            first_diff = i
            break
    if first_diff is None and len(ref_tokens) != len(test_tokens):
        first_diff = n_min
    matches = sum(1 for i in range(n_min) if ref_tokens[i] == test_tokens[i])
    return {
        "exact_match": ref_tokens == test_tokens,
        "ref_len": len(ref_tokens),
        "test_len": len(test_tokens),
        "prefix_match_len": n_min if first_diff is None else first_diff,
        "first_diff_idx": first_diff,
        "token_match_rate": (matches / n_max) if n_max else 1.0,
    }


def check_coherence(text: str, min_chars: int = 16) -> dict[str, Any]:
    """Lightweight degeneracy detector for donor-controller smoke checks."""
    clean = (text or "").strip()
    words = clean.split()
    if len(clean) < min_chars or len(words) < 4:
        return {
            "coherent": False,
            "n_chars": len(clean),
            "n_words": len(words),
            "trigram_unique_ratio": 0.0,
        }
    trigrams = [tuple(words[i : i + 3]) for i in range(max(0, len(words) - 2))]
    ratio = (len(set(trigrams)) / len(trigrams)) if trigrams else 1.0
    coherent = ratio >= 0.45
    return {
        "coherent": coherent,
        "n_chars": len(clean),
        "n_words": len(words),
        "trigram_unique_ratio": round(ratio, 4),
    }


def compare_step0_top_logprobs(
    ref_comps: list[dict[str, Any]],
    test_comps: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare teacher-forced step-0 top-k logprob distributions on identical prompts."""
    n = min(len(ref_comps), len(test_comps))
    if n == 0:
        return {
            "n_prompts": 0,
            "top1_agreement": 1.0,
            "mean_kl": 0.0,
            "max_prob_diff": 0.0,
        }
    agree = 0
    kls: list[float] = []
    pdiffs: list[float] = []
    for rc, tc in zip(ref_comps, test_comps):
        rp0 = (rc.get("completion_probabilities") or [{}])[0]
        tp0 = (tc.get("completion_probabilities") or [{}])[0]
        rt = rp0.get("top_logprobs") or rp0.get("probs") or []
        tt = tp0.get("top_logprobs") or tp0.get("probs") or []
        if not rt or not tt:
            continue
        r_id = rt[0].get("id", rt[0].get("token"))
        t_id = tt[0].get("id", tt[0].get("token"))
        if r_id == t_id:
            agree += 1
        rmap = {
            x.get("id", x.get("token")): float(x["logprob"])
            for x in rt
            if x.get("logprob") is not None
        }
        tmap = {
            x.get("id", x.get("token")): float(x["logprob"])
            for x in tt
            if x.get("logprob") is not None
        }
        common = set(rmap) & set(tmap)
        kl = 0.0
        max_pd = 0.0
        for k in common:
            pr = math.exp(rmap[k])
            pt = math.exp(tmap[k])
            max_pd = max(max_pd, abs(pr - pt))
            if pr > 1e-9 and pt > 1e-9:
                kl += pr * (rmap[k] - tmap[k])
        kls.append(max(0.0, kl))
        pdiffs.append(max_pd)
    return {
        "n_prompts": n,
        "top1_agreement": agree / n,
        "mean_kl": (sum(kls) / len(kls)) if kls else 0.0,
        "max_prob_diff": max(pdiffs) if pdiffs else 0.0,
    }


# ---- formatting helpers ----------------------------------------------------------------------
def format_verify_markdown(report: dict[str, Any]) -> str:
    """Format verification results as a markdown report."""
    lines = [
        "# Inkling-2 Fused CUDA FlashAttention Verification",
        "",
        f"- Binary: `{report.get('exe', '')}`",
        f"- Model: `{report.get('model', '')}`",
        f"- Overall: **{'PASS' if report.get('passed') else 'FAIL'}**",
        "",
        "| Case | Step-0 Top-1 | Step-0 KL | Rollout Top-1 | Max |dLP| | Prefix Match | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for case in report.get("cases", []):
        s0 = case.get("step0") or {}
        lp = case.get("logprobs") or {}
        gen = case.get("generation") or {}
        s0_ag = (
            f"{100.0 * s0.get('top1_agreement', 0.0):.1f}%"
            if "top1_agreement" in s0
            else "-"
        )
        s0_kl = f"{s0.get('mean_kl', 0.0):.5f}" if "mean_kl" in s0 else "-"
        agree = (
            f"{100.0 * lp.get('top1_agreement', 0.0):.1f}%"
            if "top1_agreement" in lp
            else "-"
        )
        max_d = f"{lp.get('max_abs_diff', 0.0):.5f}" if "max_abs_diff" in lp else "-"
        pref = (
            f"{gen.get('prefix_match_len', 0)}/{max(gen.get('ref_len', 0), gen.get('test_len', 0))}"
            if "prefix_match_len" in gen
            else "-"
        )
        status = (
            "PASS"
            if case.get("passed")
            else ("INFO" if case.get("advisory") else "FAIL")
        )
        lines.append(
            f"| {case['name']} | {s0_ag} | {s0_kl} | {agree} | {max_d} | {pref} | {status} |"
        )
    return "\n".join(lines) + "\n"


def format_speed_markdown(rows: list[dict[str, Any]]) -> str:
    """Format speed sweep rows as a markdown table with FA_REL=1 vs FA_REL=0 speedup."""
    by_key = {(r["ub"], r["np"], r["fa_rel"]): r for r in rows}
    combos = sorted({(r["ub"], r["np"]) for r in rows})
    lines = [
        "# Inkling-2 Fused CUDA FlashAttention Speed Sweep",
        "",
        "| ub | np | Prefill FA=0 (t/s) | Prefill FA=1 (t/s) | Prefill x | Decode FA=0 (t/s) | Decode FA=1 (t/s) | Decode x | Peak VRAM FA=0 (MiB) | Peak VRAM FA=1 (MiB) | Status |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    def fmt_f(val: Any) -> str:
        return f"{val:.1f}" if isinstance(val, (int, float)) else "-"

    def fmt_ratio(a: Any, b: Any) -> str:
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a > 0:
            return f"{b / a:.2f}x"
        return "-"

    for ub, np_ in combos:
        r0 = by_key.get((ub, np_, 0))
        r1 = by_key.get((ub, np_, 1))
        p0 = r0.get("prefill_tps") if r0 and r0.get("status") == "ok" else None
        p1 = r1.get("prefill_tps") if r1 and r1.get("status") == "ok" else None
        d0 = r0.get("decode_agg_tps") if r0 and r0.get("status") == "ok" else None
        d1 = r1.get("decode_agg_tps") if r1 and r1.get("status") == "ok" else None
        v0 = r0.get("peak_vram_mib") if r0 else None
        v1 = r1.get("peak_vram_mib") if r1 else None
        st0 = r0.get("status", "missing") if r0 else "-"
        st1 = r1.get("status", "missing") if r1 else "-"
        status = "ok" if st0 == "ok" and st1 == "ok" else f"0:{st0}, 1:{st1}"
        lines.append(
            f"| {ub} | {np_} | {fmt_f(p0)} | {fmt_f(p1)} | {fmt_ratio(p0, p1)} | "
            f"{fmt_f(d0)} | {fmt_f(d1)} | {fmt_ratio(d0, d1)} | "
            f"{v0 if v0 is not None else '-'} | {v1 if v1 is not None else '-'} | {status} |"
        )
    return "\n".join(lines) + "\n"


# A probe that fails this many times in a row counts as an over-limit reading.
MAX_PROBE_FAILURES = 3
# Available host RAM below this floor stops the server.
RAM_FLOOR_MIB = 6144
# ``-ngl`` value that offloads every layer.
GPU_LAYERS_ALL = 999


# ---- GPU lock, VRAM monitor & server runner --------------------------------------------------
def vram_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return int(out.strip().splitlines()[0].strip())


def avail_ram_mib() -> int:
    if sys.platform != "win32":
        return (
            os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // (1024 * 1024)
        )

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    st = _MemoryStatusEx()
    st.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        raise ctypes.WinError()
    return int(st.ullAvailPhys // (1024 * 1024))


# Footprint of the default 27B-class donor model, measured on the 24 GiB card.
MODEL_WEIGHTS_MIB = 17600
FULL_ATTN_LAYERS = 8  # layers with a KV entry for every context token
SWA_LAYERS = 40  # layers with a sliding-window KV entry
SWA_WINDOW_TOKENS = 1024
KV_BYTES_PER_TOKEN_LAYER = 2176
COMPUTE_LAYERS = 24  # layers whose attention scratch the ubatch multiplies
FA_SCRATCH_MIB = 24  # flash attention keeps no per-ubatch score matrix


def estimate_vram_mib(ctx: int, ub: int, fa_rel: int) -> int:
    kv_tokens = FULL_ATTN_LAYERS * ctx + SWA_LAYERS * min(ctx, SWA_WINDOW_TOKENS)
    kv_mib = int(kv_tokens * KV_BYTES_PER_TOKEN_LAYER / (1024 * 1024))
    if fa_rel == 1:
        scratch_mib = FA_SCRATCH_MIB
    else:
        scratch_mib = int((2 * ctx * ub * COMPUTE_LAYERS * 2) / (1024 * 1024))
    return MODEL_WEIGHTS_MIB + kv_mib + scratch_mib


def server_running() -> bool:
    out = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
    ).stdout
    return "llama-server.exe" in out.lower()


def acquire_lock(wait_s: int = 1800, poll: int = 30) -> bool:
    t0 = time.time()
    while True:
        if not os.path.exists(LOCK_PATH) and not server_running():
            try:
                os.makedirs(os.path.dirname(LOCK_PATH), exist_ok=True)
                with open(LOCK_PATH, "x", encoding="utf-8") as fh:
                    fh.write(f"{LOCK_OWNER} {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
                return True
            except FileExistsError:
                pass
        if time.time() - t0 >= wait_s:
            return False
        time.sleep(poll)


def release_lock(lock_path: str = LOCK_PATH) -> None:
    try:
        with open(lock_path, encoding="utf-8") as fh:
            txt = fh.read()
        if txt.startswith(LOCK_OWNER):
            os.remove(lock_path)
    except OSError as exc:
        print(f"WARNING: could not release {lock_path}: {exc}", file=sys.stderr)


class VramMonitor(threading.Thread):
    def __init__(self, limit_mib: int, interval: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.limit_mib = limit_mib
        self.interval = interval
        self.peak_vram: int | None = None
        self.probe_failures = 0
        self.proc: subprocess.Popen[bytes] | None = None
        self.over = threading.Event()
        self.stop_ev = threading.Event()

    def run(self) -> None:
        consecutive_failures = 0
        while not self.stop_ev.is_set():
            unsafe = False
            try:
                v = vram_mib()
                if self.peak_vram is None or v > self.peak_vram:
                    self.peak_vram = v
                unsafe = v > self.limit_mib or avail_ram_mib() < RAM_FLOOR_MIB
                consecutive_failures = 0
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                self.probe_failures += 1
                consecutive_failures += 1
                # An unreadable probe is not a safe one.
                unsafe = consecutive_failures >= MAX_PROBE_FAILURES
            if unsafe:
                self.over.set()
                proc = self.proc
                if proc is not None and proc.poll() is None:
                    proc.terminate()
            self.stop_ev.wait(self.interval)

    def finish(self) -> int | None:
        self.stop_ev.set()
        self.join(timeout=5.0)
        return self.peak_vram


def build_server_env(base_env: dict[str, str], extra: dict[str, str]) -> dict[str, str]:
    env = {k: v for k, v in base_env.items() if k not in CLEAN_ENV_VARS}
    env.update(extra)
    return env


def build_server_cmd(
    exe: str,
    model: str,
    port: int,
    ctx: int,
    np_: int,
    ub: int,
) -> list[str]:
    return [
        exe,
        "-m",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(ctx),
        "-np",
        str(np_),
        "-ngl",
        str(GPU_LAYERS_ALL),
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-ub",
        str(ub),
        "-lm",
        "none",
        "--cache-ram",
        "0",
        "--jinja",
        "-lv",
        "4",
    ]


class ManagedServer:
    def __init__(
        self,
        exe: str,
        model: str,
        port: int,
        ctx: int,
        np_: int,
        ub: int,
        extra_env: dict[str, str],
        log_path: str,
    ) -> None:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self.log_path = log_path
        self.url = f"http://127.0.0.1:{port}"
        self.cmd = build_server_cmd(exe, model, port, ctx, np_, ub)
        self.env = build_server_env(dict(os.environ), extra_env)
        self._log_fh = open(log_path, "wb")
        self.proc = subprocess.Popen(
            self.cmd,
            env=self.env,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
        )

    def wait_healthy(self, timeout_s: int = 300) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited early ({self.proc.returncode}); see {self.log_path}"
                )
            try:
                data = urllib.request.urlopen(self.url + "/health", timeout=5).read()
                if b'"ok"' in data:
                    return
            except OSError:  # not listening yet (URLError is an OSError)
                pass
            time.sleep(1.5)
        raise RuntimeError(
            f"llama-server did not become healthy in {timeout_s}s; see {self.log_path}"
        )

    def read_log(self) -> str:
        try:
            with open(self.log_path, encoding="utf-8", errors="replace") as fh:
                return fh.read()
        except OSError as exc:
            return f"<server log unreadable: {exc}>"

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self._log_fh.close()


def post_json(
    url: str, payload: dict[str, Any], timeout_s: int = 300
) -> dict[str, Any]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_completion(
    url: str, prompt: str, n_predict: int, n_probs: int = 5
) -> dict[str, Any]:
    return post_json(
        url + "/completion",
        {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": False,
            "n_probs": n_probs,
            "return_tokens": True,
        },
    )


def extract_steps(comp: dict[str, Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for item in comp.get("completion_probabilities") or []:
        top = item.get("top_logprobs") or item.get("probs") or []
        if top:
            first = top[0]
            steps.append(
                {
                    "id": first.get("id", item.get("id")),
                    "tok_str": first.get(
                        "token", first.get("tok_str", item.get("content"))
                    ),
                    "logprob": first.get("logprob", item.get("logprob")),
                }
            )
        else:
            steps.append(
                {
                    "id": item.get("id"),
                    "tok_str": item.get("content"),
                    "logprob": item.get("logprob"),
                }
            )
    return steps
