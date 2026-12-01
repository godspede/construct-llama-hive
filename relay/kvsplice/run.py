"""kvsplice driver: builds the inputs, runs kvsplice.exe, scores and summarises.  Docs: the module notes below, SUMMARY in summary.md.

    python relay/kvsplice/run.py cpu-small            # CPU gate + small relocation + small splice (K 2,4; T 512), minutes
    python relay/kvsplice/run.py gpu                  # the operator's run: takes the GPU lock (HIVE_GPU_LOCK), stops past 22.5 GiB VRAM
    python relay/kvsplice/run.py summarize            # rebuild summary.md from the jsonl files already in the output directory
    python relay/kvsplice/run.py inputs --out DIR     # only write the case files

What llama.cpp's Inkling does that matters here (read from <HIVE_SCRATCH_ROOT>\\relay\\src, see summary.md):
 - no RoPE; the relative bias reads the distance ubatch.pos[i] - cell_pos(j) from the cache's own cell positions (set_input_relative_pos),
   and the full-attention layers scale q and r by log(pos + 1) of the query's position (tau, from inp_pos).  So a stored K or V never
   depends on its own position directly, only through what it was computed from.
 - 5 of 6 layers are sliding window (1024) over a hybrid iSWA cache; --swa-full (the default here) keeps every SWA cell.
 - every layer also has short causal convolutions whose last n_conv-1 inputs live in ONE recurrent state per sequence.
   seq_cp of that state ignores the position range (the destination's state becomes the source's end state); seq_add only moves its pos.
 - a looped build (inkling2_loop) gives each pass its own cache slots; the plain inkling2 model has no loop.
"""

import os
import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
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
# ruff: noqa: E501
import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_SCRATCH, "relay", "kvsplice")
EXE_CPU = os.path.join(_SCRATCH, "relay", "kvsplice-build-cpu", "kvsplice.exe")
EXE_CUDA = os.path.join(_SCRATCH, "relay", "kvsplice-build-cuda-fa", "kvsplice.exe")
VRAM_LIMIT_MIB = 22200
# Available host RAM below this floor kills the servers.
RAM_FLOOR_MIB = 6144
# A probe that fails this many times in a row counts as an over-limit reading.
MAX_PROBE_FAILURES = 3
from kvsplice_lib import (  # noqa: E402, F401
    ASSISTANT_OPEN,
    CHARS_PER_TOKEN,
    COLOURS,
    DOCS_MARK,
    FIELDS,
    FILLER,
    ORIGINS,
    exact_match,
    gate_verdict,
    make_doc,
    make_filler_text,
    make_gate_case,
    make_multihop_splice_case,
    make_records,
    make_relocation_case,
    make_splice_case,
    mean,
    norm_answer,
    pct,
    read_jsonl,
    record_line,
    records_per_doc,
    render_chat,
    summarize_multihop,
    summarize_relocation,
    summarize_splice,
    timing_rows,
    with_template,
    write_summary,
)


# ---- running the tool -------------------------------------------------------------------------------------------------------
def write_cases(path, cases):
    with open(path, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(
                json.dumps(c if "head_text" in c else with_template(dict(c))) + "\n"
            )


def run_tool(
    exe, mode, cases_path, out_path, extra=(), env=None, proc_cb=None, timeout=None
):
    if os.path.exists(out_path):
        os.remove(out_path)
    cmd = [
        exe,
        "--model",
        MODEL,
        "--mode",
        mode,
        "--in",
        cases_path,
        "--out",
        out_path,
        *extra,
    ]
    print("run:", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL)
    if proc_cb:
        proc_cb(p)
    try:
        return p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        return -9


ALL_MODES = ("gate", "relocation", "splice", "multihop", "timing")
STAGE_SPEC = (
    ("gate", "gate", "gate"),
    ("relocation", "relocation", "relocation"),
    ("splice", "splice", "splice"),
    ("multihop", "splice", "multihop"),
    ("timing", "splice", "timing_raw"),
)


def parse_only(only):
    if not only:
        return None
    if isinstance(only, str):
        items = [x.strip() for x in only.split(",") if x.strip()]
    else:
        items = [str(x).strip() for x in only if str(x).strip()]
    bad = [x for x in items if x not in ALL_MODES]
    if bad:
        raise ValueError(
            f"unknown --only mode(s): {', '.join(bad)}; expected subset of {', '.join(ALL_MODES)}"
        )
    return set(items)


def plan(profile, seed=1, n_splice=None):
    """Case files by profile.  cpu: T 512, K 2 and 4, few questions; gpu: the brief's whole grid."""
    if profile == "cpu":
        return {
            "gate": [make_gate_case(seed)],
            "relocation": [make_relocation_case(seed, 512, i) for i in range(2)],
            "splice": [
                make_splice_case(seed, K, 512, i) | {"R": [0, 64, 256]}
                for K in (2, 4)
                for i in range(K * 3 if n_splice is None else min(K * 3, n_splice))
            ],
            "multihop": [
                make_multihop_splice_case(seed, 2, 512, i) | {"R": [0, 64, 256]}
                for i in range(4)
            ],
            "timing": [],
        }
    n_spl = 100 if n_splice is None else n_splice
    cases = {
        "gate": [make_gate_case(seed, 512), make_gate_case(seed, 2048)],
        "relocation": [
            make_relocation_case(seed, p, i)
            for p, n in ((512, 8), (2048, 8), (8192, 8), (16384, 4), (32768, 4))
            for i in range(n)
        ],
        "splice": [
            make_splice_case(seed, K, T, i) | {"R": [0, 64, 256]}
            for K in (2, 4, 8)
            for T in (512, 2048)
            for i in range(n_spl)
        ],
        "multihop": [
            make_multihop_splice_case(seed, K, T, i) | {"R": [0, 64, 256]}
            for K in (2, 4)
            for T in (512, 2048)
            for i in range(20)
        ],
        # 4k, 16k, 32k total tokens as 4 documents each
        "timing": [
            make_splice_case(seed, 4, T, 0)
            | {"id": f"t-{4 * T // 1024}k", "R": [0, 64, 256]}
            for T in (1024, 4096, 8192)
        ],
    }
    return cases


def run_profile(
    profile, exe, outdir, extra, env=None, proc_cb=None, only=None, n_splice=None
):
    os.makedirs(outdir, exist_ok=True)
    selected = parse_only(only)
    cases = plan(profile, n_splice=n_splice)
    rc = 0
    for key, mode, fname in STAGE_SPEC:
        if selected is not None and key not in selected:
            continue
        if not cases.get(key):
            continue
        cp = os.path.join(outdir, f"cases-{fname}.jsonl")
        write_cases(cp, cases[key])
        ex = list(extra) + (["--ngen", "1"] if fname == "timing_raw" else [])
        r = run_tool(
            exe, mode, cp, os.path.join(outdir, f"{fname}.jsonl"), ex, env, proc_cb
        )
        rc = rc or r
        if fname == "gate":
            g = gate_verdict(read_jsonl(os.path.join(outdir, "gate.jsonl")))
            if not g or not all(x["pass"] for x in g):
                print("GATE FAILED, stopping:", g, flush=True)
                return 3
    return rc


def vram_mib():
    o = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    fields = o.split()
    if not fields:
        raise ValueError("nvidia-smi returned no memory.used reading")
    return int(fields[0])


def avail_ram_mib() -> int:
    if sys.platform != "win32":
        return (
            os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // (1024 * 1024)
        )
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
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

    ms = MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        raise ctypes.WinError()
    return int(ms.ullAvailPhys // (1024 * 1024))


def gpu_main(args):
    sys.path.insert(0, os.path.dirname(HERE))
    import panel_sweep as PS  # the GPU lock, as swarm_bench.py uses it

    PS.NAME = "gpu-host-kvsplice"
    if not PS.acquire_lock():
        print("could not take the GPU lock")
        return 4
    stop, peak, over = threading.Event(), [None], threading.Event()
    procs = []

    def watch():
        consecutive_failures = 0
        while not stop.is_set():
            unsafe = False
            try:
                v = vram_mib()
                peak[0] = v if peak[0] is None else max(peak[0], v)
                unsafe = v > VRAM_LIMIT_MIB or avail_ram_mib() < RAM_FLOOR_MIB
                consecutive_failures = 0
            except (OSError, subprocess.SubprocessError, ValueError):
                consecutive_failures += 1
                # An unreadable probe is not a safe one.
                unsafe = consecutive_failures >= MAX_PROBE_FAILURES
            if unsafe:
                over.set()
                for p in procs:
                    p.kill()
            stop.wait(1.0)

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    profile = args.profile or "gpu"
    exe = args.exe or EXE_CUDA
    ctk = getattr(args, "ctk", "q8_0")
    ctv = getattr(args, "ctv", "q8_0")
    extra = [
        "--threads",
        "4",
        "--n-batch",
        "4096",
        "--n-ubatch",
        "1024",
        "--fa",
        "--ctk",
        ctk,
        "--ctv",
        ctv,
        "--no-mmap",
    ]
    if args.no_swa_full:
        extra.append("--no-swa-full")
    try:
        env = dict(
            os.environ,
            KVSPLICE_NGL="99",
            INKLING_FA_REL=os.environ.get("INKLING_FA_REL", "1"),
        )
        rc = run_profile(
            profile,
            exe,
            args.out,
            extra,
            env,
            procs.append,
            only=args.only,
            n_splice=args.n_splice,
        )
    finally:
        stop.set()
        t.join(5)
        PS.release_lock()
    peak_txt = "unavailable" if peak[0] is None else f"{peak[0]} MiB"
    print(f"peak VRAM {peak_txt}; over limit: {over.is_set()}")
    with open(os.path.join(args.out, "gpu-peak-vram.txt"), "w", encoding="utf-8") as f:
        f.write(f"{peak_txt} peak; limit {VRAM_LIMIT_MIB}; over={over.is_set()}\n")
    swa_note = " (--no-swa-full)" if args.no_swa_full else ""
    write_summary(args.out, f"GPU run{swa_note}. Peak VRAM {peak_txt}.")
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cmd", choices=["cpu-small", "gpu", "summarize", "inputs"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--exe", default=None, help="override path to kvsplice.exe")
    ap.add_argument(
        "--no-swa-full",
        action="store_true",
        help="forward --no-swa-full to kvsplice.exe",
    )
    ap.add_argument(
        "--only",
        default=None,
        help="comma-separated subset of modes: gate,relocation,splice,multihop,timing",
    )
    ap.add_argument(
        "--n-splice",
        type=int,
        default=None,
        help="cap cases per (K, T) cell in splice mode",
    )
    ap.add_argument(
        "--profile",
        choices=["cpu", "gpu"],
        default=None,
        help="override case plan profile (cpu or gpu)",
    )
    ap.add_argument(
        "--ctk",
        default="q8_0",
        choices=["f16", "q8_0", "q4_0"],
        help="KV cache K type for GPU runs (default: q8_0)",
    )
    ap.add_argument(
        "--ctv",
        default="q8_0",
        choices=["f16", "q8_0", "q4_0"],
        help="KV cache V type for GPU runs (default: q8_0)",
    )
    args = ap.parse_args(argv)
    try:
        selected = parse_only(args.only)
    except ValueError as ex:
        ap.error(str(ex))
    if args.n_splice is not None and args.n_splice < 0:
        ap.error("--n-splice must be >= 0")
    os.makedirs(args.out, exist_ok=True)
    if args.cmd == "summarize":
        write_summary(args.out)
        return 0
    if args.cmd == "inputs":
        profile = args.profile or "gpu"
        for k, v in plan(profile, n_splice=args.n_splice).items():
            if selected is not None and k not in selected:
                continue
            write_cases(os.path.join(args.out, f"cases-{k}.jsonl"), v)
        return 0
    if args.cmd == "gpu":
        return gpu_main(args)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    profile = args.profile or "cpu"
    exe = args.exe or EXE_CPU
    extra = ["--threads", str(args.threads), "--n-batch", "1024", "--n-ubatch", "256"]
    if args.no_swa_full:
        extra.append("--no-swa-full")
    rc = run_profile(
        profile, exe, args.out, extra, env, only=args.only, n_splice=args.n_splice
    )
    swa_note = " (--no-swa-full)" if args.no_swa_full else ""
    write_summary(
        args.out,
        f"CPU run{swa_note} (CUDA_VISIBLE_DEVICES empty, CPU-only build), T = 512, small settings.",
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
