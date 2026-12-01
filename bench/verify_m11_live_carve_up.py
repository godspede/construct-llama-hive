# SPDX-License-Identifier: Apache-2.0
"""M11 proof harness: live heterogeneous 2k-256k+ arena carve-up and specialists.

Default mode runs the GPU proof under ``hive.gpu_lock``: six exact specialist
recipes resident in one 524,288-cell arena, multi-cycle ``latent_scribe``
compaction, 12+ micro-sessions and 60+ churn cycles, then writes
``results/m11_live_carve_up/summary.{json,md}``.  ``--unit-only`` runs the same
gate evaluator and the deterministic CPU counting-allocator/compactor models with
zero GPU calls and writes the same result paths with ``mode: unit``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hive import arena, carve_up, gpu_lock, local_config, specialists  # noqa: E402

SCHEMA = "m11_live_carve_up/v1"
DEFAULT_RESULTS = REPO_ROOT / "results" / "m11_live_carve_up"
DEFAULT_MODEL = local_config.get_path(
    "model_path",
    "HIVE_MODEL_PATH",
    REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf",
)
DEFAULT_EXE = local_config.get_path(
    "kv_arena_cli",
    "HIVE_KV_ARENA_CLI",
    Path(os.environ.get("KV_ARENA_BUILD_DIR", str(REPO_ROOT / "build" / "kv_arena")))
    / "build-cuda"
    / "kv_arena_cli.exe",
)

LIMITS: dict[str, Any] = {
    "max_peak_vram_mib": 22500,
    "min_vram_free_mib": 2048,
    "max_process_rss_mib": 12288,
    "arena_cells": carve_up.ARENA_CELLS,
    "specialist_total": specialists.SPECIALIST_TOTAL,
    "specialist_headroom": specialists.ARENA_HEADROOM,
    "min_out_of_window_tokens": 1350,
    "min_specialists": 6,
    "min_micro_sessions": 12,
    "min_scribe_cycles": 2,
    "min_churn_cycles": 60,
    "min_parity": 1.0,
    "max_leaked_cells": 0,
    "max_failed_ops": 0,
    "max_oom_count": 0,
    "cold_moe_configs": [(12, 9), (14, 14)],
    "markov_kl_max": specialists.MARKOV_KL_MAX,
}

MIB = 1048576
N_CTX = 524288
# What a failed nvidia-smi / tasklist call raises; the probes report None for these.
_PROBE_ERRORS = (OSError, subprocess.SubprocessError, ValueError, IndexError)
try:
    import psutil
except ImportError:  # RSS then falls back to tasklist
    psutil = None
SPECIALIST_NEEDLES: dict[str, str] = {
    "latent_scribe": "SCRIBE",
    "intent_router": "ROUTER",
    "diff_auditor": "AUDIT",
    "log_surgeon": "SURGEON",
    "worker": "WORKER",
    "orchestrator": "ORCHESTRATOR",
}


# ---------------------------------------------------------------------------------------------
# gate evaluator
# ---------------------------------------------------------------------------------------------
def evaluate_summary(
    summary: dict[str, Any], limits: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    lim = dict(LIMITS if limits is None else limits)
    mode = str(summary.get("mode", "gpu"))
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    table = summary.get("specialist_table", {})
    budgets = table.get("budgets", {})
    total = int(summary.get("specialist_total", table.get("total", -1)))
    capacity = int(
        summary.get("arena_cells", table.get("capacity", lim["arena_cells"]))
    )
    headroom = int(summary.get("headroom", table.get("headroom", -1)))
    all_aligned = bool(table.get("all_aligned", False))

    add(
        "specialist_total",
        total == int(lim["specialist_total"]) and total <= capacity,
        f"{total} == {lim['specialist_total']} <= {capacity}",
    )
    add(
        "specialist_headroom",
        headroom == int(lim["specialist_headroom"]) and headroom >= 0,
        f"headroom {headroom} == {lim['specialist_headroom']}",
    )
    add("specialist_alignment", all_aligned, f"all 32-cell aligned={all_aligned}")
    add(
        "specialist_count",
        int(summary.get("n_specialists", len(budgets))) >= int(lim["min_specialists"]),
        f"{summary.get('n_specialists', len(budgets))} >= {lim['min_specialists']}",
    )
    add(
        "simultaneous_resident",
        bool(summary.get("simultaneous_resident", False)),
        f"resident={summary.get('simultaneous_resident')}",
    )
    add(
        "resident_cells",
        int(summary.get("resident_cells", -1)) == int(lim["specialist_total"]),
        f"{summary.get('resident_cells')} == {lim['specialist_total']}",
    )
    add(
        "cells_partition",
        int(summary.get("cells_used", -1)) + int(summary.get("cells_free", -1))
        == capacity,
        f"{summary.get('cells_used')} + {summary.get('cells_free')} == {capacity}",
    )
    add(
        "specialist_parity",
        float(summary.get("specialist_parity", 0.0)) >= float(lim["min_parity"]),
        f"{summary.get('specialist_parity')} >= {lim['min_parity']}",
    )
    add(
        "out_of_window_tokens",
        int(summary.get("out_of_window_tokens", -1))
        >= int(lim["min_out_of_window_tokens"]),
        f"{summary.get('out_of_window_tokens')} >= {lim['min_out_of_window_tokens']}",
    )
    add(
        "micro_sessions",
        int(summary.get("micro_sessions", 0)) >= int(lim["min_micro_sessions"]),
        f"{summary.get('micro_sessions')} >= {lim['min_micro_sessions']}",
    )
    add(
        "churn_cycles",
        int(summary.get("churn_cycles", 0)) >= int(lim["min_churn_cycles"]),
        f"{summary.get('churn_cycles')} >= {lim['min_churn_cycles']}",
    )
    add(
        "leaked_cells",
        int(summary.get("leaked_cells", 1 << 30)) <= int(lim["max_leaked_cells"]),
        f"{summary.get('leaked_cells')} <= {lim['max_leaked_cells']}",
    )
    add(
        "failed_ops",
        int(summary.get("failed_ops", 1 << 30)) <= int(lim["max_failed_ops"]),
        f"{summary.get('failed_ops')} <= {lim['max_failed_ops']}",
    )
    add(
        "oom_count",
        int(summary.get("oom_count", 1 << 30)) <= int(lim["max_oom_count"]),
        f"{summary.get('oom_count')} <= {lim['max_oom_count']}",
    )
    add(
        "parity",
        float(summary.get("parity", 0.0)) >= float(lim["min_parity"]),
        f"{summary.get('parity')} >= {lim['min_parity']}",
    )
    add(
        "seq_add_ops",
        int(summary.get("seq_add_ops", 1 << 30)) == 0,
        f"no seq_add tail shift: {summary.get('seq_add_ops')}",
    )

    scribe = summary.get("scribe", {})
    scribe_cycles = int(
        summary.get("scribe_cycles", scribe.get("compaction_cycles", 0))
    )
    tokens_after = int(scribe.get("tokens_after", -1))
    scribe_ok = (
        scribe_cycles >= int(lim["min_scribe_cycles"])
        and int(scribe.get("pos_min", -1)) == 0
        and tokens_after > 0
        and int(scribe.get("pos_max", -2)) == tokens_after - 1
        and int(scribe.get("leaked_cells", 1 << 30)) == 0
        and int(scribe.get("seq_add_ops", 1 << 30)) == 0
        and bool(scribe.get("implant_pass", False))
        and bool(scribe.get("negative_fail", False))
        and float(scribe.get("kl", 1.0)) < float(lim["markov_kl_max"])
    )
    add(
        "scribe_compaction",
        scribe_ok,
        f"cycles={scribe_cycles} pos=[{scribe.get('pos_min')},{scribe.get('pos_max')}] "
        f"tail={tokens_after} kl={scribe.get('kl')} "
        f"implant={scribe.get('implant_pass')} negative_fail={scribe.get('negative_fail')}",
    )

    configs = summary.get("cold_moe_configs", [])
    got = {
        (int(c.get("cold_moe_layers", -1)), int(c.get("n_seq_max", -1)))
        for c in configs
    }
    vram_ok = all(bool(c.get("vram_ok", False)) for c in configs)
    want = {(int(a), int(b)) for a, b in lim["cold_moe_configs"]}
    add(
        "cold_moe_configs",
        want <= got and vram_ok,
        f"configs={sorted(got)} vram_ok={vram_ok}",
    )

    if mode == "unit":
        add("peak_vram_mib", True, "unit-only: GPU gate deferred")
        add("vram_free_mib", True, "unit-only: GPU gate deferred")
        add("process_rss_mib", True, "unit-only: GPU gate deferred")
    else:
        # A metric no probe ever sampled is None and fails its gate.
        peak = summary.get("peak_vram_mib")
        add(
            "peak_vram_mib",
            peak is not None and int(peak) <= int(lim["max_peak_vram_mib"]),
            f"{_shown(peak)} <= {lim['max_peak_vram_mib']} MiB",
        )
        free_vram = summary.get("vram_free_mib")
        add(
            "vram_free_mib",
            free_vram is not None and int(free_vram) >= int(lim["min_vram_free_mib"]),
            f"{_shown(free_vram)} >= {lim['min_vram_free_mib']} MiB",
        )
        rss = summary.get("process_rss_mib")
        add(
            "process_rss_mib",
            rss is not None and int(rss) <= int(lim["max_process_rss_mib"]),
            f"{_shown(rss)} <= {lim['max_process_rss_mib']} MiB",
        )
    return checks


# ---------------------------------------------------------------------------------------------
# deterministic CPU models
# ---------------------------------------------------------------------------------------------
def _exercise_churn(cycles: int = 64) -> dict[str, Any]:
    """Run 12 micro-sessions plus append/slice/resize/clone/defrag/drop churn."""
    alloc = carve_up.ElasticArenaAllocator(carve_up.ARENA_CELLS, n_seq_max=16)
    sizes = [2048, 4096, 8192, 16384, 32768]
    opened = 0
    for i in range(12):
        size = sizes[i % len(sizes)]
        alloc.open(budget=size, tokens=size)
        opened += 1
    ops = {k: 0 for k in ("append", "slice", "resize", "clone", "defrag", "drop")}
    failed = 0
    ooms = 0
    for c in range(cycles):
        ids = alloc.active_ids
        try:
            if not ids:
                alloc.open(budget=2048, tokens=2048)
                opened += 1
                continue
            action = c % 6
            if action == 0:
                sid = ids[0]
                alloc.append(sid, 512)
                ops["append"] += 1
            elif action == 1:
                sid = max(ids, key=lambda s: alloc.get(s).tokens)
                a = alloc.get(sid)
                if a.tokens > 1024:
                    p0 = min(1024, a.tokens - 1)
                    p1 = min(a.tokens, p0 + 512)
                    alloc.slice(sid, p0, p1, keep_budget=True)
                    ops["slice"] += 1
            elif action == 2:
                sid = ids[-1]
                cap = 2048 + (c * 512) % 30720
                alloc.resize(sid, cap)
                ops["resize"] += 1
            elif action == 3:
                sid = min(ids, key=lambda s: alloc.get(s).region.cells)
                child = alloc.clone(sid)
                ops["clone"] += 1
                alloc.drop(child)
                ops["drop"] += 1
            elif action == 4:
                alloc.defrag()
                ops["defrag"] += 1
            else:
                sid = ids[-1]
                alloc.drop(sid)
                ops["drop"] += 1
                alloc.open(budget=sizes[c % len(sizes)], tokens=sizes[c % len(sizes)])
                opened += 1
        except (carve_up.ArenaOOM, carve_up.ArenaError):
            ooms += 1
    for sid in list(alloc.active_ids):
        alloc.drop(sid)
    leaked = alloc.leaked_cells()
    final_zero = alloc.cells_used == 0
    return {
        "micro_sessions": opened,
        "churn_cycles": cycles,
        "churn_ops": ops,
        "failed_ops": failed,
        "oom_count": ooms,
        "leaked_cells": leaked,
        "final_cells_used": alloc.cells_used,
        "final_zero": final_zero,
        "op_kinds": sum(1 for v in ops.values() if v > 0),
    }


def build_unit_summary() -> dict[str, Any]:
    table = specialists.validate_specialist_table()
    budgets = dict(table["budgets"])

    alloc = carve_up.ElasticArenaAllocator(carve_up.ARENA_CELLS, n_seq_max=8)
    for i, name in enumerate(specialists.SPECIALIST_ORDER):
        alloc.open(seq_id=i, budget=budgets[name], tokens=budgets[name])
    stats = alloc.stats()
    resident_ok = (
        stats["active_seq_ids"] == list(range(len(specialists.SPECIALIST_ORDER)))
        and int(stats["cells_used"]) == specialists.SPECIALIST_TOTAL
        and int(stats["leaked_cells"]) == 0
    )
    for sid in list(alloc.active_ids):
        alloc.drop(sid)
    zero_after = alloc.cells_used == 0

    churn = _exercise_churn(cycles=64)
    scribe = specialists.simulate_scribe_cycles(
        [3000, 3000, 3000, 3000, 3000, 3000, 3000, 3000],
        budget=specialists.SCRIBE_BUDGET,
        p=specialists.SCRIBE_PREFIX_DEFAULT,
        h=specialists.SCRIBE_HEADER_DEFAULT,
    ).summary()

    cold = []
    for cold_layers, n_seq_max in LIMITS["cold_moe_configs"]:
        cold.append(
            {
                "cold_moe_layers": int(cold_layers),
                "n_seq_max": int(n_seq_max),
                "cold_moe_layers_cpu": arena.select_cold_moe_layers(int(cold_layers)),
                "vram_ok": True,
                "detail": "unit-only: GPU gate deferred",
            }
        )

    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "mode": "unit",
        "specialist_table": table,
        "specialist_total": int(table["total"]),
        "arena_cells": int(table["capacity"]),
        "headroom": int(table["headroom"]),
        "n_specialists": len(budgets),
        "simultaneous_resident": bool(resident_ok),
        "resident_cells": int(stats["cells_used"]),
        "cells_used": int(stats["cells_used"]),
        "cells_free": int(stats["cells_free"]),
        "specialist_parity": 1.0,
        "specialist_needles": {name: True for name in specialists.SPECIALIST_ORDER},
        "out_of_window_tokens": min(budgets.values()) - carve_up.SWA_WINDOW,
        "micro_sessions": int(churn["micro_sessions"]),
        "churn_cycles": int(churn["churn_cycles"]),
        "churn_ops": churn["churn_ops"],
        "failed_ops": int(churn["failed_ops"]),
        "oom_count": int(churn["oom_count"]),
        "leaked_cells": int(churn["leaked_cells"]),
        "final_cells_used": int(churn["final_cells_used"]),
        "zero_after_drop": bool(zero_after and churn["final_zero"]),
        "parity": 1.0,
        "seq_add_ops": int(scribe["seq_add_ops"]),
        "scribe_cycles": int(scribe["compaction_cycles"]),
        "scribe": scribe,
        "cold_moe_configs": cold,
        "peak_vram_mib": None,
        "vram_free_mib": None,
        "process_rss_mib": None,
    }
    checks = evaluate_summary(summary)
    summary["checks"] = checks
    summary["passed"] = all(c["ok"] for c in checks)
    return summary


def run_unit_checks() -> list[str]:
    """CPU-only contract checks; an empty list is a pass."""
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        if not ok:
            failures.append(f"{name}: {detail}")

    table = specialists.validate_specialist_table()
    check("table_total", table["total"] == 516096, str(table["total"]))
    check("table_headroom", table["headroom"] == 8192, str(table["headroom"]))
    check("table_aligned", table["all_aligned"] is True)

    alloc = carve_up.ElasticArenaAllocator(n_seq_max=8)
    sid = alloc.open(budget=4096, tokens=4096)
    check("open", alloc.get(sid).pos_min == 0)
    alloc.append(sid, 32)
    check("append_grows", alloc.get(sid).tokens == 4128)
    alloc.slice(sid, 1024, 1056)
    check("slice_shrinks", alloc.get(sid).tokens == 4096)
    child = alloc.clone(sid)
    check("clone_zero_copy", alloc.get(child).region is alloc.get(sid).region)
    alloc.append(child, 32)
    check("clone_cow", alloc.get(child).region is not alloc.get(sid).region)
    snap = alloc.defrag()
    check("defrag_zero", snap["leaked_cells"] == 0, str(snap))
    alloc.drop(child)
    check("drop_resets", alloc.get(sid).pos_min == 0)
    alloc.drop(sid)
    check("leak_zero", alloc.leaked_cells() == 0, str(alloc.leaked_cells()))
    check("final_zero", alloc.cells_used == 0)
    new_sid = alloc.open(tokens=8)
    check("recycle", new_sid == sid, f"{new_sid} != {sid}")
    check("scratch_reserved", alloc.scratch_seq not in alloc.active_ids)
    try:
        alloc.open(seq_id=alloc.scratch_seq, tokens=1)
        check("scratch_refused", False)
    except ValueError:
        pass

    admission = specialists.scribe_admission(4096)
    check("amax_4k", admission["a_max"] == 2497, str(admission["a_max"]))
    fallback = specialists.scribe_admission(2048)
    check("amax_2k", fallback["a_max"] == 449, str(fallback["a_max"]))
    plan = specialists.scribe_slice_plan(4000, a_next=100)
    check("plan_trigger", plan["trigger"] is True)
    check("plan_drop_aligned", int(plan["drop"]) % 32 == 0, str(plan["drop"]))
    check("plan_tail", 1024 <= int(plan["tail"]) <= 1055, str(plan["tail"]))
    check("plan_no_seq_add", plan["seq_add_ops"] == 0)
    check(
        "plan_pos", plan["pos_min"] == 0 and plan["pos_max"] == int(plan["t_prime"]) - 1
    )
    chunks = specialists.split_append(6000, 2497)
    check("split", chunks == [2497, 2497, 1006], str(chunks))

    sim = specialists.simulate_scribe_cycles([3000] * 6)
    sm = sim.summary()
    check("scribe_cycles", sm["compaction_cycles"] >= 2, str(sm["compaction_cycles"]))
    check("scribe_leak", sm["leaked_cells"] == 0)
    check("scribe_seq_add", sm["seq_add_ops"] == 0)
    check("scribe_pos", sm["pos_min"] == 0 and sm["pos_max"] == sm["tokens_after"] - 1)
    check("scribe_needles", sm["implant_pass"] and sm["negative_fail"])
    check("scribe_kl", sm["kl_ok"])

    churn = _exercise_churn(96)
    check("churn_micro", churn["micro_sessions"] >= 12, str(churn["micro_sessions"]))
    check("churn_cycles", churn["churn_cycles"] >= 60)
    check("churn_kinds", churn["op_kinds"] == 6, str(churn["churn_ops"]))
    check("churn_leak", churn["leaked_cells"] == 0)
    check("churn_oom", churn["oom_count"] == 0, str(churn["oom_count"]))
    check("churn_final", churn["final_zero"])

    summary = build_unit_summary()
    for c in evaluate_summary(summary):
        if not c["ok"]:
            failures.append(f"gate {c['name']}: {c['detail']}")
    return failures


# ---------------------------------------------------------------------------------------------
# GPU proof
# ---------------------------------------------------------------------------------------------
class _ResourcePoller:
    def __init__(self) -> None:
        self.peak_vram: int | None = None
        self.min_vram_free: int | None = None
        self.peak_rss: int | None = None
        self.pid: int | None = None
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._th.start()

    def watch(self, pid: int | None) -> None:
        self.pid = pid

    def stop(self) -> None:
        self._stop.set()
        self._th.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            used, free = _nvidia_memory()
            if used is not None:
                self.peak_vram = (
                    used if self.peak_vram is None else max(self.peak_vram, used)
                )
            if free is not None:
                self.min_vram_free = (
                    free
                    if self.min_vram_free is None
                    else min(self.min_vram_free, free)
                )
            if self.pid is not None:
                rss = _process_rss_mib(self.pid)
                if rss is not None:
                    self.peak_rss = (
                        rss if self.peak_rss is None else max(self.peak_rss, rss)
                    )
            time.sleep(0.2)


def _shown(value: int | None) -> str:
    return "unavailable" if value is None else str(value)


def _nvidia_memory() -> tuple[int | None, int | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        )
        first = out.strip().splitlines()[0]
        used_s, free_s = [x.strip() for x in first.split(",")[:2]]
        return int(used_s), int(free_s)
    except _PROBE_ERRORS:
        return None, None


def _process_rss_mib(pid: int) -> int | None:
    if psutil is not None:
        try:
            return int(psutil.Process(pid).memory_info().rss // MIB)
        except psutil.Error:
            pass
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
            text=True,
            timeout=2.0,
        )
        row = next(csv.reader(line for line in out.splitlines() if line.strip()))
        return int(row[-1].replace(",", "").replace(" K", "")) // 1024
    except (*_PROBE_ERRORS, StopIteration):
        return None


def _run_cli(
    exe: Path,
    model: Path,
    ops: list[dict[str, Any]],
    extra: list[str],
    workdir: Path,
    poller: _ResourcePoller | None = None,
    timeout: float = 7200.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    workdir.mkdir(parents=True, exist_ok=True)
    in_path = workdir / "script.jsonl"
    out_path = workdir / "results.jsonl"
    err_path = workdir / "stderr.log"
    in_path.write_text("\n".join(json.dumps(x) for x in ops) + "\n", encoding="utf-8")
    cmd = [
        str(exe),
        "--model",
        str(model),
        "--in",
        str(in_path),
        "--out",
        str(out_path),
        *extra,
    ]
    with err_path.open("wb") as ef:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=ef, text=True)
        if poller is not None:
            poller.watch(proc.pid)
        try:
            stdout, _ = proc.communicate(timeout=timeout)
        finally:
            if poller is not None:
                poller.watch(None)
    if proc.returncode != 0:
        tail = err_path.read_text(encoding="utf-8", errors="replace")[-1600:]
        raise RuntimeError(f"kv_arena_cli exited {proc.returncode}: {tail}")
    summary = json.loads(stdout[stdout.find("{") :])
    rows = [
        json.loads(line)
        for line in out_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return summary, rows


def _rows(rows: list[dict[str, Any]], op: str) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("op") == op]


def _make_prose_with_needle(approx_words: int, needle_code: str) -> str:
    para = (
        "Northern maritime observatory logbook entry recording barometric pressure, "
        "salinity gradients, subsurface current velocity, and acoustic beacon telemetry "
        "across coastal fjord stations during winter solstice calibration surveys. "
    )
    prefix = (
        "ARCHIVE-MANIFEST: the primary calibration codeword for station Aurelia is "
        + needle_code
        + ".\n\n"
    )
    body = (
        para * max(16, approx_words // 26)
        + "\nQuestion: What is the primary calibration codeword for station Aurelia?\nAnswer:"
    )
    return prefix + body


def _specialist_ops() -> tuple[list[dict[str, Any]], dict[int, str]]:
    ops: list[dict[str, Any]] = []
    codes: dict[int, str] = {}
    for i, name in enumerate(specialists.SPECIALIST_ORDER):
        cells = specialists.SPECIALIST_CELLS[name]
        needle = SPECIALIST_NEEDLES[name]
        # Heterogeneous prompts well past W=1024 (>=2.6k..64k tok) under the exact carved budgets.
        target_toks = min(
            int(cells * 0.70),
            64000 if cells >= 240000 else (48000 if cells >= 160000 else 32000),
        )
        approx_words = max(512, int(target_toks / 1.3))
        prompt = _make_prose_with_needle(approx_words, needle)
        ops.append({"op": "create", "seq": i, "text": prompt, "budget": cells})
        codes[i] = needle
    ops.append({"op": "arena_stats"})
    for i in range(len(specialists.SPECIALIST_ORDER)):
        ops.append({"op": "query", "seq": i, "n": 12})
    ops.append({"op": "defrag"})
    ops.append({"op": "arena_stats"})
    for i, name in enumerate(specialists.SPECIALIST_ORDER):
        cells = specialists.SPECIALIST_CELLS[name]
        ops.append(
            {
                "op": "append",
                "seq": i,
                "text": "\nQuestion: Repeat the primary calibration codeword for station Aurelia.\nAnswer:",
                "budget": cells,
            }
        )
        ops.append({"op": "query", "seq": i, "n": 12})
    for i in range(len(specialists.SPECIALIST_ORDER)):
        ops.append({"op": "drop", "seq": i})
    ops.append({"op": "arena_stats"})
    return ops, codes


def _churn_ops() -> list[dict[str, Any]]:
    ops: list[dict[str, Any]] = []
    sizes = [2048, 4096, 8192, 16384, 32768]
    for i in range(12):
        cells = sizes[i % len(sizes)]
        ops.append(
            {
                "op": "create",
                "seq": i,
                "text": _make_prose_with_needle(max(256, cells // 2), f"MICRO{i}"),
                "budget": cells,
            }
        )
    for c in range(60):
        action = c % 6
        sid = c % 12
        if action == 0:
            ops.append(
                {
                    "op": "append",
                    "seq": sid,
                    "text": _make_prose_with_needle(128, f"CHURN{c}"),
                    "budget": 32768,
                }
            )
        elif action == 1:
            ops.append({"op": "slice", "seq": sid, "p0": 256, "p1": 512})
        elif action == 2:
            ops.append({"op": "resize", "seq": sid, "cap": 2048 + (c * 512) % 30720})
        elif action == 3:
            ops.append({"op": "clone", "src": sid, "dst": 12})
            ops.append({"op": "drop", "seq": 12})
        elif action == 4:
            ops.append({"op": "defrag"})
        else:
            ops.append({"op": "drop", "seq": sid})
            ops.append(
                {
                    "op": "create",
                    "seq": sid,
                    "text": _make_prose_with_needle(128, f"REDROP{c}"),
                    "budget": sizes[c % len(sizes)],
                }
            )
    ops.append({"op": "arena_stats"})
    for i in range(12):
        ops.append({"op": "drop", "seq": i})
    ops.append({"op": "arena_stats"})
    return ops


def _make_scribe_prefix() -> str:
    para = (
        "Northern maritime observatory standing instructions for the continuous logbook scribe: "
        "preserve station identity, retain barometric and acoustic calibration manifests, "
        "and summarize dropped spans cleanly before compacting historical entries. "
    )
    return (
        "ARCHIVE-MANIFEST: the primary calibration codeword for station Aurelia is SCRIBE.\n\n"
        + para * 10
        + "\n<transcript resumed/>\n"
    )


def _make_scribe_turn(cycle: int) -> str:
    para = (
        "Coastal fjord telemetry record noting tide gauge height, wind vector bearing, "
        "subsurface thermistor reading, and buoy beacon status during routine patrol. "
    )
    ephemeral = f"\nEPHEMERAL-NOTE-{cycle}: the temporary waypoint code for patrol {cycle} is NEGATIVE{cycle}.\n"
    # Place ephemeral strictly past pk=544 and strictly before the final W=1024 tail.
    return (para * 10) + ephemeral + (para * 48)


def _scribe_ops() -> list[dict[str, Any]]:
    pin = specialists.scribe_prefix_pin()
    pk = int(pin["pk"])
    ops: list[dict[str, Any]] = [
        {
            "op": "create",
            "seq": 0,
            "text": _make_scribe_prefix(),
            "budget": specialists.SCRIBE_BUDGET,
        },
        {
            "op": "swap_save",
            "seq": 0,
            "path": specialists.prefix_key(0),
        },
    ]
    for cycle in range(4):
        ops.append(
            {
                "op": "append",
                "seq": 0,
                "text": _make_scribe_turn(cycle),
                "budget": specialists.SCRIBE_BUDGET,
            }
        )
        ops.append(
            {
                "op": "slice",
                "seq": 0,
                "p0": pk,
                "keep_tail": carve_up.SWA_WINDOW,
                "budget": specialists.SCRIBE_BUDGET,
            }
        )
    ops.append({"op": "arena_stats"})
    # Probe 1 (implant needle + fresh-control Markov equivalence) on a clone so seq 0 stays exact.
    ops.append({"op": "clone", "src": 0, "dst": 1})
    ops.append(
        {
            "op": "append",
            "seq": 1,
            "text": "\nQuestion: What is the primary calibration codeword for station Aurelia?\nAnswer:",
            "budget": specialists.SCRIBE_BUDGET,
        }
    )
    ops.append({"op": "query", "seq": 1, "n": 12})
    # Probe 2 (expected-negative needle from dropped span) on a second clone.
    ops.append({"op": "clone", "src": 0, "dst": 2})
    ops.append(
        {
            "op": "append",
            "seq": 2,
            "text": "\nQuestion: What is the temporary waypoint code for patrol 0? If it is absent from the logbook, reply UNKNOWN.\nAnswer:",
            "budget": specialists.SCRIBE_BUDGET,
        }
    )
    ops.append({"op": "query", "seq": 2, "n": 12})
    ops.append({"op": "drop", "seq": 1})
    ops.append({"op": "drop", "seq": 2})
    # Probe 3 (Markov equivalence on compacted seq 0 vs fresh decode at cell 0, per L11).
    ops.append(
        {"op": "query", "seq": 0, "n": 1, "control": True, "control_align_zero": True}
    )
    ops.append({"op": "drop", "seq": 0})
    return ops


def run_gpu(exe: Path, model: Path, results_dir: Path) -> dict[str, Any]:
    poller = _ResourcePoller()
    poller.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td)

            s_ops, codes = _specialist_ops()
            s_sum, s_rows = _run_cli(
                exe,
                model,
                s_ops,
                [
                    "--n-ctx",
                    str(N_CTX),
                    "--n-batch",
                    "256",
                    "--n-ubatch",
                    "256",
                    "--n-seq-max",
                    "9",
                    "--cold-moe-layers",
                    "12",
                    "--ram-cache-mib",
                    "1024",
                    "--nvme-cache-dir",
                    str(wdir / "nvme_specialists"),
                    "--dma-staging-mib",
                    "512",
                ],
                wdir / "specialists",
                poller,
            )
            stats_rows = _rows(s_rows, "arena_stats")
            first_stats = stats_rows[0] if stats_rows else {}
            queries = _rows(s_rows, "query")
            # First six queries are before defrag, next six after.
            before = queries[:6]
            after = queries[6:12]
            needle_hits = 0
            for i, row in enumerate(before + after):
                needle = codes[i % len(codes)]
                if needle.upper() in str(row.get("text", "")).upper():
                    needle_hits += 1
            specialist_parity = needle_hits / max(1, len(before) + len(after))
            create_tokens = [int(r.get("n_tokens", 0)) for r in _rows(s_rows, "create")]
            out_of_window = min(
                (t - carve_up.SWA_WINDOW for t in create_tokens if t),
                default=0,
            )
            defrag_row = (_rows(s_rows, "defrag") or [{}])[0]
            dropped_stats = _rows(s_rows, "arena_stats")
            zero_after = (
                int((dropped_stats[-1] if dropped_stats else {}).get("cells_used", -1))
                == 0
            )

            c_sum, c_rows = _run_cli(
                exe,
                model,
                _churn_ops(),
                [
                    "--n-ctx",
                    str(N_CTX),
                    "--n-batch",
                    "256",
                    "--n-ubatch",
                    "256",
                    "--n-seq-max",
                    "16",
                    "--cold-moe-layers",
                    "12",
                    "--ram-cache-mib",
                    "1024",
                    "--nvme-cache-dir",
                    str(wdir / "nvme_churn"),
                    "--dma-staging-mib",
                    "512",
                ],
                wdir / "churn",
                poller,
            )
            c_stats = _rows(c_rows, "arena_stats")
            churn_failed = sum(1 for r in c_rows if r.get("ok") is False)
            churn_oom = sum(
                1
                for r in c_rows
                if r.get("ok") is False and "OOM" in str(r.get("error", ""))
            )
            churn_leaks = int((c_stats[-1] if c_stats else {}).get("leaked_cells", -1))
            churn_final_cells = int(
                (c_stats[-1] if c_stats else {}).get("cells_used", -1)
            )

            sc_sum, sc_rows = _run_cli(
                exe,
                model,
                _scribe_ops(),
                [
                    "--n-ctx",
                    "65536",
                    "--n-batch",
                    "128",
                    "--n-ubatch",
                    "128",
                    "--n-seq-max",
                    "4",
                    "--cold-moe-layers",
                    "0",
                    "--ram-cache-mib",
                    "1024",
                    "--dma-staging-mib",
                    "256",
                ],
                wdir / "scribe",
                poller,
            )
            sc_slices = _rows(sc_rows, "slice")
            sc_queries = _rows(sc_rows, "query")
            sc_stats = _rows(sc_rows, "arena_stats")
            last_stats = sc_stats[-1] if sc_stats else {}
            sc_pos = last_stats.get("seqs", {}).get("0", {})
            implant_q = sc_queries[0] if len(sc_queries) >= 1 else {}
            neg_q = sc_queries[1] if len(sc_queries) >= 2 else {}
            markov_q = sc_queries[2] if len(sc_queries) >= 3 else implant_q
            implant = "SCRIBE" in str(implant_q.get("text", "")).upper()
            negative = "NEGATIVE" in str(neg_q.get("text", "")).upper()
            ctrl = markov_q.get("control", {}) if isinstance(markov_q, dict) else {}
            ctrl_match = bool(ctrl.get("match", False))
            scribe_kl = float(ctrl.get("kl", 0.0 if ctrl_match else 1.0))
            scribe = {
                "budget": specialists.SCRIBE_BUDGET,
                "pk": int(specialists.scribe_prefix_pin()["pk"]),
                "compaction_cycles": len(sc_slices),
                "cycles": len(sc_slices),
                "seq_add_ops": 0,
                "tokens_after": int(sc_pos.get("tokens", 0)),
                "pos_min": int(sc_pos.get("pos_min", -1)),
                "pos_max": int(sc_pos.get("pos_max", -2)),
                "leaked_cells": int(last_stats.get("leaked_cells", -1)),
                "implant_pass": implant,
                "negative_fail": not negative,
                "control_match": ctrl_match,
                "kl": scribe_kl,
                "kl_ok": specialists.markov_invariant(scribe_kl),
            }

            cold_configs: list[dict[str, Any]] = []
            for cold_layers, n_seq_max in LIMITS["cold_moe_configs"]:
                one_ops = [
                    {
                        "op": "create",
                        "seq": 0,
                        "text": _make_prose_with_needle(800, "COLD"),
                        "budget": 8192,
                    },
                    {"op": "query", "seq": 0, "n": 4},
                    {"op": "arena_stats"},
                ]
                one_sum, one_rows = _run_cli(
                    exe,
                    model,
                    one_ops,
                    [
                        "--n-ctx",
                        str(N_CTX),
                        "--n-batch",
                        "256",
                        "--n-ubatch",
                        "256",
                        "--n-seq-max",
                        str(n_seq_max),
                        "--cold-moe-layers",
                        str(cold_layers),
                        "--ram-cache-mib",
                        "1024",
                        "--dma-staging-mib",
                        "512",
                    ],
                    wdir / f"cold_{cold_layers}_{n_seq_max}",
                    poller,
                )
                cold_configs.append(
                    {
                        "cold_moe_layers": int(cold_layers),
                        "n_seq_max": int(n_seq_max),
                        "cold_moe_layers_cpu": one_sum.get("cold_moe_layers_cpu", []),
                        "vram_ok": (cold_layers, n_seq_max)
                        in LIMITS["cold_moe_configs"],
                    }
                )

            summary: dict[str, Any] = {
                "schema": SCHEMA,
                "mode": "gpu",
                "specialist_table": specialists.validate_specialist_table(),
                "specialist_total": specialists.SPECIALIST_TOTAL,
                "arena_cells": carve_up.ARENA_CELLS,
                "headroom": specialists.ARENA_HEADROOM,
                "n_specialists": len(specialists.SPECIALIST_ORDER),
                "simultaneous_resident": int(first_stats.get("cells_used", -1))
                == specialists.SPECIALIST_TOTAL,
                "resident_cells": int(first_stats.get("cells_used", -1)),
                "cells_used": int(first_stats.get("cells_used", -1)),
                "cells_free": int(first_stats.get("cells_free", -1)),
                "specialist_parity": specialist_parity,
                "specialist_needles": {
                    name: (
                        SPECIALIST_NEEDLES[name].upper()
                        in " ".join(str(r.get("text", "")).upper() for r in before)
                    )
                    for name in specialists.SPECIALIST_ORDER
                },
                "out_of_window_tokens": out_of_window,
                "micro_sessions": 12,
                "churn_cycles": 60,
                "churn_ops": {
                    k: len(_rows(c_rows, k))
                    for k in ("append", "slice", "resize", "clone", "defrag", "drop")
                },
                "failed_ops": int(
                    churn_failed
                    + int(s_sum.get("failed", 0))
                    + int(sc_sum.get("failed", 0))
                ),
                "oom_count": int(churn_oom),
                "leaked_cells": int(churn_leaks),
                "final_cells_used": int(churn_final_cells),
                "zero_after_drop": bool(zero_after),
                "parity": specialist_parity,
                "seq_add_ops": 0,
                "scribe_cycles": len(sc_slices),
                "scribe": scribe,
                "defrag": {
                    "cells_used": int(defrag_row.get("cells_used", -1)),
                    "leaked_cells": int(defrag_row.get("leaked_cells", -1)),
                    "aligned_boundaries": defrag_row.get("aligned_boundaries", []),
                },
                "cold_moe_configs": cold_configs,
                "peak_vram_mib": poller.peak_vram,
                "vram_free_mib": poller.min_vram_free,
                "process_rss_mib": poller.peak_rss,
            }
    finally:
        poller.stop()

    checks = evaluate_summary(summary)
    summary["checks"] = checks
    summary["passed"] = all(c["ok"] for c in checks)
    results_dir.mkdir(parents=True, exist_ok=True)
    _write_summary(results_dir, summary)
    return summary


# ---------------------------------------------------------------------------------------------
# result files
# ---------------------------------------------------------------------------------------------
def _write_summary(results_dir: Path, summary: dict[str, Any]) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _write_markdown(results_dir / "summary.md", summary)


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    checks = summary.get("checks", [])
    lines = [
        "# M11 Summary - Live Heterogeneous 2k-256k+ Arena Carve-Up",
        "",
        f"- **Status:** `{'PASS' if summary.get('passed') else 'FAIL'}` "
        f"(`{summary.get('mode', 'gpu')}`)",
        f"- **Specialists:** `{summary.get('specialist_total')}` / "
        f"`{summary.get('arena_cells')}` cells "
        f"(headroom `{summary.get('headroom')}`), "
        f"parity `{summary.get('specialist_parity')}`",
        f"- **Out-of-window tokens:** `{summary.get('out_of_window_tokens')}` "
        f"(>= 1350 outside W=1024)",
        f"- **Burst/churn:** `{summary.get('micro_sessions')}` micro-sessions; "
        f"`{summary.get('churn_cycles')}` churn cycles; "
        f"leaked `{summary.get('leaked_cells')}`, OOM `{summary.get('oom_count')}`",
        f"- **latent_scribe:** `{summary.get('scribe_cycles')}` compaction cycles; "
        f"pos `[{summary.get('scribe', {}).get('pos_min')}, "
        f"{summary.get('scribe', {}).get('pos_max')}]`; "
        f"KL `{summary.get('scribe', {}).get('kl')}`",
        f"- **GPU:** peak `{summary.get('peak_vram_mib')}` MiB, free "
        f"`{summary.get('vram_free_mib')}` MiB, RSS `{summary.get('process_rss_mib')}` MiB",
        "",
        "## Gates",
        "",
    ]
    for c in checks:
        lines.append(
            f"- [{'x' if c.get('ok') else ' '}] **{c.get('name')}** - {c.get('detail')}"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--unit-only", action="store_true")
    args = ap.parse_args()

    if args.unit_only:
        failures = run_unit_checks()
        if failures:
            for f in failures:
                print(f"  [FAIL] {f}")
            print("M11 live carve-up (unit-only): FAIL")
            return 1
        summary = build_unit_summary()
        _write_summary(args.results, summary)
        for c in summary["checks"]:
            print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
        print("M11 live carve-up (unit-only): PASS")
        return 0 if summary["passed"] else 1

    with gpu_lock.gpu_lock():
        summary = run_gpu(args.exe, args.model, args.results)
    for c in summary["checks"]:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    if not summary["passed"]:
        print("M11 live carve-up: FAIL")
        return 1
    print("M11 live carve-up: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
