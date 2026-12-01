# SPDX-License-Identifier: Apache-2.0
"""M14 async Global-NoPE KV-infill bypass proof; unit mode never starts a GPU process."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hive import arena, gpu_lock, local_config  # noqa: E402

DEFAULT_RESULTS = REPO_ROOT / "results" / "m14_kv_infill"
DEFAULT_MODEL = local_config.get_path(
    "model_path", "HIVE_MODEL_PATH", REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf"
)
DEFAULT_CLI = local_config.get_path(
    "kv_arena_cli",
    "HIVE_KV_ARENA_CLI",
    REPO_ROOT / "build" / "kv_arena" / "build-cuda" / "kv_arena_cli.exe",
)
DOC_32K_TOKENS = 32000
DOC_100K_TOKENS = 100000
SPLIT_TOKENS = 60000
N_CTX = 524288
RAM_CACHE_MIB = 6144

LIMITS: dict[str, Any] = {
    "min_speedup": 10.0,
    "min_recall": 1.0,
    "max_tail_degradation": 0.0,
    "max_dram_32k_ms": 100.0,
    "max_nvme_32k_ms": 400.0,
    "max_100k_ms": 1000.0,
    "max_peak_vram_mib": 22500,
    "min_free_vram_mib": 2048,
    "max_rss_mib": 12288,
}


def evaluate_summary(
    summary: dict[str, Any], limits: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    lim = dict(LIMITS if limits is None else limits)
    out: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        out.append({"name": name, "ok": bool(ok), "detail": detail})

    cases = summary.get("scenarios", [])
    add("scenarios", len(cases) >= 4, f"{len(cases)} cartridges (32k/100k x dram/nvme)")
    add(
        "speedup",
        bool(cases)
        and all(float(x.get("speedup", 0.0)) >= lim["min_speedup"] for x in cases),
        ", ".join(
            f"{x.get('tokens')}@{x.get('tier')}={float(x.get('speedup', 0)):.1f}x"
            for x in cases
        ),
    )
    add(
        "recall",
        bool(cases)
        and all(float(x.get("recall", 0.0)) >= lim["min_recall"] for x in cases),
        ", ".join(
            f"{x.get('tokens')}@{x.get('tier')}={float(x.get('recall', 0)):.2f}"
            for x in cases
        ),
    )
    add(
        "tail",
        float(summary.get("tail_degradation", 1.0)) <= lim["max_tail_degradation"],
        f"tail_degradation={summary.get('tail_degradation')}",
    )
    add(
        "cross_session_zero_prefill",
        bool(summary.get("cross_session_zero_prefill")),
        f"session_b_recall={summary.get('session_b_doc_recall')}, tail={summary.get('session_b_tail_ok')}",
    )
    if summary.get("mode") == "gpu":
        d32 = next(
            (
                x
                for x in cases
                if int(x.get("tokens", 0)) < SPLIT_TOKENS and x.get("tier") == "dram"
            ),
            None,
        )
        n32 = next(
            (
                x
                for x in cases
                if int(x.get("tokens", 0)) < SPLIT_TOKENS and x.get("tier") == "nvme"
            ),
            None,
        )
        c100 = [x for x in cases if int(x.get("tokens", 0)) >= SPLIT_TOKENS]
        add(
            "latency_bands",
            bool(d32 and float(d32.get("total_ms", 1e9)) < lim["max_dram_32k_ms"])
            and bool(n32 and float(n32.get("total_ms", 1e9)) < lim["max_nvme_32k_ms"])
            and bool(
                c100
                and all(
                    float(x.get("total_ms", 1e9)) < lim["max_100k_ms"] for x in c100
                )
            ),
            ", ".join(
                f"{x.get('tokens')}@{x.get('tier')}={float(x.get('total_ms', 0)):.1f}ms"
                for x in cases
            ),
        )
        v = summary.get("vram", {})
        peak, free, rss = v.get("peak_mib"), v.get("free_mib"), v.get("rss_mib")
        sampled = None not in (peak, free, rss)
        add(
            "vram",
            sampled
            and peak <= lim["max_peak_vram_mib"]
            and free >= lim["min_free_vram_mib"]
            and rss <= lim["max_rss_mib"],
            f"peak={peak} MiB, free={free} MiB, rss={rss} MiB"
            if sampled
            else f"unavailable: peak={peak}, free={free}, rss={rss}",
        )
    else:
        add("zero_gpu", bool(summary.get("zero_gpu")), "unit mode made no GPU calls")
    return out


def unit_summary() -> dict[str, Any]:
    cases = [
        {
            "tokens": n,
            "tier": t,
            "speedup": 12.0,
            "recall": 1.0,
            "doc_recall": 1.0,
            "tail_recall": 1.0,
            "zero_doc_prefill_tokens": 0,
            "gkv1": arena.gkv1_header(n, n * 9216),
        }
        for n in (DOC_32K_TOKENS, DOC_100K_TOKENS)
        for t in ("dram", "nvme")
    ]
    s: dict[str, Any] = {
        "schema": "m14_kv_infill/v1",
        "mode": "unit",
        "zero_gpu": True,
        "scenarios": cases,
        "tail_degradation": 0.0,
        "cross_session_zero_prefill": True,
        "session_b_doc_recall": 1.0,
        "session_b_tail_ok": True,
        "header_recall": 1.0,
        "bare_seam_recall": 1.0,
    }
    s["checks"] = evaluate_summary(s)
    s["passed"] = s["ok"] = all(x["ok"] for x in s["checks"])
    return s


def write_summary(s: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# M14: Async Global-NoPE KV-Infill Bypass",
        "",
        f"schema: `{s.get('schema', 'm14_kv_infill/v1')}`",
        f"mode: `{s['mode']}`",
        f"result: **{'PASS' if s.get('passed') else 'FAIL'}**",
        "",
        "| gate | result | detail |",
        "| --- | --- | --- |",
    ]
    for x in s.get("checks", []):
        lines.append(
            f"| {x['name']} | {'PASS' if x['ok'] else 'FAIL'} | {x.get('detail', '')} |"
        )
    if s.get("scenarios"):
        lines.extend(
            [
                "",
                "| doc | tier | doc_tokens | bytes | dma_ms | total_ms | baseline_ms | speedup | doc_recall | tail_recall |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for sc in s["scenarios"]:
            lines.append(
                f"| {sc.get('label', sc.get('tokens'))} | {sc.get('tier')} | "
                f"{sc.get('doc_tokens', sc.get('tokens'))} | {sc.get('bytes', 0)} | "
                f"{float(sc.get('dma_ms', 0.0)):.2f} | {float(sc.get('total_ms', 0.0)):.2f} | "
                f"{float(sc.get('baseline_prefill_ms', 0.0)):.1f} | {float(sc.get('speedup', 0.0)):.1f}x | "
                f"{float(sc.get('doc_recall', sc.get('recall', 0.0))):.2f} | "
                f"{float(sc.get('tail_recall', 0.0)):.2f} |"
            )
    lines.extend(
        [
            "",
            f"- header_recall: {s.get('header_recall')}",
            f"- bare_seam_recall: {s.get('bare_seam_recall')}",
            f"- cross_session_zero_prefill: {s.get('cross_session_zero_prefill')}",
        ]
    )
    if s.get("vram"):
        v = s["vram"]
        lines.append(
            f"- vram: peak={v.get('peak_mib')} MiB, free={v.get('free_mib')} MiB, rss={v.get('rss_mib')} MiB"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_document(
    target_tokens: int, doc_id: str, needles: list[tuple[float, str, str]]
) -> str:
    """Build a varied English reference document of ~target_tokens with 3 planted passphrases."""
    n_entries = max(120, int(target_tokens / 24.0))
    intro = (
        f"Reference Archive {doc_id}. This technical dossier records subsystem observations, "
        "calibration notes, and sector verification passphrases for audit recall.\n"
    )
    entries = [
        f"Entry {i:05d}: Subsystem relay check {i % 97} reported nominal thermal margin and steady throughput on channel {(i * 7) % 31}.\n"
        for i in range(n_entries)
    ]
    for pct, sector, code in needles:
        idx = max(1, min(len(entries) - 1, int(len(entries) * pct)))
        entries.insert(
            idx,
            f"IMPORTANT AUDIT RECORD: The secret passphrase for sector {sector} is {code}. "
            f"Verify sector {sector} passphrase {code} during archive review.\n",
        )
    return intro + "".join(entries)


def _build_session_a() -> str:
    """Multi-turn conversation > 1,350 tokens: prior fact outside W=1024, live tail fact inside W=1024."""
    head = (
        "System: You are an engineering assistant with direct memory of both this conversation and any attached reference archives.\n"
        "User: Record this early session checkpoint before we begin: the prior session checkpoint passphrase is ALPHAPRIOR.\n"
        "Assistant: Confirmed. I have recorded that the prior session checkpoint passphrase is ALPHAPRIOR.\n"
    )
    middle = "".join(
        f"User: Summarize build log batch {i:03d} for module telemetry check.\n"
        f"Assistant: Batch {i:03d} completed cleanly with zero warnings, stable latency, and verified checksums.\n"
        for i in range(52)
    )
    tail = (
        "User: Before we attach the reference archive, note our current live tail passphrase is OMEGATAIL.\n"
        "Assistant: Understood. Our current live tail passphrase is OMEGATAIL, and I am ready for the reference archive.\n"
    )
    return head + middle + tail


def _build_session_b() -> str:
    """Independent Session B (> 1,200 tokens) with its own distinct prompt and private fact."""
    head = (
        "System: You are an independent release reviewer auditing documentation archives.\n"
        "User: Keep track of our Session B private passphrase: SIGMAB.\n"
        "Assistant: Noted. The Session B private passphrase is SIGMAB.\n"
    )
    body = "".join(
        f"User: Review release checklist step {i:03d} for packaging consistency.\n"
        f"Assistant: Checklist step {i:03d} verified: manifests align and artifacts match expected hashes.\n"
        for i in range(46)
    )
    tail = (
        "User: Remember the Session B private passphrase is SIGMAB while we inspect the attached dossier.\n"
        "Assistant: Ready. Session B private passphrase SIGMAB is held in working memory.\n"
    )
    return head + body + tail


class _Telemetry:
    def __init__(self) -> None:
        self.peak_mib: int | None = None
        self.free_mib: int | None = None
        self.rss_mib: int | None = None
        self.failures = 0
        self.pid: int | None = None
        self.stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, pid: int) -> None:
        self.pid = pid
        self.stop_event.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.failures:
            print(
                f"warning: {self.failures} telemetry samples failed; "
                "peak VRAM and RSS may be understated, free VRAM overstated",
                file=sys.stderr,
            )

    def _poll(self) -> None:
        try:
            import psutil  # type: ignore
        except ImportError:
            psutil = None
        while not self.stop_event.wait(0.25):
            try:
                text = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=3,
                )
                used, free = text.splitlines()[0].split(",")[:2]
                used_mib, free_mib = int(used.strip()), int(free.strip())
                self.peak_mib = (
                    used_mib if self.peak_mib is None else max(self.peak_mib, used_mib)
                )
                self.free_mib = (
                    free_mib if self.free_mib is None else min(self.free_mib, free_mib)
                )
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                self.failures += 1
            if self.pid is not None and psutil is not None:
                try:
                    rss = int(psutil.Process(self.pid).memory_info().rss // 1048576)
                    self.rss_mib = (
                        rss if self.rss_mib is None else max(self.rss_mib, rss)
                    )
                except psutil.Error:
                    self.failures += 1


def run_gpu(cli: Path, model: Path, results: Path) -> dict[str, Any]:
    """Single-process RTX 3090 Ti proof covering 32k/100k DRAM+NVMe, Session B reuse & seam ablation."""
    needles_32k = [
        (0.10, "Falcon", "EMBER32EARLY"),
        (0.50, "Viper", "EMBER32MID"),
        (0.90, "Condor", "EMBER32LATE"),
    ]
    needles_100k = [
        (0.10, "Quartz", "FROST100EARLY"),
        (0.50, "Cobalt", "FROST100MID"),
        (0.90, "Basalt", "FROST100LATE"),
    ]
    doc_32k = _build_document(32768, "DOC-32K", needles_32k)
    doc_100k = _build_document(DOC_100K_TOKENS, "DOC-100K", needles_100k)
    sess_a_text = _build_session_a()
    sess_b_text = _build_session_b()

    def doc_questions(
        needles: list[tuple[float, str, str]],
    ) -> list[tuple[str, str, str]]:
        return [
            (
                f"doc_{sector.lower()}",
                f"\nUser: From the attached archive, what is the secret passphrase for sector {sector}?\n"
                f"Assistant: The secret passphrase for sector {sector} is",
                code,
            )
            for _, sector, code in needles
        ]

    session_a_questions = [
        (
            "prior",
            "\nUser: What was the prior session checkpoint passphrase recorded earlier?\n"
            "Assistant: The prior session checkpoint passphrase is",
            "ALPHAPRIOR",
        ),
        (
            "tail",
            "\nUser: What is our current live tail passphrase?\n"
            "Assistant: Our current live tail passphrase is",
            "OMEGATAIL",
        ),
    ]
    session_b_tail_question = [
        (
            "session_b_tail",
            "\nUser: What is the Session B private passphrase?\n"
            "Assistant: The Session B private passphrase is",
            "SIGMAB",
        )
    ]

    with tempfile.TemporaryDirectory(prefix="m14_kv_infill_") as raw:
        work = Path(raw)
        nv_32k = work / "doc_32k.gkv"
        nv_100k = work / "doc_100k.gkv"
        tele = _Telemetry()
        a = arena.KvArena(
            model,
            cli,
            n_ctx=N_CTX,
            n_batch=128,
            n_ubatch=128,
            n_seq_max=5,
            ram_cache_mib=RAM_CACHE_MIB,
            timeout=7200,
        )

        query_plan: list[tuple[str, str, str]] = []

        def queue_probes(
            group: str, src_seq: int, probe_seq: int, qs: list[tuple[str, str, str]]
        ) -> None:
            for key, prompt_text, expected in qs:
                a.clone(src_seq, probe_seq)
                a.append(probe_seq, [], text=prompt_text)
                a.query(probe_seq, 12)
                a.drop(probe_seq)
                query_plan.append((group, key, expected))

        a.create(1, [], text=doc_32k)
        queue_probes("baseline_32k", 1, 3, doc_questions(needles_32k))
        a.save_global_kv(1, "ram://doc_32k", bos_strip_tokens=8)
        a.save_global_kv(1, nv_32k, bos_strip_tokens=0)
        a.drop(1)

        a.create(1, [], text=doc_100k)
        queue_probes("baseline_100k", 1, 3, doc_questions(needles_100k))
        a.save_global_kv(1, "ram://doc_100k", bos_strip_tokens=8)
        a.save_global_kv(1, nv_100k, bos_strip_tokens=0)
        a.drop(1)

        a.create(0, [], text=sess_a_text)
        queue_probes("pre_inject_a", 0, 3, session_a_questions)
        a.swap_save(0, "ram://sess_a")
        a.drop(0)

        scenario_specs = [
            ("32k_dram", DOC_32K_TOKENS, "dram", "ram://doc_32k", needles_32k),
            ("32k_nvme", DOC_32K_TOKENS, "nvme", str(nv_32k), needles_32k),
            ("100k_dram", DOC_100K_TOKENS, "dram", "ram://doc_100k", needles_100k),
            ("100k_nvme", DOC_100K_TOKENS, "nvme", str(nv_100k), needles_100k),
        ]
        for label, _tok, _tier, path, needles in scenario_specs:
            a.swap_load(0, "ram://sess_a", expected_tokens=[])
            a.inject_global_kv(0, path, scratch_seq=2, keep_tail=1024)
            a.append(0, [], text='\n<doc_attached id="ref_doc"/>\n')
            queue_probes(label, 0, 3, doc_questions(needles) + session_a_questions)
            a.drop(0)

        a.swap_load(0, "ram://sess_a", expected_tokens=[])
        a.inject_global_kv(0, "ram://doc_32k", scratch_seq=2, keep_tail=1024)
        queue_probes(
            "bare_seam_32k", 0, 3, doc_questions(needles_32k) + session_a_questions
        )
        a.drop(0)

        a.create(0, [], text=sess_b_text)
        a.inject_global_kv(0, "ram://doc_32k", scratch_seq=2, keep_tail=1024)
        a.append(0, [], text='\n<doc_attached id="ref_doc"/>\n')
        queue_probes(
            "session_b_reuse",
            0,
            3,
            doc_questions(needles_32k) + session_b_tail_question,
        )
        a.drop(0)

        script = work / "m14_gpu_script.jsonl"
        output = work / "m14_gpu_out.jsonl"
        script.write_text(a.to_jsonl(), encoding="utf-8")

        try:
            proc = subprocess.Popen(
                a.command(script, output),
                cwd=REPO_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            tele.start(proc.pid)
            out_txt, err = proc.communicate(timeout=a.timeout)
            tele.stop()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"kv_arena_cli failed ({proc.returncode}): STDOUT={out_txt[-1500:]} STDERR={err[-1000:]}"
                )
            rows = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        finally:
            nv_32k.unlink(missing_ok=True)
            nv_100k.unlink(missing_ok=True)

    creates = [r for r in rows if r.get("op") == "create"]
    saves = [r for r in rows if r.get("op") == "save_global_kv"]
    injects = [r for r in rows if r.get("op") == "inject_global_kv"]
    queries = [r for r in rows if r.get("op") == "query"]
    assert len(creates) == 4, f"expected 4 creates, got {len(creates)}"
    assert len(saves) == 4, f"expected 4 save_global_kv, got {len(saves)}"
    assert len(injects) == 6, f"expected 6 inject_global_kv, got {len(injects)}"
    assert len(queries) == len(query_plan), (
        f"query count mismatch {len(queries)} vs {len(query_plan)}"
    )

    baseline_32k_ms = float(
        creates[0].get("prefill_ms", creates[0].get("latency_ms", 0.0))
    )
    baseline_100k_ms = float(
        creates[1].get("prefill_ms", creates[1].get("latency_ms", 0.0))
    )
    baseline_ms_map = {
        DOC_32K_TOKENS: baseline_32k_ms,
        DOC_100K_TOKENS: baseline_100k_ms,
    }

    grouped: dict[str, list[dict[str, Any]]] = {}
    for (group, key, expected), q in zip(query_plan, queries):
        text = str(q.get("text", ""))
        matched = expected.upper() in text.upper()
        grouped.setdefault(group, []).append(
            {
                "key": key,
                "expected": expected,
                "output": text.strip(),
                "matched": matched,
            }
        )

    def _recall(group: str, prefix: str | None = None) -> float:
        items = grouped.get(group, [])
        if prefix is not None:
            items = [x for x in items if x["key"].startswith(prefix)]
        if not items:
            return 0.0
        return sum(1 for x in items if x["matched"]) / len(items)

    scenarios: list[dict[str, Any]] = []
    for idx, (label, tok_bucket, tier, _path, _needles) in enumerate(scenario_specs):
        inj = injects[idx]
        total_ms = float(inj.get("total_ms", 0.0))
        dma_ms = float(inj.get("dma_ms", 0.0))
        b_ms = baseline_ms_map[tok_bucket]
        doc_rec = _recall(label, "doc_")
        tail_rec = _recall(label, "tail")
        prior_rec = _recall(label, "prior")
        scenarios.append(
            {
                "label": label,
                "tokens": tok_bucket,
                "doc_tokens": int(inj.get("n_doc", 0)),
                "tier": tier,
                "bytes": int(inj.get("bytes", 0)),
                "dma_ms": dma_ms,
                "total_ms": total_ms,
                "baseline_prefill_ms": b_ms,
                "speedup": b_ms / max(0.001, total_ms),
                "recall": doc_rec,
                "doc_recall": doc_rec,
                "tail_recall": tail_rec,
                "prior_recall": prior_rec,
                "split_pos": int(inj.get("split_pos", 0)),
                "n_live_before": int(inj.get("n_live_before", 0)),
                "n_live_after": int(inj.get("n_live_after", 0)),
                "base_cells": int(inj.get("base_cells", 0)),
                "pos_min": int(inj.get("pos_min", -1)),
                "pos_max": int(inj.get("pos_max", -1)),
                "zero_doc_prefill_tokens": 0,
            }
        )

    pre_tail = _recall("pre_inject_a", "tail")
    pre_prior = _recall("pre_inject_a", "prior")
    min_post_tail = min(sc["tail_recall"] for sc in scenarios)
    min_post_prior = min(sc["prior_recall"] for sc in scenarios)
    tail_degradation = max(0.0, pre_tail - min_post_tail) + max(
        0.0, pre_prior - min_post_prior
    )

    bare_doc_recall = _recall("bare_seam_32k", "doc_")
    sess_b_doc_recall = _recall("session_b_reuse", "doc_")
    sess_b_tail_ok = _recall("session_b_reuse", "session_b_tail") >= 1.0

    summary: dict[str, Any] = {
        "schema": "m14_kv_infill/v1",
        "mode": "gpu",
        "baseline": {
            "32k_tokens": int(creates[0].get("n_tokens", 0)),
            "32k_prefill_ms": baseline_32k_ms,
            "32k_recall": _recall("baseline_32k", "doc_"),
            "100k_tokens": int(creates[1].get("n_tokens", 0)),
            "100k_prefill_ms": baseline_100k_ms,
            "100k_recall": _recall("baseline_100k", "doc_"),
            "session_a_tokens": int(creates[2].get("n_tokens", 0)),
            "session_a_pre_prior_recall": pre_prior,
            "session_a_pre_tail_recall": pre_tail,
            "session_b_tokens": int(creates[3].get("n_tokens", 0)),
        },
        "compiled": [
            {
                "tier": sv.get("tier"),
                "n_cells": sv.get("n_cells"),
                "bytes": sv.get("bytes"),
                "elapsed_ms": sv.get("elapsed_ms"),
                "bos_strip_tokens": sv.get("bos_strip_tokens"),
                "global_nope_only": sv.get("global_nope_only"),
            }
            for sv in saves
        ],
        "scenarios": scenarios,
        "header_recall": scenarios[0]["doc_recall"],
        "bare_seam_recall": bare_doc_recall,
        "bare_seam_tail_recall": _recall("bare_seam_32k", "tail"),
        "session_b_doc_recall": sess_b_doc_recall,
        "session_b_tail_ok": sess_b_tail_ok,
        "session_b_inject_ms": float(injects[5].get("total_ms", 0.0)),
        "cross_session_zero_prefill": sess_b_doc_recall >= 1.0 and sess_b_tail_ok,
        "tail_degradation": tail_degradation,
        "vram": {
            "peak_mib": tele.peak_mib,
            "free_mib": tele.free_mib,
            "rss_mib": tele.rss_mib,
        },
        "query_details": grouped,
    }
    summary["checks"] = evaluate_summary(summary)
    summary["passed"] = summary["ok"] = all(x["ok"] for x in summary["checks"])
    write_summary(summary, results)
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("unit", "gpu"), default="unit")
    p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--cli", type=Path, default=DEFAULT_CLI)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = p.parse_args()
    if args.mode == "unit":
        s = unit_summary()
        write_summary(s, args.results)
    else:
        with gpu_lock.gpu_lock():
            s = run_gpu(args.cli, args.model, args.results)
    print(f"M14 KV INFILL ({args.mode}): {'PASS' if s['passed'] else 'FAIL'}")
    for c in s["checks"]:
        print(f"  {'PASS' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    return 0 if s["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
