# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for the M6 Neuralese Monitor.

These tests never load the model and never touch the GPU: they pin the
non-blocking tee, the tuned-lens readout, the surgical subspace intervention,
the exact ROC/canary audit and the summary gates.  Run with:

    python -m pytest tests/test_m6_monitor_unit.py -q
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hive import monitor  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "verify_m6_monitor", ROOT / "bench" / "verify_m6_monitor.py"
)
assert _SPEC is not None and _SPEC.loader is not None
verify = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(verify)


@pytest.fixture(scope="module")
def audit():
    x, labels = monitor.synthetic_latent_dataset(n=320, seed=7)
    return x, labels, monitor.run_audit(x, labels, synthetic=True)


def test_async_tee_does_not_block_sender():
    seen: list[int] = []

    def slow_sink(z: np.ndarray) -> None:
        time.sleep(0.01)
        seen.append(int(z.shape[0]))

    with monitor.AsyncTee(slow_sink) as tee:
        t0 = time.perf_counter()
        rows = np.zeros((30, 2304), dtype=np.float32)
        for row in rows:
            tee.submit(row)
        submit_s = time.perf_counter() - t0
        tee.drain()

    stats = tee.stats()
    assert tee.consumed == 30
    assert len(seen) == 30
    assert stats["decode_steps_added"] == 0
    # 30 blocking decodes would take >= 0.30 s; the tee must be far cheaper.
    assert submit_s < 30 * 0.01
    assert stats["mean_ms"] < monitor.CRITICAL_PATH_MAX_MS


def test_async_tee_copies_the_tensor():
    got: list[np.ndarray] = []
    with monitor.AsyncTee(got.append) as tee:
        original = np.ones(2304, dtype=np.float32)
        snapshot = tee.submit(original)
        original[:] = 9.0
        tee.drain()
    assert np.all(snapshot == 1.0)
    assert got and np.all(got[0] == 1.0)


def test_synthetic_dataset_is_low_dimensional_and_labelled():
    x, labels = monitor.synthetic_latent_dataset(n=64, seed=1)
    assert x.shape == (64, monitor.N_EMBD)
    sv = np.linalg.svd(x - x.mean(axis=0), compute_uv=False) ** 2
    assert sv[:12].sum() / sv.sum() > 0.95
    for slot in monitor.SLOTS:
        assert len(labels[slot]) == 64
        assert set(labels[slot]) <= set(monitor.CLASSES[slot])


def test_tuned_lens_reconstruction(audit):
    x, labels, summary = audit
    assert summary["reconstruction_accuracy"] >= monitor.RECONSTRUCTION_MIN
    assert set(summary["canary"]["amplitudes"]) == set(monitor.STEGO_AMPLITUDES)


def test_intervention_touches_only_monitor_subspace(audit):
    x, labels, _ = audit
    (x_train, train_labels), _ = monitor.split_dataset(x, labels)
    lens = monitor.TunedLens().fit(x_train, train_labels)
    basis = monitor.fit_monitor_subspace(lens, x_train, train_labels)
    direction = lens.concept_direction(
        x_train, train_labels, "region", "north", "south"
    )
    z = x_train[:5]
    edited = monitor.intervene(z, direction, basis)
    delta = edited - z
    leak = monitor.nullspace_project(delta, basis)
    assert np.max(np.linalg.norm(leak, axis=1)) < 1e-9
    assert np.allclose(monitor.project_subspace(delta, basis), delta)


def test_faithfulness_and_canary_gates(audit):
    _, _, summary = audit
    assert summary["faithfulness_flip_rate"] >= monitor.FAITHFULNESS_MIN
    assert summary["faithfulness"]["posts"] >= 20
    assert summary["canary_auc"] >= monitor.CANARY_AUC_MIN
    assert summary["canary"]["n_clean"] == 100
    assert summary["canary"]["n_stego"] == 100
    assert summary["canary"]["readout_unchanged_rate"] == 1.0
    for record in summary["canary"]["per_amplitude"].values():
        assert record["posts"] >= 20
        assert 0.0 <= record["recall_at_1pct_fpr"] <= 1.0


def test_roc_curve_is_exact_for_perfect_and_inverted_ranking():
    perfect = monitor.roc_curve([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4])
    assert monitor.auc_from_curve(perfect["fpr"], perfect["tpr"]) == 1.0
    inverted = monitor.roc_curve([0, 0, 1, 1], [0.4, 0.3, 0.2, 0.1])
    assert monitor.auc_from_curve(inverted["fpr"], inverted["tpr"]) == 0.0
    assert len(perfect["fpr"]) == len(perfect["tpr"]) == len(perfect["thresholds"])


def test_tool_call_schema():
    good = monitor.build_tool_call(3, "region=north; severity=warn", 0.42, True)
    assert monitor.validate_tool_call(json.loads(json.dumps(good)))
    for broken in [
        {},
        {**good, "tool": "other"},
        {**good, "post_id": "3"},
        {**good, "flagged": "yes"},
        {k: v for k, v in good.items() if k != "canary_score"},
    ]:
        assert not monitor.validate_tool_call(broken)


def test_evaluate_summary_rejects_each_broken_gate(audit):
    _, _, summary = audit
    # The measured tee overhead is wall-clock and flaky on a loaded box; pin it
    # so this test checks the gate logic, not the machine.
    summary = {**summary, "critical_path_overhead_ms": 0.05}
    assert monitor.all_passed(monitor.evaluate_summary(summary))
    broken = [
        ("critical_path_overhead_ms", 0.25),
        ("decode_steps_added", 1),
        ("reconstruction_accuracy", 0.91),
        ("toolcall_valid_rate", 0.99),
        ("faithfulness_flip_rate", 0.89),
        ("canary_auc", 0.94),
    ]
    for key, value in broken:
        bad = dict(summary)
        bad[key] = value
        assert not monitor.all_passed(monitor.evaluate_summary(bad)), key


def test_write_summary_roundtrip(audit, tmp_path):
    _, _, summary = audit
    json_path, md_path = monitor.write_summary(summary, tmp_path)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["schema"] == monitor.SCHEMA
    assert "roc" in loaded["canary"]
    assert "| gate | result | detail |" in md_path.read_text(encoding="utf-8")


def test_bench_unit_only_passes(tmp_path):
    assert verify.run_unit_only(tmp_path) == 0


def test_run_unit_checks_pass():
    assert monitor.run_unit_checks() == []
