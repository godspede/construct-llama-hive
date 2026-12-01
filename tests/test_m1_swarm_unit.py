"""CPU-only unit tests for the M1 swarm engine harness.

These tests never load the model and never touch the GPU: they pin the N-gram
drafting rule, the summary gates, the result merger and the GPU lock / RAM
guard.  Run with:

    python -m pytest tests/test_m1_swarm_unit.py -q
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hive import gpu_lock  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "verify_m1_swarm_max", ROOT / "bench" / "verify_m1_swarm_max.py"
)
assert _SPEC is not None and _SPEC.loader is not None
verify = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(verify)


GOOD = {
    "n_ctx_opened": 524288,
    "peak_vram_mib": 20000,
    "needle_accuracy": 1.0,
    "spec_exact_match": True,
    "spec_speedup": 1.10,
    "batch4_speedup": 2.0,
}


@pytest.mark.parametrize(
    "ctx,n,k,want",
    [
        ([1, 2, 3, 4, 1, 2, 3, 4], 2, 3, [1, 2, 3]),
        ([1, 2, 3, 4, 5, 6], 3, 2, []),
        ([7, 7, 7, 7, 7], 3, 2, [7]),
        ([1], 3, 2, []),
        ([5, 6, 7], 0, 2, []),
        ([5, 6, 7], 2, 0, []),
    ],
)
def test_ngram_draft(ctx, n, k, want):
    assert verify.ngram_draft(ctx, n, k) == want


def test_ngram_draft_caps_at_k():
    ctx = [1, 2, 3, 1, 2, 3, 1, 2, 3]
    assert verify.ngram_draft(ctx, 2, 2) == [1, 2]
    assert verify.ngram_draft(ctx, 2, 10) == [1, 2, 3]


def test_parse_output_skips_noise():
    assert verify.parse_output('warming up\n{"mode": "envelope", "n": 1}\n') == {
        "mode": "envelope",
        "n": 1,
    }
    with pytest.raises(ValueError):
        verify.parse_output("no json here")


def test_evaluate_summary_passes_and_fails_each_gate():
    checks = verify.evaluate_summary(GOOD)
    assert verify.all_passed(checks)
    assert {c["name"] for c in checks} == {
        "n_ctx",
        "peak_vram_mib",
        "needle_accuracy",
        "spec_exact_match",
        "spec_speedup",
        "batch4_speedup",
    }
    for key, value in [
        ("n_ctx_opened", 524287),
        ("peak_vram_mib", 22324),
        ("needle_accuracy", 0.75),
        ("spec_exact_match", False),
        ("spec_speedup", 1.05),
        ("batch4_speedup", 1.5),
    ]:
        bad = dict(GOOD)
        bad[key] = value
        assert not verify.all_passed(verify.evaluate_summary(bad)), key


def test_evaluate_summary_rejects_missing_peak():
    bad = dict(GOOD)
    bad.pop("peak_vram_mib")
    assert not verify.all_passed(verify.evaluate_summary(bad))


def test_merge_results_uses_sampled_peak():
    env = {
        "n_ctx": 524288,
        "n_ctx_opened": 524288,
        "peak_vram_mib": 1000,
        "batch4_speedup": 2.0,
        "needle_accuracy": 1.0,
    }
    spec = {"spec_exact_match": True, "spec_speedup": 1.5}
    merged = verify.merge_results(env, spec, peak_vram_mib=2048)
    assert merged["peak_vram_mib"] == 2048
    assert merged["envelope"] is env
    assert merged["self_spec"] is spec
    assert verify.merge_results(env, spec)["peak_vram_mib"] == 1000


def test_unit_checks_pass():
    assert verify.run_unit_checks() == []


def test_ram_guard_thresholds(monkeypatch):
    assert gpu_lock.ram_ok(6.0, avail_mib=6144)
    assert not gpu_lock.ram_ok(6.0, avail_mib=6143)
    monkeypatch.setattr(gpu_lock, "avail_ram_mib", lambda: 1024)
    with pytest.raises(gpu_lock.RamGuardError):
        gpu_lock.require_ram(6.0)


def test_lock_roundtrip_and_owner(tmp_path):
    path = str(tmp_path / "gpu.lock")
    assert gpu_lock.acquire_lock(path, owner="tester", wait_s=0, min_ram_gib=0)
    assert gpu_lock.lock_held(path)
    assert not gpu_lock.acquire_lock(path, owner="other", wait_s=0, min_ram_gib=0)
    assert not gpu_lock.release_lock(path, owner="other")
    assert gpu_lock.lock_held(path)
    assert gpu_lock.release_lock(path, owner="tester")
    assert not gpu_lock.lock_held(path)
    assert gpu_lock.acquire_lock(path, owner="tester2", wait_s=0, min_ram_gib=0)
    assert gpu_lock.release_lock(path, owner="tester2")


def test_lock_context_manager(tmp_path):
    path = str(tmp_path / "gpu.lock")
    with gpu_lock.gpu_lock(path, owner="tester", wait_s=0, min_ram_gib=0):
        assert gpu_lock.lock_held(path)
    assert not gpu_lock.lock_held(path)
