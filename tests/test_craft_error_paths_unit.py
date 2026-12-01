import json
from pathlib import Path

import pytest

from hive.local_config import load_local_config
from hive.m2_eval import evaluate_summary, paired_bootstrap, parity_stats
from hive.scheduler import SchedulerError, clamp_grace_ms


def test_empty_samples_are_rejected_not_zeroed():
    with pytest.raises(ValueError):
        paired_bootstrap([])
    with pytest.raises(ValueError):
        parity_stats([])


def test_malformed_summary_field_fails_its_own_check():
    checks = evaluate_summary({"n_queries": "many"})
    assert any(c["name"] == "n_queries_valid" and not c["ok"] for c in checks)


def test_non_numeric_grace_raises():
    with pytest.raises(SchedulerError):
        clamp_grace_ms("soon")


def test_corrupt_local_config_raises(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg.json"
    cfg.write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("HIVE_LOCAL_CONFIG", str(cfg))
    with pytest.raises(json.JSONDecodeError):
        load_local_config()
    cfg.write_text("[1]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_local_config()


def test_hygiene_terms_unreadable_file_raises(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import hygiene_terms

    monkeypatch.setenv(hygiene_terms.ENV_VAR, str(tmp_path / "absent.txt"))
    with pytest.raises(RuntimeError, match="unreadable"):
        hygiene_terms.load_private_terms()


def test_m12_gpu_gate_fails_when_vram_never_sampled():
    from bench import verify_m12_tool_yield_scheduler as m12

    checks = {
        c["name"]: c
        for c in m12.evaluate_summary({"mode": "gpu", "peak_vram_mib": None})
    }
    for name in ("peak_vram_mib", "vram_free_mib", "process_rss_mib"):
        assert not checks[name]["ok"]
        assert "unavailable" in checks[name]["detail"]
    assert m12._sampled_mib("garbage") is None
    assert m12._sampled_mib("512.0") == 512
