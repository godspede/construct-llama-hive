"""CPU-only behaviour tests for functions a mutation sample showed had none.

Each test pins one observable behaviour: a poller thread that actually runs,
a report check that fails on external assets, a cache key that stays unique,
a POST that is a POST, CLI defaults, a ridge fit that learns, and the
whitepaper codec picker.  No model, GPU or network is used.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "bench", ROOT / "scripts", ROOT / "relay"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import verify_m3_implants as m3  # noqa: E402
import verify_phase2_elastic_done as p2  # noqa: E402
import verify_systems_traps_ab as traps  # noqa: E402
from hive import arena, neuralese  # noqa: E402


def test_vram_poller_samples_in_background_and_reports_peak(monkeypatch) -> None:
    samples = iter([100, 300, 200])
    monkeypatch.setattr(traps, "_vram_used_mib", lambda: next(samples, 200))
    poller = traps._VramPoller()
    poller.start()
    deadline = time.monotonic() + 5.0
    while poller.peak_mib != 300 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert poller.stop() == 300


def test_vram_poller_stop_without_samples_raises(monkeypatch) -> None:
    def broken() -> int:
        raise OSError("no nvidia-smi")

    monkeypatch.setattr(traps, "_vram_used_mib", broken)
    poller = traps._VramPoller()
    poller.start()
    deadline = time.monotonic() + 5.0
    while poller.failures < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    with pytest.raises(RuntimeError, match="never sampled"):
        poller.stop()
    assert poller.failures >= 1


def _report(tmp_path: Path, monkeypatch, html: str | None) -> dict:
    path = tmp_path / "report.html"
    if html is not None:
        path.write_text(html, encoding="utf-8")
    monkeypatch.setattr(p2, "REPORT_HTML", path)
    return p2._check_report()


def test_check_report_accepts_self_contained_report(tmp_path, monkeypatch) -> None:
    res = _report(tmp_path, monkeypatch, "<p>15 tools</p><p>hive_arena_status</p>")
    assert res["ok"] is True
    assert "external_assets=0" in res["detail"]


def test_check_report_rejects_external_asset(tmp_path, monkeypatch) -> None:
    html = '<script src="https://cdn.example.com/x.js"></script>15 hive_arena_status'
    res = _report(tmp_path, monkeypatch, html)
    assert res["ok"] is False
    assert "external_assets=1" in res["detail"]


def test_check_report_rejects_missing_tool_count_or_arena(
    tmp_path, monkeypatch
) -> None:
    assert _report(tmp_path, monkeypatch, "hive_arena_status only")["ok"] is False
    assert _report(tmp_path, monkeypatch, "15 tools only")["ok"] is False


def test_check_report_rejects_missing_file(tmp_path, monkeypatch) -> None:
    res = _report(tmp_path, monkeypatch, None)
    assert res["ok"] is False
    assert "missing" in res["detail"]


def test_sanitize_cache_key_is_unique_per_key_and_stable() -> None:
    a = arena.sanitize_cache_key("ram://a/b")
    b = arena.sanitize_cache_key("ram://a:b")
    assert a != b  # same readable stem, different digest tail
    assert a == arena.sanitize_cache_key("ram://a/b")
    stem, _, digest = a.rpartition("_")
    assert stem == "ram___a_b"
    assert len(digest) == 16 and int(digest, 16) >= 0
    assert all(c.isalnum() or c in "._-" for c in a)


def test_http_post_json_sends_json_post(monkeypatch) -> None:
    import json

    import cot_server

    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self) -> bytes:
            return b'{"ok": true}'

    def fake_urlopen(req, timeout=None):
        seen["method"] = req.get_method()
        seen["body"] = json.loads(req.data.decode("utf-8"))
        seen["ctype"] = req.get_header("Content-type")
        seen["timeout"] = timeout
        return Resp()

    monkeypatch.setattr(cot_server.urllib.request, "urlopen", fake_urlopen)
    out = cot_server._http_post_json("http://127.0.0.1:1/x", {"a": 1}, timeout=3.0)
    assert out == {"ok": True}
    assert seen == {
        "method": "POST",
        "body": {"a": 1},
        "ctype": "application/json",
        "timeout": 3.0,
    }


def test_m3_parse_args_defaults() -> None:
    args = m3.parse_args([])
    assert args.threads == 8
    assert args.ngen == 8
    assert args.unit_only is False
    assert args.keep_cases is False
    assert m3.parse_args(["--threads", "2", "--unit-only"]).threads == 2


def test_slot_ridge_projector_fit_learns_the_map() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(24, 3, 5)).astype(np.float32)
    y = 2.0 * x + 1.0
    proj = neuralese.SlotRidgeProjector().fit(x, y)
    pred = proj.transform(x)
    assert pred.shape == y.shape
    assert float(np.mean((pred - y) ** 2)) < 0.05 * float(np.mean(y**2))
    assert float(np.mean((pred - y) ** 2)) < float(np.mean((y - y.mean()) ** 2)) * 0.1
    assert len(proj.models_) == 3
    # the fitted per-slot ridge carries a non-zero dual weight, not a blank model
    assert all(float(np.abs(m.alpha_).sum()) > 0 for m in proj.models_)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_whitepaper_toy_codec_picker_redraws() -> None:
    script = ROOT / "docs" / "whitepapers" / "qa" / "toy_pick.test.mjs"
    run = subprocess.run(
        ["node", str(script)], capture_output=True, text=True, timeout=60, check=False
    )
    assert run.returncode == 0, run.stderr[-800:]
    assert run.stdout.strip() == "", run.stdout[
        -800:
    ]  # node:assert fails by exit code; the toy test prints nothing
