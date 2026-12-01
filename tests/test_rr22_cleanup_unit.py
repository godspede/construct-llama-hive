"""CPU-only behaviour tests for the rr22 cleanup and for functions a mutation sample found untested.

No GPU, network, model file or LLM call is used; processes, sockets and clients are fakes.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (
    ROOT,
    ROOT / "bench",
    ROOT / "scripts",
    ROOT / "relay",
    ROOT / "relay" / "kvsplice",
):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import cot_config  # noqa: E402
import cot_server  # noqa: E402
import kvsplice_lib  # noqa: E402
import verify_m13_elastic_mcp as m13  # noqa: E402
import verify_m14_kv_infill as m14  # noqa: E402
from hive import arena, mcp_server, neuralese  # noqa: E402
from hive.serve import blocks, engine_client, fake_engine  # noqa: E402
from hive.serve import protocol as P  # noqa: E402


# ---- finding 1: EngineClient._on_line ----------------------------------------------------------------------------
def _client_with_pending():
    c = engine_client.EngineClient()
    c.connected = True
    c._send = lambda line: None
    got = []
    c.request("x.y", {}, got.append)
    return c, got


def test_on_line_malformed_logs_fails_pending_and_reports_broken(capsys) -> None:
    c, got = _client_with_pending()
    down = []
    c.on_down = lambda: down.append(1)
    assert c._on_line("this is not json", 0) is False
    assert "malformed engine line" in capsys.readouterr().err
    assert c.connected is False and down == [1]
    assert len(got) == 1 and got[0]["error"]["code"] == P.ENGINE_DOWN


def test_on_line_valid_result_resolves_pending_and_continues() -> None:
    c, got = _client_with_pending()
    line = P.encode(P.result(1, {"ok": True}))
    assert c._on_line(line, 0) is True
    assert got == [P.result(1, {"ok": True})] and c.connected is True


def test_on_line_event_notification_goes_to_handler() -> None:
    c = engine_client.EngineClient()
    seen = []
    c.on_event = lambda params, raw, t0: seen.append((params, raw, t0))
    line = P.encode(P.notification(P.EVENT_METHOD, {"k": 1}))
    assert c._on_line(line, 7) is True
    assert seen == [({"k": 1}, line, 7)]


def test_read_loop_stops_at_malformed_line() -> None:
    c, got = _client_with_pending()
    good = P.encode(P.result(1, {})).encode() + b"\n"

    class Sock:
        def makefile(self, mode):
            return self

        def __enter__(self):
            return iter([b"garbage\n", good])

        def __exit__(self, *a):
            return False

        def close(self):
            pass

    sock = Sock()
    c._sock = sock
    c._read_loop(sock)
    # the pending request failed once with ENGINE_DOWN; the later valid line was not read
    assert len(got) == 1 and got[0]["error"]["code"] == P.ENGINE_DOWN


# ---- finding 2: FakeEngine emit write failure --------------------------------------------------------------------
def _hello_sock(eng, seen, fail):
    sent = []

    class Sock:
        def setsockopt(self, *a):
            pass

        def sendall(self, data):
            if fail:
                raise OSError("broken pipe")
            sent.append(data)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def makefile(self, mode):
            return self

        def __iter__(self):
            line = P.encode(P.request("engine.hello", {"client": "t"}, 1))
            yield line.encode() + b"\n"
            seen["sink"] = eng.sink  # state after the reply was written (or failed)

    return Sock(), sent


def test_emit_write_failure_logs_and_detaches_sink(capsys) -> None:
    eng = fake_engine.FakeEngine()
    seen = {}
    sock, _ = _hello_sock(eng, seen, fail=True)
    eng._serve_conn(sock)
    assert seen["sink"] is None
    assert "write failed" in capsys.readouterr().err


def test_emit_write_success_keeps_sink() -> None:
    eng = fake_engine.FakeEngine()
    seen = {}
    sock, sent = _hello_sock(eng, seen, fail=False)
    eng._serve_conn(sock)
    assert seen["sink"] is not None and sent


# ---- finding 4: segment_leak inlined in splice -------------------------------------------------------------------
def test_splice_context_rejects_a_leaking_segment_and_has_no_wrapper(
    monkeypatch,
) -> None:
    assert not hasattr(mcp_server.HiveState, "_segment_leak")
    calls = []

    def fake_leak(sid, channels, seg):
        calls.append(sid)
        return "leak: nope"

    monkeypatch.setattr(mcp_server, "segment_leak", fake_leak)
    state = mcp_server.HiveState(live_engine=False)
    state.call_tool("hive_create_session", {"session_id": "s1", "max_tokens": 4096})
    out = state.call_tool(
        "hive_splice_context",
        {"target_session_id": "s1", "segments": [{"text": "hi", "channel": "public"}]},
    )
    assert calls == ["s1"]
    assert out.get("accepted") is False and "leak" in json.dumps(out)


# ---- finding 5: blocks.spans removed -----------------------------------------------------------------------------
def test_blocks_has_no_unused_spans_helper() -> None:
    assert not hasattr(blocks, "spans")


# ---- finding 6: _check_budget / _add_blocks ----------------------------------------------------------------------
def test_check_budget_alignment_total_and_replacing() -> None:
    eng = fake_engine.FakeEngine(n_ctx=4096, n_seq_max=4)
    assert list(inspect.signature(eng._check_budget).parameters) == [
        "budget",
        "replacing",
    ]
    assert list(inspect.signature(eng._add_blocks).parameters) == ["s", "blocks"]
    with pytest.raises(P.ProtocolError) as e:
        eng._check_budget(P.CELL_ALIGN + 1)
    assert e.value.code == P.INVALID_PARAMS
    eng._check_budget(4096)
    with pytest.raises(P.ProtocolError) as e:
        eng._check_budget(4096 + P.CELL_ALIGN)
    assert e.value.code == P.NO_SLOT
    eng.sessions["a"] = type("S", (), {"budget": 2048})()
    eng._check_budget(2048)
    with pytest.raises(P.ProtocolError):
        eng._check_budget(2048 + P.CELL_ALIGN)
    eng._check_budget(4096, replacing=2048)  # replacing frees the old budget


# ---- finding 7: VERBS built directly -----------------------------------------------------------------------------
def test_verbs_table_is_built_from_verb_objects() -> None:
    assert not hasattr(P, "_v")
    assert all(isinstance(v, P.Verb) and k == v.name for k, v in P.VERBS.items())
    drop = P.VERBS["session.drop"]
    assert (drop.phase, drop.required, drop.session) == (1, ("sessionId",), True)
    assert P.VERBS["kv.pool"].phase == 2
    assert P.VERBS["kv.pool"].session is False and P.VERBS["kv.pool"].params == ()


# ---- R-tests-bite (a) --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text,want",
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("no digits here", None),
        ("so 3 then 4 apples", 4.0),
        ("Answer: 42\nthen 7", 42.0),
        ("Answer: 1\nAnswer: 2,500", 2500.0),
        ("**Answer:** $18.50", 18.5),
        ("answer = -3", -3.0),
        ("the Answer: 5 but later 99\nlast 7", 99.0),
    ],
)
def test_extract_numeric_answer(text, want) -> None:
    assert cot_config.extract_numeric_answer(text) == want


def test_render_summary_md_lines() -> None:
    summary = {
        "schema": "s/v1",
        "mode": "unit",
        "k_latent": 4,
        "english_sender_steps": 28,
        "sender_step_reduction_ratio": 7.0,
        "english_receiver_accuracy": 0.5,
        "stage1_receiver_accuracy": 0.6,
        "stage2_receiver_accuracy": 0.7,
        "lora_hot_swap_ok": True,
        "lora_post_detach_max_logit_diff": 0.0,
        "peak_vram_mib": 123,
    }
    checks = [
        {"name": "g1", "ok": True, "detail": "d1"},
        {"name": "g2", "ok": False, "detail": "d2"},
    ]
    lines = neuralese.render_summary_md(summary, checks).split("\n")
    assert lines[0] == "# M5: Continuous <latent_post> Neuralese"
    assert "schema: `s/v1`" in lines and "mode: `unit`" in lines
    assert "| g1 | PASS | d1 |" in lines and "| g2 | FAIL | d2 |" in lines
    assert "- sender steps: K=4 vs English 28 (7.0x fewer)" in lines
    assert "- English receiver accuracy: 0.5" in lines
    assert "- Stage 1 projector accuracy: 0.6" in lines
    assert "- Stage 2 projector accuracy: 0.7" in lines
    assert "- LoRA hot swap: True; post-detach max logit diff: 0.0" in lines
    assert "- peak VRAM: 123 MiB" in lines
    assert neuralese.render_summary_md({}, []).count("mode: `gpu`") == 1


def test_record_line_format() -> None:
    r = {"id": 7, "colour": "red", "weight": 3, "origin": "Oslo", "code": "ZX9"}
    assert (
        kvsplice_lib.record_line(r)
        == "record 7: colour red, weight 3, origin Oslo, code ZX9."
    )


def test_rank_energy() -> None:
    torch = pytest.importorskip("torch")
    import evals

    rows = torch.tensor([[2.0, 0.0], [-2.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    e = evals._rank_energy(rows, ks=(1, 2))
    assert e[1] == pytest.approx(0.8, abs=1e-5)  # energies 8 and 2 after centring
    assert e[2] == pytest.approx(1.0, abs=1e-5)
    assert evals._rank_energy(torch.zeros(3, 2), ks=(1,))[1] == 0.0
    assert set(evals._rank_energy(rows)) == {1, 4, 16, 64}


class _FakeProc:
    def __init__(self, running=True, hang=False):
        self.running, self.hang = running, hang
        self.terminated = self.killed = False
        self.waits = []

    def poll(self):
        return None if self.running else 0

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.hang and not self.killed:
            raise subprocess.TimeoutExpired("x", timeout)


def test_vram_monitor_stop_sets_flag_and_joins() -> None:
    m = cot_server.VramMonitor(0, interval_s=0.01)
    m.start()
    assert m.is_alive()
    m.stop()
    assert m._stopping.is_set() and not m.is_alive()


def _managed(proc, monitor=None):
    ms = cot_server.ManagedServer.__new__(cot_server.ManagedServer)
    ms.proc = proc
    ms.arm = "t"
    ms.log_path = "log"

    class FH:
        closed = False

        def close(self):
            self.closed = True

    ms._log_fh = FH()
    if monitor is not None:
        ms.monitor = monitor
    return ms


def test_managed_server_stop_terminates_and_closes_log() -> None:
    p = _FakeProc()
    ms = _managed(p)
    ms.stop()
    assert p.terminated and not p.killed and p.waits == [30] and ms._log_fh.closed


def test_managed_server_stop_kills_when_terminate_hangs() -> None:
    p = _FakeProc(hang=True)
    ms = _managed(p)
    ms.stop()
    assert p.terminated and p.killed and p.waits == [30, 10]


def test_managed_server_stop_skips_exited_process_and_stops_monitor() -> None:
    p = _FakeProc(running=False)

    class Mon:
        stopped = False

        def is_alive(self):
            return True

        def stop(self):
            self.stopped = True

    mon = Mon()
    ms = _managed(p, mon)
    ms._log_fh.closed = True
    ms.stop()
    assert mon.stopped and not p.terminated and p.waits == []


def test_build_session_b_content() -> None:
    t = m14._build_session_b()
    lines = t.splitlines()
    assert lines[0].startswith("System: You are an independent release reviewer")
    assert len(lines) == 3 + 46 * 2 + 2
    assert "step 000 " in t and "step 045 " in t and "step 046" not in t
    assert t.count("SIGMAB") == 4
    assert lines[-1].startswith("Assistant: Ready.")
    assert t.endswith("working memory.\n")
    assert len(t) > 4800


class _ForkClient:
    def __init__(self, parent_ok=True, shared_ok=True, children_ok=True, flag_ok=True):
        self.flag_ok = flag_ok
        self.parent_ok, self.shared_ok, self.children_ok = (
            parent_ok,
            shared_ok,
            children_ok,
        )
        self.calls = []

    def tool(self, name, identity=None, **kw):
        self.calls.append((name, kw))
        if name == "hive_create_session":
            return {"accepted": True, "used_tokens": 40}
        if name == "hive_clone_session":
            return {
                "accepted": True,
                "parent_session_id": kw["source_session_id"]
                if self.parent_ok
                else "other",
                "shared_prefix_cells": 40 if self.shared_ok else 1,
            }
        src = "p-reviewer-source"
        n = 3 if self.children_ok else 2
        rows = [{"session_id": src, "children": [f"p-reviewer-{i}" for i in range(n)]}]
        rows += [
            {
                "session_id": f"p-reviewer-{i}",
                "parent_session_id": src,
                "shared_prefix_cells": 40,
                "shared": self.flag_ok,
            }
            for i in range(3)
        ]
        return {"sessions": rows}


def _run_forks(client):
    added = []
    out = m13.scenario_forks(
        client, "p", lambda name, ok, detail: added.append((name, ok, detail))
    )
    return out, added


def test_scenario_forks_passes_on_a_consistent_tree() -> None:
    client = _ForkClient()
    out, added = _run_forks(client)
    assert out == {
        "shared_prefix_cells": 40,
        "children": [f"p-reviewer-{i}" for i in range(3)],
    }
    assert [a[0] for a in added] == [
        "p.fork_source",
        "p.fork_0",
        "p.fork_1",
        "p.fork_2",
        "p.fork_topology",
    ]
    assert all(a[1] for a in added)
    assert [c[0] for c in client.calls].count("hive_clone_session") == 3
    assert client.calls[0][1]["max_tokens"] == 8192


@pytest.mark.parametrize("kw", [{"parent_ok": False}, {"shared_ok": False}])
def test_scenario_forks_flags_bad_clones(kw) -> None:
    _, added = _run_forks(_ForkClient(**kw))
    forks = [ok for name, ok, _ in added if name[-1].isdigit()]
    assert len(forks) == 3 and not any(forks)


def test_scenario_forks_flags_unshared_fork_in_topology() -> None:
    _, added = _run_forks(_ForkClient(flag_ok=False))
    assert [ok for name, ok, _ in added if name == "p.fork_topology"] == [False]


def test_scenario_forks_flags_missing_child_in_topology() -> None:
    _, added = _run_forks(_ForkClient(children_ok=False))
    assert [ok for name, ok, _ in added if name == "p.fork_topology"] == [False]


# ---- run_gpu: CPU-side logic with the CLI subprocess and telemetry faked -----------------------------------------
class _GpuFake:
    """Stands in for kv_arena_cli: reads the JSONL plan, writes one result row per op."""

    CODES = (
        "EMBER32EARLY EMBER32MID EMBER32LATE FROST100EARLY FROST100MID "
        "FROST100LATE ALPHAPRIOR OMEGATAIL SIGMAB"
    )

    def __init__(self, answer_ok=True, returncode=0):
        self.answer_ok, self.returncode = answer_ok, returncode

    def popen(self, cmd, **kw):
        outer = self
        script, output = Path(cmd[1]), Path(cmd[2])

        class Proc:
            returncode = outer.returncode
            pid = 1

            def communicate(self, timeout=None):
                rows, creates = [], 0
                for line in script.read_text(encoding="utf-8").splitlines():
                    op = json.loads(line).get("op")
                    if op == "create":
                        creates += 1
                        rows.append(
                            {
                                "op": op,
                                "n_tokens": 100 * creates,
                                "prefill_ms": 1000.0 * creates,
                            }
                        )
                    elif op == "save_global_kv":
                        rows.append({"op": op, "tier": "dram", "n_cells": 5})
                    elif op == "inject_global_kv":
                        rows.append(
                            {"op": op, "total_ms": 10.0, "dma_ms": 2.0, "n_doc": 9}
                        )
                    elif op == "query":
                        text = outer.CODES if outer.answer_ok else "unknown"
                        rows.append({"op": op, "text": text})
                output.write_text(
                    "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
                )
                return "", ""

        return Proc()


def _patch_gpu(monkeypatch, fake):
    monkeypatch.setattr(m14.subprocess, "Popen", fake.popen)
    monkeypatch.setattr(
        arena.KvArena,
        "command",
        lambda self, script, output: ["cli", str(script), str(output)],
    )

    class Tele:
        peak_mib = free_mib = rss_mib = 1

        def start(self, pid):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(m14, "_Telemetry", Tele)
    written = []
    monkeypatch.setattr(m14, "write_summary", lambda s, results: written.append(s))
    return written


def test_run_gpu_summarizes_recall_and_speedup(monkeypatch, tmp_path) -> None:
    written = _patch_gpu(monkeypatch, _GpuFake(answer_ok=True))
    s = m14.run_gpu(Path("cli"), Path("model.gguf"), tmp_path)
    assert written == [s] and s["mode"] == "gpu"
    labels = [sc["label"] for sc in s["scenarios"]]
    assert labels == ["32k_dram", "32k_nvme", "100k_dram", "100k_nvme"]
    sc0, sc2 = s["scenarios"][0], s["scenarios"][2]
    assert sc0["speedup"] == pytest.approx(1000.0 / 10.0)
    assert sc2["speedup"] == pytest.approx(2000.0 / 10.0)
    assert sc0["doc_recall"] == 1.0 and s["header_recall"] == 1.0
    assert s["bare_seam_recall"] == 1.0 and s["session_b_tail_ok"] is True
    assert s["cross_session_zero_prefill"] is True and s["tail_degradation"] == 0.0
    assert s["baseline"]["32k_prefill_ms"] == 1000.0
    assert s["baseline"]["100k_prefill_ms"] == 2000.0
    assert len(s["compiled"]) == 4 and s["session_b_inject_ms"] == 10.0


def test_run_gpu_reports_zero_recall_when_answers_are_wrong(
    monkeypatch, tmp_path
) -> None:
    _patch_gpu(monkeypatch, _GpuFake(answer_ok=False))
    s = m14.run_gpu(Path("cli"), Path("model.gguf"), tmp_path)
    assert s["header_recall"] == 0.0 and s["bare_seam_recall"] == 0.0
    assert s["session_b_tail_ok"] is False and s["cross_session_zero_prefill"] is False
    assert s["passed"] is False


def test_run_gpu_raises_when_cli_fails(monkeypatch, tmp_path) -> None:
    _patch_gpu(monkeypatch, _GpuFake(returncode=3))
    with pytest.raises(RuntimeError, match="kv_arena_cli failed"):
        m14.run_gpu(Path("cli"), Path("model.gguf"), tmp_path)
