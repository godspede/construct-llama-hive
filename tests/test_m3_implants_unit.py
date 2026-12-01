"""CPU-only unit tests for the M3 implant schemas, grammars and sources.

These tests never load a model and never start a GPU job.  They pin the Python
contract the C++ driver and the benchmark share, and check that the checked-in
sources still expose the callback, tensor names and rollback API the milestone
requires.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from hive import implants  # noqa: E402


def test_tensor_names() -> None:
    assert set(implants.IMPLANT_TENSORS) == {
        "loopvec_pre",
        "loopvec_p0",
        "loopvec_p1",
        "loopvec_p2",
        "l_out-17",
        "result_norm",
    }
    assert implants.DEFAULT_TENSOR in implants.IMPLANT_TENSORS


def test_kinds() -> None:
    assert set(implants.IMPLANT_KINDS) == {"probe", "add", "norm_add", "ablate"}


def test_tool_schemas_have_the_two_milestone_tools() -> None:
    assert set(implants.TOOL_SCHEMAS) == {
        "write_message_to_board",
        "spawn_session_or_reject",
    }
    for name, schema in implants.TOOL_SCHEMAS.items():
        assert schema["type"] == "object"
        assert schema["properties"]["tool"]["const"] == name
        assert schema["required"][0] == "tool"
        assert schema["additionalProperties"] is False


@pytest.mark.parametrize("schema_name", list(implants.TOOL_SCHEMAS))
def test_validator_accepts_valid_calls(schema_name: str) -> None:
    if schema_name == "write_message_to_board":
        call = {"tool": schema_name, "message": "hello"}
    else:
        call = {"tool": schema_name, "action": "spawn", "reason": "needed"}
    ok, why = implants.validate_tool_call(call, schema_name)
    assert ok, why


@pytest.mark.parametrize("schema_name", list(implants.TOOL_SCHEMAS))
def test_validator_rejects_broken_calls(schema_name: str) -> None:
    ok, _ = implants.validate_tool_call({"tool": schema_name}, schema_name)
    assert not ok
    ok, _ = implants.validate_tool_call(
        {"tool": schema_name, "message": "x", "unexpected": 1}, schema_name
    )
    assert not ok
    ok, _ = implants.validate_tool_call("not an object", schema_name)
    assert not ok


def test_validator_rejects_wrong_enum_and_const() -> None:
    ok, _ = implants.validate_tool_call(
        {"tool": "spawn_session_or_reject", "action": "maybe", "reason": "x"},
        "spawn_session_or_reject",
    )
    assert not ok
    ok, _ = implants.validate_tool_call(
        {"tool": "write_message_to_board", "message": "x", "priority": "urgent"},
        "write_message_to_board",
    )
    assert not ok
    ok, _ = implants.validate_tool_call(
        {"tool": "spawn_session_or_reject", "message": "x"},
        "write_message_to_board",
    )
    assert not ok


@pytest.mark.parametrize("schema_name", list(implants.TOOL_SCHEMAS))
def test_gbnf_contains_required_rules_and_tool_literal(schema_name: str) -> None:
    grammar = implants.build_gbnf(schema_name)
    assert grammar.startswith("root ::= ")
    assert "string ::=" in grammar
    assert "ws ::=" in grammar
    assert "{0,96}" in grammar
    tool_literal = json.dumps(json.dumps(schema_name))
    assert tool_literal in grammar
    for key in implants.TOOL_SCHEMAS[schema_name]["required"]:
        assert json.dumps(json.dumps(key)) in grammar


def test_gbnf_is_deterministic_and_rejects_unknown_schema() -> None:
    assert implants.build_gbnf("write_message_to_board") == implants.build_gbnf(
        "write_message_to_board"
    )
    with pytest.raises(KeyError):
        implants.build_gbnf("no_such_tool")


def test_unit_vector() -> None:
    v = implants.unit_vector(64, phase=1)
    assert len(v) == 64
    assert math.isclose(sum(x * x for x in v), 1.0, rel_tol=1e-12)
    with pytest.raises(ValueError):
        implants.unit_vector(0)


def test_jsonl_roundtrip(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "cases.jsonl"
    rows = [{"id": "a", "n": 1}, {"id": "b", "n": 2}]
    assert implants.write_jsonl(target, rows) == 2
    assert implants.read_jsonl(target) == rows
    implants.append_jsonl(target, {"id": "c", "n": 3})
    assert [r["id"] for r in implants.iter_jsonl(target)] == ["a", "b", "c"]


def test_case_builders() -> None:
    idle = implants.make_idle_case("prompt")
    assert idle["mode"] == "idle"

    probe = implants.make_probe_case("prompt", [1.0, 2.0], bias=0.5)
    assert probe["mode"] == "probe"
    assert probe["kind"] == "probe"
    assert probe["vector"] == [1.0, 2.0]
    assert probe["bias"] == 0.5

    steer = implants.make_steer_case("prompt", "norm_add", [0.0, 1.0], alpha=0.25)
    assert steer["mode"] == "steer"
    assert steer["kind"] == "norm_add"
    assert steer["alpha"] == 0.25

    tool = implants.make_tool_case("prompt", "spawn_session_or_reject")
    assert tool["mode"] == "tool"
    assert tool["grammar"] == implants.build_gbnf("spawn_session_or_reject")
    assert tool["implant"]["tensor"] == implants.DEFAULT_TENSOR
    json.dumps(tool)  # every case must be JSON-serialisable


def test_implant_spec_validation() -> None:
    with pytest.raises(ValueError):
        implants.ImplantSpec(kind="wat")
    with pytest.raises(ValueError):
        implants.ImplantSpec(kind="probe", tensor="not-a-tensor")
    with pytest.raises(ValueError):
        implants.ImplantSpec(kind="probe", pos_min=5, pos_max=2)
    with pytest.raises(ValueError):
        implants.ImplantSpec(kind="probe", alpha=-1.0)
    spec = implants.ImplantSpec(kind="probe", gen_only=True, gen_start=4)
    assert spec.to_dict()["gen_only"] is True
    assert spec.to_dict()["gen_start"] == 4


def test_cpp_hook_contract() -> None:
    header = (ROOT / "src" / "implants" / "implant_hook.hpp").read_text(
        encoding="utf-8"
    )
    for needle in (
        "ggml_backend_sched_eval_callback",
        "ggml_backend_tensor_get",
        "ggml_backend_tensor_set",
        "probe",
        "norm_add",
        "ablate",
        "seq_id",
        "pos_min",
        "pos_max",
        "gen_only",
        *implants.IMPLANT_TENSORS,
    ):
        assert needle in header, needle


def test_cpp_cli_contract() -> None:
    cli = (ROOT / "src" / "implants" / "implant_cli.cpp").read_text(encoding="utf-8")
    for needle in (
        "cp.cb_eval",
        "cp.cb_eval_user_data",
        "implant_eval_callback",
        "llama_state_seq_get_data_ext",
        "llama_state_seq_set_data_ext",
        "LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY",
        "llama_memory_seq_rm",
        "llama_sampler_init_grammar",
        "post_detach_max_abs_logit_diff",
        "pre_gate_max_abs_logit_diff",
        "idle_tensor_get_calls",
    ):
        assert needle in cli, needle


def test_cmake_and_build_contract() -> None:
    cmake = (ROOT / "src" / "implants" / "CMakeLists.txt").read_text(encoding="utf-8")
    build = (ROOT / "src" / "implants" / "build.cmd").read_text(encoding="utf-8")
    for needle in (
        "implant_cli",
        "LLAMA_BUILD_DIR",
        "llama-common.lib",
        "llama.lib",
        "ggml.lib",
    ):
        assert needle in cmake, needle
    for needle in (
        "implant_cli",
        "LLAMA_BUILD_DIR",
        "-j 1",
        "TEMP",
        "IMPLANT_BUILD_EXIT",
    ):
        assert needle in build, needle


def test_bench_contract() -> None:
    bench = (ROOT / "bench" / "verify_m3_implants.py").read_text(encoding="utf-8")
    for needle in (
        "post_detach_max_abs_logit_diff",
        "write_message_to_board",
        "spawn_session_or_reject",
        "summary.json",
        "summary.md",
        "max_abs_logit_diff",
        "generation_shift",
    ):
        assert needle in bench, needle
