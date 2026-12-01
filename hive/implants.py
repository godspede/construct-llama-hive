"""M3 scriptable residual implants: schemas, GBNF grammars and JSONL helpers.

The C++ side (``src/implants/implant_cli.cpp``) reads one JSON case per line
and writes one JSON result per line.  This module is the single Python source
of the tool-call schemas, the grammars the single-shot gate uses, and the case
builders the benchmark and unit tests share.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

# Residual tensors the C++ eval callback knows how to address.
IMPLANT_TENSORS: tuple[str, ...] = (
    "loopvec_pre",
    "loopvec_p0",
    "loopvec_p1",
    "loopvec_p2",
    "l_out-17",
    "result_norm",
)
DEFAULT_TENSOR = "loopvec_p2"

IMPLANT_KINDS: tuple[str, ...] = ("probe", "add", "norm_add", "ablate")

# Two single-shot tool schemas.  The grammar builder below turns each into a
# bounded GBNF grammar so the gate can only emit a complete, valid object.
TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "write_message_to_board": {
        "type": "object",
        "required": ["tool", "message"],
        "properties": {
            "tool": {"type": "string", "const": "write_message_to_board"},
            "message": {"type": "string"},
            "priority": {"type": "string", "enum": ["low", "normal", "high"]},
        },
        "additionalProperties": False,
    },
    "spawn_session_or_reject": {
        "type": "object",
        "required": ["tool", "action", "reason"],
        "properties": {
            "tool": {"type": "string", "const": "spawn_session_or_reject"},
            "action": {"type": "string", "enum": ["spawn", "reject"]},
            "reason": {"type": "string"},
        },
        "additionalProperties": False,
    },
}

# The string rule keeps the gate bounded, so a greedy model cannot run away
# before the object closes.  Based on llama.cpp's grammars/json.gbnf.
_STRING_RULE = r'string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}) ){0,96} "\""'
_WS_RULE = r"ws ::= [ \t\n\r]*"
_INTEGER_RULE = r'integer ::= "-"? ([0-9] | [1-9] [0-9]{0,9})'
_BOOLEAN_RULE = r'boolean ::= "true" | "false"'


def _gbnf_literal(text: str) -> str:
    """A GBNF literal that matches *text* exactly."""
    return json.dumps(text)


def _json_string_literal(value: str) -> str:
    """A GBNF literal that matches a JSON string, surrounding quotes included."""
    return _gbnf_literal(json.dumps(value))


def _value_gbnf(prop: Mapping[str, Any]) -> str:
    if "const" in prop:
        return _json_string_literal(str(prop["const"]))
    if "enum" in prop:
        return (
            "(" + " | ".join(_json_string_literal(str(v)) for v in prop["enum"]) + ")"
        )
    kind = prop.get("type")
    if kind == "string":
        return "string"
    if kind == "integer":
        return "integer"
    if kind == "boolean":
        return "boolean"
    raise ValueError(f"unsupported JSON schema property: {prop!r}")


def build_gbnf(schema_name: str) -> str:
    """Return a GBNF grammar for one of :data:`TOOL_SCHEMAS`."""
    if schema_name not in TOOL_SCHEMAS:
        raise KeyError(f"unknown tool schema {schema_name!r}")
    schema = TOOL_SCHEMAS[schema_name]
    props: Mapping[str, Any] = schema["properties"]
    required: Sequence[str] = schema["required"]

    parts = [_gbnf_literal("{"), "ws"]
    for index, key in enumerate(required):
        if index:
            parts += [_gbnf_literal(","), "ws"]
        parts += [
            _json_string_literal(key),
            "ws",
            _gbnf_literal(":"),
            "ws",
            _value_gbnf(props[key]),
            "ws",
        ]
    parts += [_gbnf_literal("}")]

    rules = [
        "root ::= " + " ".join(parts),
        _STRING_RULE,
        _WS_RULE,
        _INTEGER_RULE,
        _BOOLEAN_RULE,
    ]
    return "\n".join(rules) + "\n"


def validate_tool_call(obj: Any, schema_name: str) -> tuple[bool, str]:
    """Validate a parsed tool call against one of :data:`TOOL_SCHEMAS`."""
    if schema_name not in TOOL_SCHEMAS:
        return False, f"unknown schema {schema_name!r}"
    if not isinstance(obj, dict):
        return False, "not a JSON object"
    schema = TOOL_SCHEMAS[schema_name]
    props: Mapping[str, Any] = schema["properties"]
    for key in schema["required"]:
        if key not in obj:
            return False, f"missing required field {key!r}"
    if schema.get("additionalProperties") is False:
        extra = sorted(set(obj) - set(props))
        if extra:
            return False, f"unexpected field(s) {extra}"
    for key, prop in props.items():
        if key not in obj:
            continue
        value = obj[key]
        if "const" in prop and value != prop["const"]:
            return False, f"{key!r} must equal {prop['const']!r}"
        if "enum" in prop and value not in prop["enum"]:
            return False, f"{key!r} must be one of {prop['enum']!r}"
        kind = prop.get("type")
        if kind == "string" and not isinstance(value, str):
            return False, f"{key!r} must be a string"
        if kind == "integer" and (
            not isinstance(value, int) or isinstance(value, bool)
        ):
            return False, f"{key!r} must be an integer"
        if kind == "boolean" and not isinstance(value, bool):
            return False, f"{key!r} must be a boolean"
    return True, ""


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------


def unit_vector(n: int, phase: int = 0) -> list[float]:
    """A deterministic unit vector; phase shifts the alternating pattern."""
    if n <= 0:
        raise ValueError("n must be positive")
    raw = [1.0 if (i + phase) % 2 == 0 else -1.0 for i in range(n)]
    scale = sum(x * x for x in raw) ** 0.5
    return [x / scale for x in raw]


@dataclass(frozen=True)
class ImplantSpec:
    """One residual hook, matching ``ImplantHook`` in implant_hook.hpp."""

    kind: str
    tensor: str = DEFAULT_TENSOR
    seq_id: int = 0
    pos_min: int = 0
    pos_max: int | None = None
    gen_only: bool = False
    gen_start: int | None = None
    alpha: float = 0.0
    beta: float = 1.0
    bias: float = 0.0
    vector: tuple[float, ...] = ()
    unit_vector_phase: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in IMPLANT_KINDS:
            raise ValueError(f"kind must be one of {IMPLANT_KINDS}, got {self.kind!r}")
        if self.tensor not in IMPLANT_TENSORS:
            raise ValueError(
                f"tensor must be one of {IMPLANT_TENSORS}, got {self.tensor!r}"
            )
        if self.seq_id < -1:
            raise ValueError("seq_id must be >= -1")
        if self.pos_min < 0:
            raise ValueError("pos_min must be >= 0")
        if self.pos_max is not None and self.pos_max < self.pos_min:
            raise ValueError("pos_max must be >= pos_min")
        if self.gen_start is not None and self.gen_start < 0:
            raise ValueError("gen_start must be >= 0")
        if self.unit_vector_phase is not None and self.unit_vector_phase < 0:
            raise ValueError("unit_vector_phase must be >= 0")
        if self.alpha < 0.0 or self.beta < 0.0:
            raise ValueError("alpha and beta must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "tensor": self.tensor,
            "seq_id": self.seq_id,
            "pos_min": self.pos_min,
            "gen_only": self.gen_only,
            "alpha": self.alpha,
            "beta": self.beta,
            "bias": self.bias,
            "vector": list(self.vector),
        }
        if self.pos_max is not None:
            out["pos_max"] = self.pos_max
        if self.gen_start is not None:
            out["gen_start"] = self.gen_start
        if self.unit_vector_phase is not None:
            out["unit_vector_phase"] = self.unit_vector_phase
        return out


def make_idle_case(prompt: str, *, case_id: str = "idle") -> dict[str, Any]:
    return {"id": case_id, "mode": "idle", "prompt": prompt}


def make_probe_case(
    prompt: str,
    weights: Sequence[float] | None = None,
    *,
    case_id: str = "probe",
    tensor: str = DEFAULT_TENSOR,
    bias: float = 0.0,
    seq_id: int = 0,
    pos_min: int = 0,
    pos_max: int | None = None,
    gen_only: bool = False,
    gen_start: int | None = None,
    unit_vector_phase: int | None = None,
) -> dict[str, Any]:
    if weights is None and unit_vector_phase is None:
        unit_vector_phase = 1
    spec = ImplantSpec(
        kind="probe",
        tensor=tensor,
        seq_id=seq_id,
        pos_min=pos_min,
        pos_max=pos_max,
        gen_only=gen_only,
        gen_start=gen_start,
        bias=bias,
        vector=tuple(float(x) for x in (weights or ())),
        unit_vector_phase=unit_vector_phase,
    )
    case = {"id": case_id, "mode": "probe", "prompt": prompt}
    case.update(spec.to_dict())
    return case


def make_steer_case(
    prompt: str,
    kind: str,
    vector: Sequence[float] | None = None,
    *,
    case_id: str = "steer",
    tensor: str = DEFAULT_TENSOR,
    seq_id: int = 0,
    pos_min: int = 0,
    pos_max: int | None = None,
    gen_only: bool = False,
    gen_start: int | None = None,
    alpha: float = 0.5,
    beta: float = 1.0,
    ngen: int = 8,
    unit_vector_phase: int | None = None,
) -> dict[str, Any]:
    if kind == "probe":
        raise ValueError("steer cases use add, norm_add or ablate")
    if vector is None and unit_vector_phase is None:
        unit_vector_phase = 0
    spec = ImplantSpec(
        kind=kind,
        tensor=tensor,
        seq_id=seq_id,
        pos_min=pos_min,
        pos_max=pos_max,
        gen_only=gen_only,
        gen_start=gen_start,
        alpha=alpha,
        beta=beta,
        vector=tuple(float(x) for x in (vector or ())),
        unit_vector_phase=unit_vector_phase,
    )
    case = {"id": case_id, "mode": "steer", "prompt": prompt, "ngen": int(ngen)}
    case.update(spec.to_dict())
    return case


def make_tool_case(
    prompt: str,
    schema_name: str,
    *,
    case_id: str | None = None,
    implant: ImplantSpec | None = None,
    max_tool_tokens: int = 128,
    unit_vector_phase: int = 0,
) -> dict[str, Any]:
    if schema_name not in TOOL_SCHEMAS:
        raise KeyError(f"unknown tool schema {schema_name!r}")
    if implant is None:
        implant = ImplantSpec(
            kind="norm_add",
            tensor=DEFAULT_TENSOR,
            alpha=0.5,
            unit_vector_phase=unit_vector_phase,
        )
    return {
        "id": case_id or f"tool-{schema_name}",
        "mode": "tool",
        "prompt": prompt,
        "schema": schema_name,
        "grammar": build_gbnf(schema_name),
        "grammar_root": "root",
        "max_tool_tokens": int(max_tool_tokens),
        "implant": implant.to_dict(),
    }


# ---------------------------------------------------------------------------
# JSONL helpers
# ---------------------------------------------------------------------------


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write *rows* as JSONL, creating parents; return the row count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
            count += 1
    return count


def append_jsonl(path: str | Path, row: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False))
        handle.write("\n")


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    target = Path(path)
    with target.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))
