"""Configuration, chat-template delimiter parsing, and numeric grading for cot_loop_eval."""

from __future__ import annotations
import os
import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from hive import local_config as _lc  # noqa: E402

_SCRATCH = str(_lc.get_path("scratch_root", "HIVE_SCRATCH_ROOT", _REPO_ROOT / "build"))
DEFAULT_MODEL = str(
    _lc.get_path(
        "model_path",
        "HIVE_MODEL_PATH",
        _REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf",
    )
)
import json  # noqa: E402
import re  # noqa: E402
from typing import Any  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_PANEL_PATH = os.path.join(HERE, "panel_reason.json")
FALLBACK_PANEL_PATH = str(
    _REPO_ROOT.parent / "looprelay-panel" / "relay" / "panel_reason.json"
)
DEFAULT_CHAT_TEMPLATE = str(_REPO_ROOT / "relay" / "kvsplice" / "chat_template.jinja")

DEFAULT_EXE = os.path.join(
    _SCRATCH, "relay-fa", "build", "bin", "Release", "llama-server.exe"
)
FALLBACK_EXE = os.path.join(_SCRATCH, "relay-fa", "build", "bin", "llama-server.exe")
DEFAULT_OUT = os.path.join(_SCRATCH, "relay", "cot_loop_eval")

GPU_LOCK_PATH = str(
    _lc.get_path("gpu_lock_path", "HIVE_GPU_LOCK", _Path(_SCRATCH) / "gpu.lock")
)
LOCK_OWNER = "gpu-host-cot-loop-eval"

DEFAULT_FLAG_FILE = os.path.join(_SCRATCH, "relay", "results", "flag.f32")
DEFAULT_TML_CTRL_FILE = os.path.join(_SCRATCH, "relay", "tml_varloop_ctrl.f32")

SEED_GRAPH_BFS = 20261127
SEED_NEEDLE_CHAIN = 20261128

ALL_SUITES = ("gsm8k", "graph_bfs", "needle_chain")
DEFAULT_EVAL_SUITES = ("gsm8k", "graph_bfs", "needle_chain")
DEFAULT_EARLY_EXIT_SUITES = ("gsm8k", "needle_chain")
DEFAULT_EARLY_EXIT_BUDGETS = (64, 128, 256, 512, 2048)
DEFAULT_EARLY_EXIT_ANSWER_TOKENS = 64

DEFAULT_MAX_TOKENS = 2048
DEFAULT_CTX = 98304
DEFAULT_NP = 16
DEFAULT_UB = 512
DEFAULT_PORT = 8191
DEFAULT_HOST = "127.0.0.1"
DEFAULT_VRAM_CAP_MIB = 22200
# A probe that fails this many times in a row counts as an over-limit reading.
MAX_PROBE_FAILURES = 3
# Available host RAM below this floor stops the server.
RAM_FLOOR_MIB = 6144

# Verified Inkling 2 Mini chat-template delimiters (from chat_template.jinja)
INKLING_DELIMITERS: dict[str, str] = {
    "system_open": "<|message_system|><|content_text|>",
    "user_open": "<|message_user|><|content_text|>",
    "think_open": "<|message_model|><|content_thinking|>",
    "think_close": "<|end_message|>",
    "content_open": "<|message_model|><|content_text|>",
    "think_to_content": "<|end_message|><|message_model|><|content_text|>",
    "end_message": "<|end_message|>",
    "end_sampling": "<|content_model_end_sampling|>",
    "content_close": "<|end_message|><|content_model_end_sampling|>",
}

# Named arms registry
ARMS: dict[str, dict[str, str]] = {
    "stock3": {},
    "stock4": {"LOOP_PASSES": "4"},
    "stock5": {"LOOP_PASSES": "5"},
    "hand4_s050": {
        "LOOP_PASSES": "4",
        "MSG_ABLATE": "flag",
        "FLAG_FILE": DEFAULT_FLAG_FILE,
        "FLAG_SCALE": "0.5",
    },
    "hand4_s075": {
        "LOOP_PASSES": "4",
        "MSG_ABLATE": "flag",
        "FLAG_FILE": DEFAULT_FLAG_FILE,
        "FLAG_SCALE": "0.75",
    },
    "hand4_s100": {
        "LOOP_PASSES": "4",
        "MSG_ABLATE": "flag",
        "FLAG_FILE": DEFAULT_FLAG_FILE,
        "FLAG_SCALE": "1.0",
    },
    "hand4_s125": {
        "LOOP_PASSES": "4",
        "MSG_ABLATE": "flag",
        "FLAG_FILE": DEFAULT_FLAG_FILE,
        "FLAG_SCALE": "1.25",
    },
    "gain075_p4": {
        "LOOP_PASSES": "4",
        "LOOP_GAIN_SCALE": "0.75",
        "LOOP_GAIN_SCOPE": "all",
    },
    "gain075_p5": {
        "LOOP_PASSES": "5",
        "LOOP_GAIN_SCALE": "0.75",
        "LOOP_GAIN_SCOPE": "all",
    },
    "gain075_mid_p4": {
        "LOOP_PASSES": "4",
        "LOOP_GAIN_SCALE": "0.75",
        "LOOP_GAIN_SCOPE": "mid",
    },
    "tml_b050_p3": {
        "LOOP_PASSES": "3",
        "LOOP_CTRL_FILE": DEFAULT_TML_CTRL_FILE,
        "LOOP_CTRL_BLEND": "0.5",
        "LOOP_CTRL_SCOPE": "all",
    },
    "tml_b050_p4": {
        "LOOP_PASSES": "4",
        "LOOP_CTRL_FILE": DEFAULT_TML_CTRL_FILE,
        "LOOP_CTRL_BLEND": "0.5",
        "LOOP_CTRL_SCOPE": "all",
    },
    "tml_b050_p5": {
        "LOOP_PASSES": "5",
        "LOOP_CTRL_FILE": DEFAULT_TML_CTRL_FILE,
        "LOOP_CTRL_BLEND": "0.5",
        "LOOP_CTRL_SCOPE": "all",
    },
    "tml_b100_p3": {
        "LOOP_PASSES": "3",
        "LOOP_CTRL_FILE": DEFAULT_TML_CTRL_FILE,
        "LOOP_CTRL_BLEND": "1.0",
        "LOOP_CTRL_SCOPE": "all",
    },
    "tml_b100_p4": {
        "LOOP_PASSES": "4",
        "LOOP_CTRL_FILE": DEFAULT_TML_CTRL_FILE,
        "LOOP_CTRL_BLEND": "1.0",
        "LOOP_CTRL_SCOPE": "all",
    },
    "tml_b100_p5": {
        "LOOP_PASSES": "5",
        "LOOP_CTRL_FILE": DEFAULT_TML_CTRL_FILE,
        "LOOP_CTRL_BLEND": "1.0",
        "LOOP_CTRL_SCOPE": "all",
    },
    "tml_gain_p4": {
        "LOOP_PASSES": "4",
        "LOOP_CTRL_FILE": DEFAULT_TML_CTRL_FILE,
        "LOOP_CTRL_BLEND": "1.0",
        "LOOP_CTRL_SCOPE": "gain",
    },
    "tml_gain_p5": {
        "LOOP_PASSES": "5",
        "LOOP_CTRL_FILE": DEFAULT_TML_CTRL_FILE,
        "LOOP_CTRL_BLEND": "1.0",
        "LOOP_CTRL_SCOPE": "gain",
    },
}

LOOP_ENV_PREFIXES = (
    "LOOP_",
    "LOOPCD_",
    "LOOPLENS",
    "LOOPVEC_",
    "LOOPREAD",
    "MSG_",
    "MSGSTAT",
    "MSGLENS",
    "RELAY_LORA",
    "FLAG_",
    "STATEDUMP",
    "EDGE_",
    "LAYERSTAT",
    "AITKEN_",
)


# ---------------------------------------------------------------------------
# Inkling chat template delimiter extraction & prompt rendering
# ---------------------------------------------------------------------------

_TEMPLATE_CACHE: dict[str, Any] = {}


def _load_jinja_template(template_path: str) -> Any:
    if template_path in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE[template_path]
    import jinja2

    with open(template_path, encoding="utf-8") as fh:
        raw = fh.read()
    cleaned = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", raw)
    env = jinja2.Environment()

    def _raise_exception(msg: str) -> None:
        raise ValueError(msg)

    env.globals["raise_exception"] = _raise_exception
    env.filters["tojson"] = lambda v, **kw: json.dumps(
        v,
        sort_keys=kw.get("sort_keys", False),
        separators=kw.get("separators", None),
    )
    tpl = env.from_string(cleaned)
    _TEMPLATE_CACHE[template_path] = tpl
    return tpl


def parse_inkling_delimiters(
    template_path: str = DEFAULT_CHAT_TEMPLATE,
) -> dict[str, str]:
    """Parse exact thought/content delimiters by rendering chat_template.jinja with sentinels."""
    if not template_path or not os.path.exists(template_path):
        return dict(INKLING_DELIMITERS)

    tpl = _load_jinja_template(template_path)
    rendered = tpl.render(
        messages=[
            {"role": "system", "content": "__SYS__"},
            {"role": "user", "content": "__USER__"},
            {
                "role": "assistant",
                "reasoning_content": "__THINK__",
                "content": "__CONTENT__",
            },
        ],
        reasoning_effort=0.9,
    )

    m_sys = re.search(r"^(.*?)__SYS__(<\|end_message\|>)", rendered, re.S)
    m_usr = re.search(
        r"(<\|message_user\|>.*?)__USER__(<\|end_message\|>)", rendered, re.S
    )
    m_asst = re.search(
        r"__USER__<\|end_message\|>(.*?)__THINK__(.*?)__CONTENT__(.*)$",
        rendered,
        re.S,
    )
    if not (m_sys and m_usr and m_asst):
        raise ValueError(
            f"Could not parse Inkling delimiters from {template_path}: {rendered!r}"
        )

    think_open = m_asst.group(1)
    think_to_content = m_asst.group(2)
    content_close = m_asst.group(3)

    end_msg = m_usr.group(2)
    if not think_to_content.startswith(end_msg):
        raise ValueError(f"Unexpected think_to_content delimiter: {think_to_content!r}")
    content_open = think_to_content[len(end_msg) :]

    if not content_close.startswith(end_msg):
        raise ValueError(f"Unexpected content_close delimiter: {content_close!r}")
    end_sampling = content_close[len(end_msg) :]

    return {
        "system_open": m_sys.group(1),
        "user_open": m_usr.group(1),
        "think_open": think_open,
        "think_close": end_msg,
        "content_open": content_open,
        "think_to_content": think_to_content,
        "end_message": end_msg,
        "end_sampling": end_sampling,
        "content_close": content_close,
    }


EFFORT_MAP: dict[str, float] = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}


def render_inkling_prompt_fallback(
    messages: list[dict[str, Any]],
    reasoning_effort: float | str = 0.9,
) -> str:
    """Pure-Python equivalent of chat_template.jinja for system/user/assistant messages."""
    role_token = {
        "user": "<|message_user|>",
        "assistant": "<|message_model|>",
        "system": "<|message_system|>",
        "tool": "<|message_tool|>",
    }
    if isinstance(reasoning_effort, str):
        key = reasoning_effort.strip()
        if key not in EFFORT_MAP:
            raise ValueError(f"Unknown reasoning_effort: {reasoning_effort}")
        num = EFFORT_MAP[key]
    else:
        num = float(reasoning_effort)
    effort_str = "0" if num == 0.0 else str(num)
    effort_block = f"<|message_system|><|content_text|>Thinking effort level: {effort_str}<|end_message|>"

    parts: list[str] = []
    effort_emitted = False
    for msg in messages:
        role = msg["role"]
        if role not in role_token:
            raise ValueError(f"Unknown message role: {role}")
        if not effort_emitted and role != "system":
            parts.append(effort_block)
            effort_emitted = True
        rtok = role_token[role]
        rc = msg.get("reasoning_content")
        if role == "assistant" and rc:
            parts.append(f"{rtok}<|content_thinking|>{rc}<|end_message|>")
        content = msg.get("content")
        if isinstance(content, str) and (content or not (role == "assistant" and rc)):
            parts.append(f"{rtok}<|content_text|>{content}<|end_message|>")
        if role == "assistant":
            parts.append("<|content_model_end_sampling|>")
    if not effort_emitted:
        parts.append(effort_block)
    return "".join(parts)


def render_inkling_prompt(
    messages: list[dict[str, Any]],
    reasoning_effort: float | str = 0.9,
    template_path: str = DEFAULT_CHAT_TEMPLATE,
) -> str:
    """Render messages using Inkling's exact Jinja chat template (with pure-Python fallback)."""
    if template_path and os.path.exists(template_path):
        try:
            tpl = _load_jinja_template(template_path)
            return str(tpl.render(messages=messages, reasoning_effort=reasoning_effort))
        except ImportError as exc:
            print(
                f"WARNING: jinja2 unavailable ({exc}); using the fallback prompt renderer",
                file=sys.stderr,
            )
    return render_inkling_prompt_fallback(messages, reasoning_effort=reasoning_effort)


# ---------------------------------------------------------------------------
# Numeric extraction & grading
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_ANSWER_LINE_RE = re.compile(
    r"(?:^|[\n\r\s])\*{0,2}answer\*{0,2}\s*[:=]\s*\*{0,2}\s*([^\n\r]+)",
    re.IGNORECASE,
)


def _extract_last_number(text: str) -> float | None:
    cleaned = text.replace("$", "")
    matches = _NUM_RE.findall(cleaned)
    if not matches:
        return None
    raw = matches[-1].replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None


def extract_numeric_answer(content: str | None) -> float | None:
    """Extract numeric answer from model content: prefers last 'Answer: <num>' line, else last number."""
    if not content or not content.strip():
        return None
    ans_matches = _ANSWER_LINE_RE.findall(content)
    if ans_matches:
        return _extract_last_number(ans_matches[-1])
    return _extract_last_number(content)


def parse_gold_number(gold: int | float | str) -> float:
    if isinstance(gold, (int, float)):
        return float(gold)
    tail = gold.split("####")[-1] if "####" in gold else gold
    val = _extract_last_number(tail)
    if val is None:
        raise ValueError(f"Could not parse numeric gold from: {gold!r}")
    return val


def _format_num(val: float | None) -> int | float | None:
    if val is None:
        return None
    if abs(val - round(val)) < 1e-9:
        return int(round(val))
    return val


def grade_numeric(
    content: str | None,
    gold: int | float | str,
    *,
    exact_int: bool = False,
) -> tuple[int | float | None, bool]:
    """Grade content against numeric gold. Returns (predicted_value, is_correct)."""
    gold_val = parse_gold_number(gold)
    pred_val = extract_numeric_answer(content)
    if pred_val is None:
        return None, False
    if exact_int:
        is_int = abs(pred_val - round(pred_val)) < 1e-9
        pred_out = _format_num(pred_val)
        return pred_out, bool(is_int and int(round(pred_val)) == int(round(gold_val)))
    return _format_num(pred_val), bool(abs(pred_val - gold_val) < 1e-6)


def estimate_tokens(text: str) -> int:
    """Rough BPE token estimate (~4.0 chars/token for English logs and prose)."""
    return max(1, int(round(len(text) / 4.0)))
