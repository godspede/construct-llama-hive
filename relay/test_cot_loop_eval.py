r"""Pure-CPU unit and mock-HTTP tests for relay/cot_loop_eval.py.

Never touches the GPU, <scratch-root>\gpu.lock, or llama-server.exe.
"""

from __future__ import annotations
import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import collections  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402


HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cot_loop_eval as E  # noqa: E402


import importlib.util as _ilu  # noqa: E402

import pytest  # noqa: E402

_needs_jinja2 = pytest.mark.skipif(
    _ilu.find_spec("jinja2") is None, reason="needs jinja2"
)


def _independent_bfs(
    adj: dict[str, list[str]], start: str, target: str
) -> tuple[int | None, int]:
    dist = {start: 0}
    ways = {start: 1}
    q = collections.deque([start])
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if v not in dist:
                dist[v] = dist[u] + 1
                ways[v] = ways[u]
                q.append(v)
            elif dist[v] == dist[u] + 1:
                ways[v] += ways[u]
    return dist.get(target), ways.get(target, 0)


def test_graph_bfs_generator():
    a = E.generate_graph_bfs_suite()
    b = E.generate_graph_bfs_suite()
    assert a == b, "graph_bfs generator must be strictly deterministic"
    assert len(a) == 20

    depth_counts = collections.Counter()
    edge_re = re.compile(r"\b([a-z]{4}) connects to ([a-z]{4})\.")
    q_re = re.compile(
        r"minimum number of directed hops from ([a-z]{4}) to ([a-z]{4})\?"
    )

    for it in a:
        assert it["suite"] == "graph_bfs"
        assert it["exact_int"] is True
        assert it["gold"] in (4, 5, 6)
        depth_counts[it["gold"]] += 1

        prompt = it["messages"][-1]["content"]
        est_tok = E.estimate_tokens(prompt)
        assert 2000 <= est_tok <= 3000, (
            f"{it['id']} token estimate {est_tok} outside [2000, 3000]"
        )

        qm = q_re.search(prompt)
        assert qm is not None
        start, target = qm.group(1), qm.group(2)
        assert start == it["meta"]["start"]
        assert target == it["meta"]["target"]

        parsed_edges = edge_re.findall(prompt)
        assert len(parsed_edges) == it["meta"]["n_edges"]
        adj: dict[str, list[str]] = collections.defaultdict(list)
        nodes = set()
        for u, v in parsed_edges:
            assert u != v, "no self-loops allowed"
            adj[u].append(v)
            nodes.add(u)
            nodes.add(v)
        assert 20 <= it["meta"]["n_nodes"] <= 28
        assert len(nodes) <= it["meta"]["n_nodes"]

        dist, ways = _independent_bfs(adj, start, target)
        assert dist == it["gold"], f"{it['id']}: BFS dist {dist} != gold {it['gold']}"
        assert ways == 1, f"{it['id']}: shortest path is not unique (ways={ways})"

    assert depth_counts == {4: 7, 5: 7, 6: 6}


def test_needle_chain_generator():
    a = E.generate_needle_chain_suite()
    b = E.generate_needle_chain_suite()
    assert a == b, "needle_chain generator must be strictly deterministic"
    assert len(a) == 20

    depth_counts = collections.Counter()
    fwd_re = re.compile(
        r"Forwarding code ([A-Z]{2}-\d{3}) forwards to ([A-Z]{2}-\d{3})\."
    )
    vault_re = re.compile(
        r"Vault entry for ([A-Z]{2}-\d{3}): numeric vault code is (\d{4})\."
    )
    start_re = re.compile(
        r"Starting from ([A-Z]{2}-\d{3}), follow the forwarding codes"
    )

    for it in a:
        assert it["suite"] == "needle_chain"
        assert it["exact_int"] is True
        assert 1000 <= it["gold"] <= 9999
        depth = it["meta"]["depth"]
        assert depth in (4, 5, 6)
        depth_counts[depth] += 1

        prompt = it["messages"][-1]["content"]
        est_tok = E.estimate_tokens(prompt)
        assert 3000 <= est_tok <= 4000, (
            f"{it['id']} token estimate {est_tok} outside [3000, 4000]"
        )

        sm = start_re.search(prompt)
        assert sm is not None
        cur = sm.group(1)
        assert cur == it["meta"]["chain_keys"][0]

        fwd_pairs = fwd_re.findall(prompt)
        vault_pairs = vault_re.findall(prompt)

        fwd_map: dict[str, str] = {}
        for k_from, k_to in fwd_pairs:
            assert k_from not in fwd_map, (
                f"{it['id']}: duplicate forwarding key {k_from}"
            )
            fwd_map[k_from] = k_to

        vault_map: dict[str, int] = {}
        for k_v, code_s in vault_pairs:
            assert k_v not in vault_map, f"{it['id']}: duplicate vault key {k_v}"
            assert k_v not in fwd_map, (
                f"{it['id']}: key {k_v} collides between forwarding and vault"
            )
            vault_map[k_v] = int(code_s)

        hops = 0
        visited = {cur}
        while cur in fwd_map:
            cur = fwd_map[cur]
            assert cur not in visited, f"{it['id']}: cycle detected at {cur}"
            visited.add(cur)
            hops += 1

        assert hops == depth, f"{it['id']}: walked {hops} hops, expected {depth}"
        assert cur in vault_map, (
            f"{it['id']}: terminal key {cur} missing from vault entries"
        )
        assert vault_map[cur] == it["gold"]

        other_codes = [v for k, v in vault_map.items() if k != cur]
        assert len(other_codes) >= 8
        assert it["gold"] not in other_codes

    assert depth_counts == {4: 7, 5: 7, 6: 6}


def test_gsm8k_loader():
    items = E.load_gsm8k_suite()
    assert len(items) == 40
    ids = set()
    for it in items:
        assert it["suite"] == "gsm8k"
        assert it["id"].startswith("gsm8k:")
        assert it["id"] not in ids
        ids.add(it["id"])
        assert isinstance(it["gold"], (int, float))
        assert it["max_tokens"] == 2048
        assert len(it["messages"]) >= 2
        assert it["messages"][-1]["role"] == "user"
        assert len(it["messages"][-1]["content"].strip()) > 20


def test_numeric_grader():
    assert E.grade_numeric("Let's compute carefully.\nAnswer: 42", 42) == (42, True)
    assert E.grade_numeric("Total cost is computed.\nAnswer: $1,250.50", 1250.5) == (
        1250.5,
        True,
    )
    assert E.grade_numeric("Delta is negative.\nAnswer: -7", -7) == (-7, True)
    assert E.grade_numeric("**Answer:** 42", "#### 42") == (42, True)
    assert E.grade_numeric("Answer: 100\nWait, actually:\nAnswer: 42", 42) == (42, True)

    assert E.grade_numeric("", 42) == (None, False)
    assert E.grade_numeric("   \n\t ", 42) == (None, False)
    assert E.grade_numeric("I cannot solve this problem.", 42) == (None, False)
    assert E.grade_numeric("Step 1 gave 42.\nAnswer: unknown", 42) == (None, False)

    assert E.grade_numeric("First we get 10, then multiply to reach 42.", 42) == (
        42,
        True,
    )
    assert E.grade_numeric("The total comes to $1,250.50.", 1250.5) == (1250.5, True)
    assert E.grade_numeric("We checked 3, 4 and got -7.", -7) == (-7, True)

    assert E.grade_numeric("Answer: 42.5", 42, exact_int=True) == (42.5, False)
    assert E.grade_numeric("Answer: 42", 42, exact_int=True) == (42, True)


def _start_mock_server():
    state = {
        "chat_calls": [],
        "completion_calls": [],
        "lock": threading.Lock(),
    }

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            req = json.loads(raw)

            if self.path == "/v1/chat/completions":
                with state["lock"]:
                    idx = len(state["chat_calls"])
                    state["chat_calls"].append(req)
                user_msg = req["messages"][-1]["content"]
                m_vault = re.search(r"Starting from ([A-Z]{2}-\d{3})", user_msg)
                if m_vault:
                    fwd = dict(
                        re.findall(
                            r"Forwarding code ([A-Z]{2}-\d{3}) forwards to ([A-Z]{2}-\d{3})\.",
                            user_msg,
                        )
                    )
                    vlt = dict(
                        re.findall(
                            r"Vault entry for ([A-Z]{2}-\d{3}): numeric vault code is (\d{4})\.",
                            user_msg,
                        )
                    )
                    cur = m_vault.group(1)
                    while cur in fwd:
                        cur = fwd[cur]
                    ans = vlt[cur]
                    content = f"Answer: {ans}"
                    finish = "stop"
                elif "minimum number of directed hops" in user_msg:
                    content = "Answer: 4"
                    finish = "stop"
                else:
                    if idx % 2 == 0:
                        content = "Answer: 7"
                        finish = "stop"
                    else:
                        content = "Answer: 999999"
                        finish = "length"

                reasoning = "Step-by-step reasoning " * 40
                resp = {
                    "id": f"chatcmpl-{idx}",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": finish,
                            "message": {
                                "role": "assistant",
                                "content": content,
                                "reasoning_content": reasoning,
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 180,
                    },
                }
            elif self.path == "/completion":
                with state["lock"]:
                    idx = len(state["completion_calls"])
                    state["completion_calls"].append(req)
                prompt = req["prompt"]
                n_pred = int(req["n_predict"])
                if E.INKLING_DELIMITERS["think_to_content"] in prompt:
                    resp = {
                        "content": "Answer: 7",
                        "tokens_predicted": 5,
                        "stopped_eos": True,
                        "stopped_limit": False,
                        "stopped_word": True,
                        "stopping_word": E.INKLING_DELIMITERS["end_message"],
                    }
                else:
                    if n_pred <= 64:
                        resp = {
                            "content": "Thinking truncated at budget 64...",
                            "tokens_predicted": n_pred,
                            "stopped_eos": False,
                            "stopped_limit": True,
                            "stopped_word": False,
                            "stopping_word": "",
                        }
                    else:
                        resp = {
                            "content": "Finished thinking naturally in 40 tokens.",
                            "tokens_predicted": 40,
                            "stopped_eos": False,
                            "stopped_limit": False,
                            "stopped_word": True,
                            "stopping_word": E.INKLING_DELIMITERS["end_message"],
                        }
            else:
                self.send_response(404)
                self.end_headers()
                return

            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", state


@_needs_jinja2
def test_mock_http_eval_resume_and_early_exit(tmp_path):
    server, url, state = _start_mock_server()
    out_dir = str(tmp_path / "eval_out")
    try:
        rc = E.main(
            [
                "--mode",
                "eval",
                "--arms",
                "stock3,tml_b100_p4",
                "--suites",
                "gsm8k,graph_bfs,needle_chain",
                "--limit",
                "2",
                "--np",
                "4",
                "--no-server",
                "--url",
                url,
                "--out",
                out_dir,
            ]
        )
        assert rc == 0
        assert len(state["chat_calls"]) == 12

        for arm in ("stock3", "tml_b100_p4"):
            rows = E.read_jsonl(os.path.join(out_dir, f"{arm}.jsonl"))
            assert len(rows) == 6
            for r in rows:
                assert {
                    "id",
                    "suite",
                    "gold",
                    "pred",
                    "correct",
                    "reasoning_tokens",
                    "content_tokens",
                    "truncated",
                    "elapsed_s",
                    "reasoning_text",
                    "content_text",
                } <= set(r.keys())
                assert len(r["reasoning_text"]) <= 400
            nc_rows = [r for r in rows if r["suite"] == "needle_chain"]
            assert all(r["correct"] for r in nc_rows)

        summary_md = _Path(out_dir, "summary.md").read_text(encoding="utf-8")
        assert "| stock3 |" in summary_md
        assert "| tml_b100_p4 |" in summary_md
        summary_json = json.loads(
            _Path(out_dir, "summary.json").read_text(encoding="utf-8")
        )
        assert set(summary_json["arms"].keys()) == {"stock3", "tml_b100_p4"}

        calls_before = len(state["chat_calls"])
        rc = E.main(
            [
                "--mode",
                "eval",
                "--arms",
                "stock3,tml_b100_p4",
                "--suites",
                "gsm8k,graph_bfs,needle_chain",
                "--limit",
                "2",
                "--np",
                "4",
                "--no-server",
                "--url",
                url,
                "--out",
                out_dir,
            ]
        )
        assert rc == 0
        assert len(state["chat_calls"]) == calls_before

        os.remove(os.path.join(out_dir, "summary.md"))
        rc = E.main(["--mode", "summarize", "--out", out_dir])
        assert rc == 0
        assert os.path.exists(os.path.join(out_dir, "summary.md"))

        rc = E.main(
            [
                "--mode",
                "early-exit",
                "--arms",
                "stock3",
                "--suites",
                "gsm8k,needle_chain",
                "--budgets",
                "64,256",
                "--limit",
                "1",
                "--np",
                "2",
                "--no-server",
                "--url",
                url,
                "--out",
                out_dir,
            ]
        )
        assert rc == 0
        assert len(state["completion_calls"]) == 8

        stage1_calls = [
            c
            for c in state["completion_calls"]
            if E.INKLING_DELIMITERS["think_to_content"] not in c["prompt"]
        ]
        stage2_calls = [
            c
            for c in state["completion_calls"]
            if E.INKLING_DELIMITERS["think_to_content"] in c["prompt"]
        ]
        assert len(stage1_calls) == 4
        assert len(stage2_calls) == 4
        for c1 in stage1_calls:
            assert c1["prompt"].endswith(E.INKLING_DELIMITERS["think_open"])
            assert E.INKLING_DELIMITERS["think_close"] in c1["stop"]
        for c2 in stage2_calls:
            assert c2["n_predict"] == E.DEFAULT_EARLY_EXIT_ANSWER_TOKENS
            assert c2["prompt"].endswith(E.INKLING_DELIMITERS["think_to_content"])
            assert any(c2["prompt"].startswith(c1["prompt"]) for c1 in stage1_calls)

        rows_b64 = E.read_jsonl(os.path.join(out_dir, "early_exit_stock3_B64.jsonl"))
        rows_b256 = E.read_jsonl(os.path.join(out_dir, "early_exit_stock3_B256.jsonl"))
        assert len(rows_b64) == 2 and all(
            not r["thought_finished_naturally"] for r in rows_b64
        )
        assert len(rows_b256) == 2 and all(
            r["thought_finished_naturally"] for r in rows_b256
        )

        ee_md = _Path(out_dir, "early_exit_summary.md").read_text(encoding="utf-8")
        assert "| stock3 | 64 |" in ee_md
        assert "| stock3 | 256 |" in ee_md

        comp_before = len(state["completion_calls"])
        rc = E.main(
            [
                "--mode",
                "early-exit",
                "--arms",
                "stock3",
                "--suites",
                "gsm8k,needle_chain",
                "--budgets",
                "64,256",
                "--limit",
                "1",
                "--np",
                "2",
                "--no-server",
                "--url",
                url,
                "--out",
                out_dir,
            ]
        )
        assert rc == 0
        assert len(state["completion_calls"]) == comp_before
    finally:
        server.shutdown()
        server.server_close()


@_needs_jinja2
def test_inkling_delimiters_and_arm_registry():
    assert os.path.exists(E.DEFAULT_CHAT_TEMPLATE), f"missing {E.DEFAULT_CHAT_TEMPLATE}"
    delim = E.parse_inkling_delimiters(E.DEFAULT_CHAT_TEMPLATE)

    assert delim["system_open"] == "<|message_system|><|content_text|>"
    assert delim["user_open"] == "<|message_user|><|content_text|>"
    assert delim["think_open"] == "<|message_model|><|content_thinking|>"
    assert delim["think_close"] == "<|end_message|>"
    assert delim["content_open"] == "<|message_model|><|content_text|>"
    assert (
        delim["think_to_content"] == "<|end_message|><|message_model|><|content_text|>"
    )
    assert delim["end_message"] == "<|end_message|>"
    assert delim["end_sampling"] == "<|content_model_end_sampling|>"
    assert delim == E.INKLING_DELIMITERS

    msgs = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "What is 2 + 2?"},
    ]
    rendered_jinja = E.render_inkling_prompt(
        msgs, reasoning_effort=0.9, template_path=E.DEFAULT_CHAT_TEMPLATE
    )
    rendered_py = E.render_inkling_prompt_fallback(msgs, reasoning_effort=0.9)
    assert rendered_jinja == rendered_py
    assert "Thinking effort level: 0.9" in rendered_jinja

    expected_arms = {
        "stock3",
        "stock4",
        "stock5",
        "hand4_s050",
        "hand4_s075",
        "hand4_s100",
        "hand4_s125",
        "gain075_p4",
        "gain075_p5",
        "gain075_mid_p4",
        "tml_b050_p3",
        "tml_b050_p4",
        "tml_b050_p5",
        "tml_b100_p3",
        "tml_b100_p4",
        "tml_b100_p5",
        "tml_gain_p4",
        "tml_gain_p5",
    }
    assert set(E.ARMS.keys()) == expected_arms

    dirty_env = {
        "PATH": "C:\\Windows",
        "LOOP_PASSES": "6",
        "LOOP_CTRL_BLEND": "0.9",
        "MSG_ABLATE": "flag",
        "FLAG_SCALE": "9.9",
    }
    clean_stock3 = E.build_server_env(dirty_env, "stock3")
    assert clean_stock3 == {"PATH": "C:\\Windows"}

    tml_env = E.build_server_env(dirty_env, "tml_gain_p5")
    assert tml_env["LOOP_PASSES"] == "5"
    assert tml_env["LOOP_CTRL_BLEND"] == "1.0"
    assert tml_env["LOOP_CTRL_SCOPE"] == "gain"
    assert "MSG_ABLATE" not in tml_env and "FLAG_SCALE" not in tml_env

    assert E.DEFAULT_VRAM_CAP_MIB == 22200
    assert E.DEFAULT_CTX == 98304
    assert E.avail_ram_mib() > 0

    cmd = E.build_server_cmd(E.DEFAULT_EXE, E.DEFAULT_MODEL)
    assert "--swa-full" not in cmd
    assert "-lm" in cmd
    assert "--cache-ram" in cmd
    assert "--kv-unified" in cmd
    assert "--flash-attn" in cmd and "on" in cmd
    assert "--cache-type-k" in cmd and "--cache-type-v" in cmd
    assert "--jinja" in cmd
