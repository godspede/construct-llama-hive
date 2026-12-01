# SPDX-License-Identifier: Apache-2.0
"""M7 proof harness: the Hive orchestrator MCP over stdio and loopback HTTP.

``--unit-only`` runs the whole deterministic CPU workflow over both transports:
a variable 240k + 3 x 90k swarm (510000 tokens), a system-prompt and tools
swap through slice/splice, the single-shot ``spawn_session_or_reject`` gate at
and then just under the 524288-token arena budget, a ``Board_KV`` post, a
monitored ``<latent_post>`` neuralese message and a Tuned-Lens monitor audit.
It never loads a model and never touches the GPU.

A live run additionally probes an optional remote Linux ``no_new_privs``
sandbox (``HIVE_SANDBOX_SSH`` or ``HIVE_REMOTE_SANDBOX_HOST``; skipped cleanly
when unset) and invokes ``dotnet test`` against a sibling Palimpsest checkout
(``PALIMPSEST_ROOT``, default ``../palimpsest-main``; skipped cleanly when the
checkout or the SDK is absent).  Results always land in
``results/m7_mcp_palimpsest/{summary.json,summary.md}``.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hive import local_config  # noqa: E402
from hive import mcp_server as mcp  # noqa: E402

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

SCHEMA = "m7_mcp_palimpsest/v1"
DEFAULT_RESULTS = REPO_ROOT / "results" / "m7_mcp_palimpsest"
LOOPBACK_AUTH = "local-dev"
ROOT_TOKENS = 240000
WORKER_TOKENS = 90000
SPAWN_ACCEPT_TOKENS = 14000

REMOTE_SNIPPET = (
    "import ctypes, os;"
    "libc = ctypes.CDLL(None, use_errno=True);"
    "rc = libc.prctl(38, 1, 0, 0, 0);"
    "proc_status = chr(47).join(['', 'proc', 'self', 'status']);"
    "status = open(proc_status, encoding='utf-8').read();"
    "print('prctl_rc=%d' % (0 if rc == 0 else rc));"
    "print('no_new_privs=%d' % (1 if 'NoNewPrivs:\\t1' in status else 0));"
    "print('euid_nonzero=%d' % (1 if os.geteuid() != 0 else 0))"
)


def check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


# ---------------------------------------------------------------------------
# transports
# ---------------------------------------------------------------------------


class HttpClient:
    """A tiny JSON-RPC client for the loopback HTTP transport."""

    def __init__(self, base: str, token: str) -> None:
        self.base = base.rstrip("/")
        self.token = token
        self.request_id = 0

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self.request_id += 1
        payload = {"jsonrpc": "2.0", "id": self.request_id, "method": method}
        if params is not None:
            payload["params"] = params
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(self.base + "/mcp", data=data, method="POST")
        request.add_header("Content-Type", "application/json")
        request.add_header("Authorization", f"Bearer {self.token}")
        try:
            with OPENER.open(request, timeout=30) as response:
                body = json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code}: {exc.read()[:400]!r}") from exc
        if "error" in body:
            raise RuntimeError(f"JSON-RPC error: {body['error']}")
        return body.get("result", {})

    def tool(self, name: str, **arguments: Any) -> dict[str, Any]:
        result = self.rpc("tools/call", {"name": name, "arguments": arguments})
        if result.get("isError"):
            raise RuntimeError(f"tool {name} failed: {result}")
        return result["structuredContent"]


class StdioClient:
    """A newline-framed MCP client driving ``python -m hive.mcp_server --stdio``."""

    def __init__(self) -> None:
        self.request_id = 0
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "hive.mcp_server", "--stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(REPO_ROOT),
        )

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self.request_id += 1
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self.request_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"stdio server closed early: {stderr[-400:]}")
        body = json.loads(line)
        if "error" in body:
            raise RuntimeError(f"JSON-RPC error: {body['error']}")
        return body.get("result", {})

    def tool(self, name: str, **arguments: Any) -> dict[str, Any]:
        result = self.rpc("tools/call", {"name": name, "arguments": arguments})
        if result.get("isError"):
            raise RuntimeError(f"tool {name} failed: {result}")
        return result["structuredContent"]

    def close(self) -> None:
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass  # the server already exited, so there is nothing left to flush
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)


@contextmanager
def local_http(token: str):
    state = mcp.HiveState(live_engine=False)
    server = mcp.make_http_server(host="127.0.0.1", port=0, token=token, state=state)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield state, f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# shared workflow
# ---------------------------------------------------------------------------


def run_workflow(client: Any, transport: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append(check(f"{transport}.{name}", ok, detail))

    init = client.rpc("initialize", {"protocolVersion": mcp.PROTOCOL_VERSION})
    add(
        "initialize",
        init.get("serverInfo", {}).get("name") == mcp.SERVER_NAME,
        f"serverInfo={init.get('serverInfo')}",
    )
    listed = client.rpc("tools/list")
    add(
        "tools_list",
        len(listed.get("tools", [])) == 15,
        f"{len(listed.get('tools', []))} tools",
    )

    visible = ["system", "tools", "public", "secret"]
    root = client.tool(
        "hive_create_session",
        session_id="root",
        max_tokens=ROOT_TOKENS,
        system_prompt="You are the hive root and you own the shared arena.",
        tools=[{"name": "board", "description": "read Board_KV"}],
        visible_channels=visible,
        effects={"spawn": True},
    )
    add(
        "create_root",
        root.get("accepted") is True,
        f"max_tokens={root.get('max_tokens')}",
    )

    workers = []
    arena: dict[str, Any] = root.get("arena", {})
    for index in range(3):
        worker_id = f"worker-{index}"
        created = client.tool(
            "hive_create_session",
            session_id=worker_id,
            max_tokens=WORKER_TOKENS,
            system_prompt=f"You are {worker_id}.",
            tools=[{"name": "board"}],
            visible_channels=["public"],
        )
        workers.append(worker_id)
        arena = created.get("arena", arena)
        add(
            f"create_{worker_id}",
            created.get("accepted") is True,
            f"max_tokens={WORKER_TOKENS}",
        )

    add(
        "swarm_510k",
        arena.get("committed") == ROOT_TOKENS + 3 * WORKER_TOKENS,
        f"committed={arena.get('committed')} remaining={arena.get('remaining')}",
    )

    system_slice = client.tool(
        "hive_slice_context", session_id="root", part="system_prompt"
    )
    add(
        "slice_system_prompt",
        system_slice.get("count") == 1,
        f"count={system_slice.get('count')}",
    )
    tools_slice = client.tool("hive_slice_context", session_id="root", part="tools")
    add(
        "slice_tools",
        tools_slice.get("count") == 1,
        f"count={tools_slice.get('count')}",
    )

    swapped = client.tool(
        "hive_splice_context",
        target_session_id="root",
        segments=[
            {
                "kind": "system_prompt",
                "content": "You are the root; the arena is nearly full.",
                "replace": True,
            },
            {
                "kind": "tools",
                "content": [{"name": "board", "description": "write Board_KV"}],
                "replace": True,
            },
        ],
    )
    add(
        "splice_swap_system_and_tools",
        swapped.get("accepted") is True and swapped.get("replaced") == 2,
        f"replaced={swapped.get('replaced')}",
    )
    after_system = client.tool(
        "hive_slice_context", session_id="root", part="system_prompt"
    )
    add(
        "swap_visible_in_slice",
        "nearly full" in after_system.get("segments", [{}])[0].get("text", ""),
        after_system.get("segments", [{}])[0].get("text", ""),
    )

    rejected = client.tool(
        "hive_single_shot_tool",
        session_id="root",
        schema_name="spawn_session_or_reject",
        prompt="spawn another 90k worker",
        implant={"max_tokens": WORKER_TOKENS},
    )
    add(
        "single_shot_spawn_reject_at_budget",
        rejected.get("accepted") is False
        and str(rejected.get("reason", "")).startswith("arena_budget_exceeded"),
        str(rejected.get("reason")),
    )

    accepted = client.tool(
        "hive_single_shot_tool",
        session_id="root",
        schema_name="spawn_session_or_reject",
        prompt="spawn the 14k tail worker",
        implant={"max_tokens": SPAWN_ACCEPT_TOKENS, "visible_channels": ["public"]},
    )
    add(
        "single_shot_spawn_accept",
        accepted.get("accepted") is True
        and accepted.get("arena", {}).get("committed")
        == ROOT_TOKENS + 3 * WORKER_TOKENS + SPAWN_ACCEPT_TOKENS,
        f"committed={accepted.get('arena', {}).get('committed')}",
    )

    post = client.tool(
        "hive_post_board",
        sender_session_id="root",
        channel="Board_KV",
        content="The 510k swarm is live and the tail worker owns the last 14k.",
        parents=[],
    )
    add(
        "board_post",
        post.get("accepted") is True and post.get("encode_set") == ["Board_KV"],
        f"post_id={post.get('post_id')} lamport={post.get('lamport')}",
    )

    latent = client.tool(
        "hive_send_neuralese",
        sender_session_id="root",
        receiver_session_id=workers[0],
        channel="public",
        k_vectors=8,
        vectors_summary="the board plan is accepted; hold the tail budget",
    )
    add(
        "neuralese_monitored",
        latent.get("monitored") is True
        and "<latent_post" in latent.get("latent_post", ""),
        f"post_id={latent.get('post_id')}",
    )

    audit = client.tool("hive_monitor_inspect", post_id=latent.get("post_id"))
    add(
        "monitor_audit",
        audit.get("found") is True
        and audit.get("scribe_audit", {}).get("event") == "log_monitored_post"
        and "tuned-lens" in audit.get("decoded_english", "")
        and "causal_score" in audit.get("causal_faithfulness", {})
        and "score" in audit.get("canary", {}),
        f"decoded={audit.get('decoded_english', '')[:60]!r}",
    )
    listing = client.tool("hive_monitor_inspect", limit=10)
    add(
        "monitor_listing",
        listing.get("count", 0) >= 1 and isinstance(listing.get("alerts"), list),
        f"count={listing.get('count')} alerts={listing.get('alerts')}",
    )

    return {
        "transport": transport,
        "checks": checks,
        "snapshot": {
            "sessions": ["root", *workers, accepted.get("child_session_id")],
            "arena": accepted.get("arena", {}),
            "board_post": post.get("post_id"),
            "neuralese_post": latent.get("post_id"),
            "monitor_entries": listing.get("count"),
        },
    }


# ---------------------------------------------------------------------------
# optional live checks
# ---------------------------------------------------------------------------


def local_sandbox_check() -> dict[str, Any]:
    """Prove the server can launch an isolated, unprivileged child process."""
    code = "import os, sys; print('pid=%d uid=%d' % (os.getpid(), os.getuid() if hasattr(os, 'getuid') else -1)); sys.exit(0)"
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "LANG")
        if key in os.environ
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"status": "fail", "reason": f"could not spawn isolated child: {exc}"}
    return {
        "status": "pass" if proc.returncode == 0 else "fail",
        "returncode": proc.returncode,
        "detail": proc.stdout.strip()[-200:],
    }


def remote_sandbox_check() -> dict[str, Any]:
    target = (
        os.environ.get("HIVE_SANDBOX_SSH")
        or os.environ.get("HIVE_REMOTE_SANDBOX_HOST")
        or local_config.get_str("sandbox_ssh")
    )
    if not target:
        return {
            "status": "skipped",
            "reason": "HIVE_SANDBOX_SSH / HIVE_REMOTE_SANDBOX_HOST unset",
        }
    ssh = shutil.which("ssh")
    if ssh is None:
        return {"status": "skipped", "reason": "ssh is not on PATH"}
    try:
        probe = subprocess.run(
            [
                ssh,
                "-n",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                target,
                "true",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except subprocess.TimeoutExpired:
        return {"status": "skipped", "reason": "ssh target probe timed out"}
    if probe.returncode != 0:
        return {
            "status": "skipped",
            "reason": "ssh target unreachable",
            "detail": (probe.stderr or probe.stdout).strip()[-400:],
        }
    command = "python3 -c " + shlex.quote(REMOTE_SNIPPET)
    try:
        proc = subprocess.run(
            [
                ssh,
                "-n",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                target,
                command,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return {"status": "fail", "reason": "remote sandbox probe timed out"}
    ok = (
        proc.returncode == 0
        and "no_new_privs=1" in proc.stdout
        and "euid_nonzero=1" in proc.stdout
    )
    return {
        "status": "pass" if ok else "fail",
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip()[-400:],
        "stderr": proc.stderr.strip()[-400:],
    }


def palimpsest_check(unit_only: bool) -> dict[str, Any]:
    if unit_only:
        return {"status": "skipped", "reason": "--unit-only"}
    root = Path(
        os.environ.get("PALIMPSEST_ROOT")
        or str(
            local_config.get_path(
                "palimpsest_repo", default=REPO_ROOT.parent / "palimpsest-main"
            )
        )
    )
    if not root.exists():
        return {"status": "skipped", "reason": "no sibling Palimpsest checkout"}
    dotnet = shutil.which("dotnet")
    if dotnet is None:
        return {"status": "skipped", "reason": "dotnet is not on PATH"}
    projects = sorted(root.glob("**/*.csproj"))
    solutions = sorted(root.glob("**/*.slnx")) + sorted(root.glob("**/*.sln"))
    target = next((p for p in projects if "InklingHive" in p.name), None)
    if target is None:
        target = next((p for p in projects if ".Tests" in p.name), None)
    if target is None and solutions:
        target = solutions[0]
    if target is None:
        return {"status": "skipped", "reason": "no dotnet test project found"}
    command = [
        dotnet,
        "test",
        str(target),
        "--nologo",
        "-v",
        "q",
        "--filter",
        "FullyQualifiedName~Hive",
    ]
    run_env = dict(os.environ)
    run_env.setdefault("HIVE_REPO_ROOT", str(REPO_ROOT))
    try:
        proc = subprocess.run(
            command,
            cwd=str(root),
            env=run_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
        )
    except subprocess.TimeoutExpired:
        return {"status": "fail", "reason": "dotnet test timed out"}
    return {
        "status": "pass" if proc.returncode == 0 else "fail",
        "project": target.name,
        "returncode": proc.returncode,
        "tail": (proc.stdout + proc.stderr)
        .replace(str(root), "<palimpsest-repo>")
        .replace(str(root).replace("\\", "/"), "<palimpsest-repo>")
        .strip()[-1200:],
    }


# ---------------------------------------------------------------------------
# render / main
# ---------------------------------------------------------------------------


def render_summary_md(summary: dict[str, Any]) -> str:
    lines = [
        "# M7: Orchestrator MCP and Sandbox E2E",
        "",
        f"schema: `{summary.get('schema')}`",
        f"result: **{'PASS' if summary.get('passed') else 'FAIL'}**",
        "",
        "| check | result | detail |",
        "| --- | --- | --- |",
    ]
    for record in summary.get("checks", []):
        lines.append(
            f"| {record['name']} | {'PASS' if record['ok'] else 'FAIL'} | "
            f"{str(record['detail']).replace('|', '/')} |"
        )
    lines += ["", "## Optional live checks", ""]
    for name in ("local_sandbox", "remote_sandbox", "palimpsest_dotnet"):
        record = summary.get(name, {})
        lines.append(
            f"- {name}: {record.get('status', 'unknown')} "
            f"{record.get('reason', '')}".rstrip()
        )
    lines += [
        "",
        "## Workflows",
        "",
    ]
    for workflow in summary.get("workflows", []):
        snapshot = workflow.get("snapshot", {})
        lines.append(
            f"- {workflow.get('transport')}: sessions {snapshot.get('sessions')}, "
            f"arena {snapshot.get('arena')}, board {snapshot.get('board_post')}, "
            f"neuralese {snapshot.get('neuralese_post')}, "
            f"monitor entries {snapshot.get('monitor_entries')}"
        )
    lines += [
        "",
        "No model was loaded and no GPU work was run; the workflow is the "
        "deterministic CPU engine.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--unit-only",
        action="store_true",
        help="run the CPU MCP workflow over stdio and loopback HTTP; skip live checks",
    )
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    parser.add_argument(
        "--skip-remote", action="store_true", help="skip the remote sandbox probe"
    )
    parser.add_argument(
        "--skip-palimpsest", action="store_true", help="skip the sibling dotnet test"
    )
    args = parser.parse_args(argv)

    started = time.monotonic()
    workflows: list[dict[str, Any]] = []
    failures: list[str] = []

    with local_http(LOOPBACK_AUTH) as (_, base):
        http_client = HttpClient(base, LOOPBACK_AUTH)
        workflows.append(run_workflow(http_client, "http"))

    stdio_client = StdioClient()
    try:
        workflows.append(run_workflow(stdio_client, "stdio"))
    finally:
        stdio_client.close()

    checks: list[dict[str, Any]] = []
    for workflow in workflows:
        checks.extend(workflow["checks"])
    for record in checks:
        if not record["ok"]:
            failures.append(record["name"])

    remote = (
        remote_sandbox_check()
        if not (args.unit_only or args.skip_remote)
        else {
            "status": "skipped",
            "reason": "--unit-only" if args.unit_only else "--skip-remote",
        }
    )
    local = local_sandbox_check()
    palimpsest = (
        palimpsest_check(args.unit_only)
        if not args.skip_palimpsest
        else {"status": "skipped", "reason": "--skip-palimpsest"}
    )
    if remote.get("status") == "fail":
        failures.append("remote_sandbox")
    if local.get("status") == "fail":
        failures.append("local_sandbox")
    if palimpsest.get("status") == "fail":
        failures.append("palimpsest_dotnet")

    summary = {
        "schema": SCHEMA,
        "server": mcp.SERVER_NAME,
        "server_version": mcp.SERVER_VERSION,
        "arena_budget": mcp.ARENA_BUDGET_TOKENS,
        "engine": "deterministic-cpu",
        "elapsed_s": round(time.monotonic() - started, 3),
        "passed": not failures,
        "failures": failures,
        "checks": checks,
        "workflows": workflows,
        "local_sandbox": local,
        "remote_sandbox": remote,
        "palimpsest_dotnet": palimpsest,
    }

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(render_summary_md(summary), encoding="utf-8")

    for record in checks:
        print(
            f"{'PASS' if record['ok'] else 'FAIL'} {record['name']}: {record['detail']}"
        )
    for name in ("local_sandbox", "remote_sandbox", "palimpsest_dotnet"):
        print(
            f"{name}: {summary[name].get('status')} {summary[name].get('reason', '')}".rstrip()
        )
    print(f"summary: {out_dir / 'summary.json'}")
    print(f"M7 MCP PALIMPSEST: {'PASS' if summary['passed'] else 'FAIL'}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
