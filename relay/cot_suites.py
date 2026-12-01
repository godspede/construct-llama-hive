"""Deterministic benchmark suite builders (GSM8K, Graph BFS, Needle Chain) for cot_loop_eval."""

from __future__ import annotations
import collections
import json
import os
import random
from typing import Any
from cot_config import (
    ALL_SUITES,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PANEL_PATH,
    FALLBACK_PANEL_PATH,
    SEED_GRAPH_BFS,
    SEED_NEEDLE_CHAIN,
    _format_num,
    estimate_tokens,
    parse_gold_number,
)

# ---------------------------------------------------------------------------
# Suite 1: GSM8K (40 items from panel_reason.json)
# ---------------------------------------------------------------------------


def resolve_panel_path(panel_path: str | None = None) -> str:
    if panel_path:
        return panel_path
    if os.path.exists(DEFAULT_PANEL_PATH):
        return DEFAULT_PANEL_PATH
    if os.path.exists(FALLBACK_PANEL_PATH):
        return FALLBACK_PANEL_PATH
    return DEFAULT_PANEL_PATH


def load_gsm8k_suite(panel_path: str | None = None) -> list[dict[str, Any]]:
    path = resolve_panel_path(panel_path)
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    raw_items = [it for it in data["items"] if it.get("section") == "gsm8k"]
    items: list[dict[str, Any]] = []
    for it in raw_items:
        gold_num = _format_num(parse_gold_number(it["gold"]))
        items.append(
            {
                "id": it["id"],
                "suite": "gsm8k",
                "gold": gold_num,
                "gold_raw": it["gold"],
                "exact_int": False,
                "max_tokens": int(it.get("max_tokens", DEFAULT_MAX_TOKENS)),
                "messages": list(it["messages"]),
                "meta": {"idx": it.get("idx")},
            }
        )
    return items


# ---------------------------------------------------------------------------
# Suite 2: graph_bfs (20 items, deterministic seed 20261127)
# ---------------------------------------------------------------------------

GRAPH_NODE_POOL: tuple[str, ...] = (
    "kora",
    "velm",
    "tarn",
    "bren",
    "mave",
    "dorn",
    "lusk",
    "peld",
    "cova",
    "halm",
    "nexo",
    "quor",
    "salo",
    "tove",
    "vorn",
    "yalo",
    "zorn",
    "bela",
    "cori",
    "daro",
    "feno",
    "gala",
    "hira",
    "jora",
    "kelo",
    "lira",
    "mora",
    "nara",
    "orla",
    "pera",
    "rila",
    "sora",
    "tira",
    "ulma",
    "vara",
    "wora",
    "xeno",
    "yira",
    "zela",
    "bexo",
)

_GRAPH_SUBSYSTEMS: tuple[str, ...] = (
    "thermal-monitor",
    "power-rail",
    "clock-sync",
    "fan-controller",
    "chassis-sensor",
    "optical-shelf",
    "rack-watchdog",
    "voltage-bus",
    "backup-inverter",
    "cooling-loop",
    "audit-daemon",
    "disk-scrubber",
    "cabinet-latch",
    "ups-telemetry",
    "airflow-probe",
)

_GRAPH_FILLER_TEMPLATES: tuple[str, ...] = (
    "[{ts}] INFO {sub}: cabinet {cab} intake measured {temp}C with steady airflow across bay {bay}.",
    "[{ts}] NOTE {sub}: scheduled diagnostic check on rack {cab} completed without checksum warnings in {ms}ms.",
    "[{ts}] INFO {sub}: redundant power supply unit {bay} reported {volt}V output and nominal load balance.",
    "[{ts}] DEBUG {sub}: heartbeat frame {seq} acknowledged by standby supervisor with {ms}ms jitter.",
    "[{ts}] NOTE {sub}: maintenance clerk verified seal tag #{seq} on aisle {bay} storage enclosure.",
    "[{ts}] INFO {sub}: environmental sensor in zone {cab} logged {hum}% relative humidity and zero condensation.",
    "[{ts}] WARN {sub}: transient fan speed bump to {rpm} RPM on tray {bay} subsided after {ms}ms.",
    "[{ts}] INFO {sub}: archive compaction job #{seq} flushed {kb} KB of telemetry counters to cold disk.",
    "[{ts}] NOTE {sub}: shift handover confirmed fiber patch trays in rack {cab} remain locked and dry.",
    "[{ts}] INFO {sub}: battery bank {bay} float charge held at {volt}V during routine impedance sweep.",
)

# Mean length of a generated filler line; sizes how many to draw for a target length.
GRAPH_FILLER_AVG_CHARS = 122
NEEDLE_FILLER_AVG_CHARS = 135
# Filler is appended until the prompt is within this many characters of its target.
FILLER_TAIL_SLACK_CHARS = 300

GRAPH_BFS_SYS = (
    "You are analyzing a directed network routing log. "
    "Find the minimum number of directed hops from the start node to the target node. "
    "Be concise. End your reply with a final line of the form 'Answer: <integer>'."
)


def bfs_shortest_paths(
    adj: dict[str, list[str]],
    start: str,
    target: str,
) -> tuple[int | None, int]:
    """Return (min_distance, number_of_distinct_shortest_paths) from start to target via BFS."""
    if start == target:
        return 0, 1
    dist: dict[str, int] = {start: 0}
    ways: dict[str, int] = {start: 1}
    queue = collections.deque([start])
    while queue:
        u = queue.popleft()
        du = dist[u]
        if target in dist and du >= dist[target]:
            continue
        for v in adj.get(u, ()):
            if v not in dist:
                dist[v] = du + 1
                ways[v] = ways[u]
                queue.append(v)
            elif dist[v] == du + 1:
                ways[v] += ways[u]
    if target not in dist:
        return None, 0
    return dist[target], ways[target]


def _make_graph_filler_line(rng: random.Random, idx: int) -> str:
    minute = (idx // 6) % 60
    hour = (8 + (idx // 360)) % 24
    sec = (idx * 9 + rng.randint(0, 8)) % 60
    ts = f"2026-11-27T{hour:02d}:{minute:02d}:{sec:02d}Z"
    tpl = rng.choice(_GRAPH_FILLER_TEMPLATES)
    return tpl.format(
        ts=ts,
        sub=rng.choice(_GRAPH_SUBSYSTEMS),
        cab=f"R{rng.randint(1, 18):02d}",
        bay=rng.randint(1, 12),
        temp=f"{rng.uniform(21.0, 29.5):.1f}",
        ms=rng.randint(4, 185),
        volt=f"{rng.uniform(11.8, 12.2):.2f}",
        seq=rng.randint(10000, 99999),
        hum=rng.randint(34, 52),
        rpm=rng.randint(2400, 4800),
        kb=rng.randint(128, 4096),
    )


def generate_graph_bfs_suite(
    n_items: int = 20,
    seed: int = SEED_GRAPH_BFS,
    target_chars: int = 9800,
) -> list[dict[str, Any]]:
    """Deterministically generate n_items directed-graph BFS tasks balanced across depths 4, 5, 6."""
    depths = [4 + (i % 3) for i in range(n_items)]
    items: list[dict[str, Any]] = []

    for i in range(n_items):
        rng = random.Random(f"graph_bfs:{seed}:{i}")
        depth = depths[i]
        n_nodes = rng.randint(20, 28)
        nodes = rng.sample(GRAPH_NODE_POOL, n_nodes)
        path = nodes[: depth + 1]
        start, target = path[0], path[-1]

        adj: dict[str, list[str]] = {u: [] for u in nodes}
        edges: list[tuple[str, str]] = []
        edge_bag: set[tuple[str, str]] = set()

        for j in range(depth):
            u, v = path[j], path[j + 1]
            adj[u].append(v)
            edges.append((u, v))
            edge_bag.add((u, v))

        target_extra = rng.randint(int(n_nodes * 1.15), int(n_nodes * 1.55))
        candidates = [
            (u, v) for u in nodes for v in nodes if u != v and (u, v) not in edge_bag
        ]
        rng.shuffle(candidates)
        added = 0
        for u, v in candidates:
            if added >= target_extra:
                break
            adj[u].append(v)
            d_now, ways_now = bfs_shortest_paths(adj, start, target)
            if d_now == depth and ways_now == 1:
                edges.append((u, v))
                edge_bag.add((u, v))
                added += 1
            else:
                adj[u].pop()

        d_check, ways_check = bfs_shortest_paths(adj, start, target)
        if d_check != depth or ways_check != 1:
            raise RuntimeError(
                f"graph_bfs:{i} failed BFS invariant: dist={d_check}, ways={ways_check}"
            )

        shuffled_edges = list(edges)
        rng.shuffle(shuffled_edges)
        edge_lines = [f"[ROUTE] {u} connects to {v}." for u, v in shuffled_edges]

        edge_chars = sum(len(line) + 1 for line in edge_lines)
        n_filler = max(
            len(edge_lines) + 10, (target_chars - edge_chars) // GRAPH_FILLER_AVG_CHARS
        )
        filler_lines = [_make_graph_filler_line(rng, idx) for idx in range(n_filler)]

        total_lines = len(filler_lines) + len(edge_lines)
        positions = sorted(rng.sample(range(total_lines), len(edge_lines)))
        pos_bag = set(positions)
        log_lines: list[str] = []
        e_idx = 0
        f_idx = 0
        for slot in range(total_lines):
            if slot in pos_bag:
                log_lines.append(edge_lines[e_idx])
                e_idx += 1
            else:
                log_lines.append(filler_lines[f_idx])
                f_idx += 1

        while (
            sum(len(x) + 1 for x in log_lines) < target_chars - FILLER_TAIL_SLACK_CHARS
        ):
            log_lines.append(_make_graph_filler_line(rng, f_idx))
            f_idx += 1

        log_text = "\n".join(log_lines)
        user_prompt = (
            "Below is a telemetry and network routing log. Directed edges are marked as "
            "'<nodeA> connects to <nodeB>.' (edges are one-way from nodeA to nodeB).\n\n"
            f"{log_text}\n\n"
            f"What is the minimum number of directed hops from {start} to {target}? "
            "End your reply with 'Answer: <integer>'."
        )
        items.append(
            {
                "id": f"graph_bfs:{i:02d}",
                "suite": "graph_bfs",
                "gold": depth,
                "exact_int": True,
                "max_tokens": DEFAULT_MAX_TOKENS,
                "messages": [
                    {"role": "system", "content": GRAPH_BFS_SYS},
                    {"role": "user", "content": user_prompt},
                ],
                "meta": {
                    "depth": depth,
                    "n_nodes": n_nodes,
                    "n_edges": len(edges),
                    "start": start,
                    "target": target,
                    "shortest_path": path,
                    "chars": len(user_prompt),
                    "est_tokens": estimate_tokens(user_prompt),
                },
            }
        )
    return items


# ---------------------------------------------------------------------------
# Suite 3: needle_chain (20 items, deterministic seed 20261128)
# ---------------------------------------------------------------------------

_CODE_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"

_NEEDLE_FILLER_TEMPLATES: tuple[str, ...] = (
    "Shift memo ({day}, hall {hall}): courier crate #{crate} arrived sealed from {city} and was logged onto shelf {shelf} after routine customs inspection.",
    "Archive entry ({day}, wing {hall}): quarterly inventory confirmed that {count} ledger folders remain catalogued in steel drawer {shelf} with no missing pages.",
    "Operations note ({day}, sector {hall}): the freight elevator servicing dock {shelf} underwent scheduled cable lubrication and passed load verification.",
    "Facility bulletin ({day}, annex {hall}): contractors repainted the loading bay stripes near gate {shelf}; normal dispatch schedules resume at dawn.",
    "Audit log ({day}, office {hall}): clerk {clerk} reconciled {count} shipping manifests from {city} against the monthly customs summary without discrepancies.",
    "Maintenance report ({day}, gallery {hall}): replacement ballast tubes were installed above workbench {shelf} and the spare parts bin was restocked.",
    "Courier digest ({day}, depot {hall}): afternoon parcel batch #{crate} cleared weight screening and departed toward the {city} regional sorting center.",
    "Security summary ({day}, corridor {hall}): badge readers along stairwell {shelf} were synchronized with the central timekeeper at midnight.",
    "Warehouse log ({day}, block {hall}): pallet wrap stock reached {count} rolls; procurement scheduled replenishment from the {city} supplier next Tuesday.",
    "Reading room note ({day}, vault-annex {hall}): visitors are reminded to return reference binders to trolley {shelf} before closing bell.",
)

_NEEDLE_DAYS: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_NEEDLE_CITIES: tuple[str, ...] = (
    "Oslo",
    "Porto",
    "Ghent",
    "Graz",
    "Lille",
    "Turku",
    "Brno",
    "Cork",
    "Bari",
    "Metz",
)
_NEEDLE_CLERKS: tuple[str, ...] = (
    "H. Lind",
    "M. Novak",
    "S. Weber",
    "R. Patel",
    "C. Silva",
    "T. Okafor",
    "E. Sato",
    "D. Rossi",
)

NEEDLE_CHAIN_SYS = (
    "You are tracing a chain of forwarding codes through an operations archive to locate a numeric vault code. "
    "Follow each forwarding code carefully until you reach a numeric vault code. "
    "Be concise. End your reply with a final line of the form 'Answer: <number>'."
)


def _draw_unique_keys(rng: random.Random, count: int) -> list[str]:
    keys: list[str] = []
    seen: set[str] = set()
    while len(keys) < count:
        k = f"{rng.choice(_CODE_LETTERS)}{rng.choice(_CODE_LETTERS)}-{rng.randint(100, 999)}"
        if k not in seen:
            seen.add(k)
            keys.append(k)
    return keys


def _make_needle_filler_line(rng: random.Random) -> str:
    return rng.choice(_NEEDLE_FILLER_TEMPLATES).format(
        day=rng.choice(_NEEDLE_DAYS),
        hall=rng.choice(
            ("North", "South", "East", "West", "Central", "Lower", "Upper")
        ),
        crate=rng.randint(1000, 9999),
        city=rng.choice(_NEEDLE_CITIES),
        shelf=f"{rng.randint(1, 24)}{rng.choice('ABCDEF')}",
        count=rng.randint(14, 240),
        clerk=rng.choice(_NEEDLE_CLERKS),
    )


def generate_needle_chain_suite(
    n_items: int = 20,
    seed: int = SEED_NEEDLE_CHAIN,
    target_chars: int = 13800,
) -> list[dict[str, Any]]:
    """Deterministically generate n_items k-hop pointer chains balanced across k in {4, 5, 6}."""
    depths = [4 + (i % 3) for i in range(n_items)]
    items: list[dict[str, Any]] = []

    for i in range(n_items):
        rng = random.Random(f"needle_chain:{seed}:{i}")
        depth = depths[i]

        n_dist_fwd = rng.randint(14, 18)
        n_dist_vault = rng.randint(8, 12)
        total_keys_needed = (depth + 1) + (n_dist_fwd * 2) + n_dist_vault
        all_keys = _draw_unique_keys(rng, total_keys_needed)

        chain_keys = all_keys[: depth + 1]
        cursor = depth + 1

        vault_code = rng.randint(1000, 9999)
        used_vault_codes: set[int] = {vault_code}

        records: list[str] = []
        for hop in range(depth):
            records.append(
                f"Forwarding code {chain_keys[hop]} forwards to {chain_keys[hop + 1]}."
            )
        records.append(
            f"Vault entry for {chain_keys[depth]}: numeric vault code is {vault_code}."
        )

        for _ in range(n_dist_fwd):
            dk_from = all_keys[cursor]
            dk_to = all_keys[cursor + 1]
            cursor += 2
            records.append(f"Forwarding code {dk_from} forwards to {dk_to}.")

        for _ in range(n_dist_vault):
            dk_v = all_keys[cursor]
            cursor += 1
            while True:
                dv = rng.randint(1000, 9999)
                if dv not in used_vault_codes:
                    used_vault_codes.add(dv)
                    break
            records.append(f"Vault entry for {dk_v}: numeric vault code is {dv}.")

        rng.shuffle(records)

        rec_chars = sum(len(r) + 1 for r in records)
        n_filler = max(
            len(records) + 15, (target_chars - rec_chars) // NEEDLE_FILLER_AVG_CHARS
        )
        filler_lines = [_make_needle_filler_line(rng) for _ in range(n_filler)]

        total_lines = len(filler_lines) + len(records)
        positions = sorted(rng.sample(range(total_lines), len(records)))
        pos_bag = set(positions)
        doc_lines: list[str] = []
        r_idx = 0
        f_idx = 0
        for slot in range(total_lines):
            if slot in pos_bag:
                doc_lines.append(records[r_idx])
                r_idx += 1
            else:
                doc_lines.append(filler_lines[f_idx])
                f_idx += 1

        while (
            sum(len(x) + 1 for x in doc_lines) < target_chars - FILLER_TAIL_SLACK_CHARS
        ):
            doc_lines.append(_make_needle_filler_line(rng))

        doc_text = "\n".join(doc_lines)
        user_prompt = (
            "Below is an operations archive containing forwarding codes, vault entries, and shift memos.\n\n"
            f"{doc_text}\n\n"
            f"Starting from {chain_keys[0]}, follow the forwarding codes until you reach a numeric vault code. "
            "End your reply with 'Answer: <number>'."
        )
        items.append(
            {
                "id": f"needle_chain:{i:02d}",
                "suite": "needle_chain",
                "gold": vault_code,
                "exact_int": True,
                "max_tokens": DEFAULT_MAX_TOKENS,
                "messages": [
                    {"role": "system", "content": NEEDLE_CHAIN_SYS},
                    {"role": "user", "content": user_prompt},
                ],
                "meta": {
                    "depth": depth,
                    "chain_keys": chain_keys,
                    "n_distractor_fwd": n_dist_fwd,
                    "n_distractor_vault": n_dist_vault,
                    "chars": len(user_prompt),
                    "est_tokens": estimate_tokens(user_prompt),
                },
            }
        )
    return items


def build_suites(
    suite_names: list[str] | tuple[str, ...],
    panel_path: str | None = None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for name in suite_names:
        if name == "gsm8k":
            items.extend(load_gsm8k_suite(panel_path=panel_path))
        elif name == "graph_bfs":
            items.extend(generate_graph_bfs_suite())
        elif name == "needle_chain":
            items.extend(generate_needle_chain_suite())
        else:
            raise ValueError(f"Unknown suite: {name!r} (valid: {ALL_SUITES})")
    return items
