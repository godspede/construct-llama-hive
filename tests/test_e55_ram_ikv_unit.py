# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for the E55 prelude+coda MoE placement, the Tier-1 RAM
``.ikv`` LRU cache, and the BOS-strip cartridge op.

These mirror the C++ planning helpers in ``src/kv_arena/`` and
``src/hive_engine/``; they never load a model or touch the GPU.  Run with:

    python -m pytest tests/test_e55_ram_ikv_unit.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hive.arena import (  # noqa: E402
    RAM_CACHE_MIB_MAX,
    KvArena,
    RamLruCache,
    bos_strip_plan,
    select_cold_moe_layers,
)

MIB = 1048576


# ---------------------------------------------------------------------------------------------
# Prelude+coda cold MoE selection
# ---------------------------------------------------------------------------------------------
def test_select_cold_moe_layers_empty_and_q8_coda_first():
    assert select_cold_moe_layers(0) == []
    assert select_cold_moe_layers(-3) == []
    assert select_cold_moe_layers(4) == [20, 21, 22, 23]
    assert select_cold_moe_layers(6) == [20, 21, 22, 23, 18, 19]


def test_select_cold_moe_layers_coda_then_prelude_no_core():
    assert select_cold_moe_layers(10) == [20, 21, 22, 23, 18, 19, 0, 1, 2, 3]
    assert select_cold_moe_layers(12) == [20, 21, 22, 23, 18, 19, 0, 1, 2, 3, 4, 5]
    assert set(select_cold_moe_layers(12)) == set(range(6)) | set(range(18, 24))
    for count in (4, 6, 10, 12):
        assert not any(6 <= layer <= 17 for layer in select_cold_moe_layers(count))


def test_select_cold_moe_layers_core_only_past_twelve():
    assert select_cold_moe_layers(13) == [20, 21, 22, 23, 18, 19, 0, 1, 2, 3, 4, 5, 6]
    full = select_cold_moe_layers(24)
    assert full == [20, 21, 22, 23, 18, 19] + list(range(6)) + list(range(6, 18))
    assert sorted(full) == list(range(24))
    assert select_cold_moe_layers(100) == full


# ---------------------------------------------------------------------------------------------
# Tier-1 RAM LRU byte-cap model
# ---------------------------------------------------------------------------------------------
def test_ram_lru_evicts_least_recently_used():
    cache = RamLruCache(1, pinned_supported=True)
    assert cache.cap_bytes == MIB
    cache.put("a", 400_000, tokens=[1, 2])
    cache.put("b", 400_000, tokens=[3, 4])
    assert cache.used_bytes == 800_000
    assert cache.get("a") is not None  # a becomes most recent
    cache.put("c", 400_000, tokens=[5])
    assert cache.entries.keys() == {"a", "c"}
    assert cache.used_bytes == 800_000
    assert cache.evictions == 1
    assert cache.hits == 1
    assert cache.misses == 0


def test_ram_lru_replaces_same_key_and_caps():
    cache = RamLruCache(1)
    cache.put("k", 900_000, tokens=[1])
    cache.put("k", 100_000, tokens=[2])
    assert cache.used_bytes == 100_000
    assert cache.entries["k"]["tokens"] == [2]
    with pytest.raises(ValueError):
        cache.put("too-big", MIB + 1)
    stats = cache.stats()
    assert stats["cap_bytes"] == MIB
    assert stats["entries"] == 1


def test_ram_lru_disabled_models_misses():
    cache = RamLruCache(0)
    assert cache.cap_bytes == 0
    with pytest.raises(ValueError):
        cache.put("x", 1)
    assert cache.get("x") is None
    assert cache.stats()["misses"] == 1
    assert RamLruCache(RAM_CACHE_MIB_MAX + 999).cap_mib == RAM_CACHE_MIB_MAX


def test_ram_lru_keeps_logits_with_the_entry():
    cache = RamLruCache(2)
    entry = cache.put(
        "path.ikv", 4096, tokens=[7, 8], logits=[0.1, 0.9], logits_ok=True
    )
    assert entry["logits"] == [0.1, 0.9]
    hit = cache.get("path.ikv")
    assert hit is not None and hit["logits_ok"] is True
    assert hit["pinned"] is False


# ---------------------------------------------------------------------------------------------
# BOS-strip cartridge planning
# ---------------------------------------------------------------------------------------------
def test_bos_strip_plan_small_tokens():
    plan = bos_strip_plan(8, list(range(10)))
    assert plan["applied"] is True
    assert plan["decode_tokens"] == 18
    assert (plan["shift_p0"], plan["shift_p1"], plan["delta"]) == (8, 18, -8)
    assert plan["tail_tokens"] == 10
    assert plan["tail_start"] == 0
    assert plan["tokens"] == list(range(10))


def test_bos_strip_plan_refreshes_one_window():
    plan = bos_strip_plan(8, list(range(5000)))
    assert plan["tail_tokens"] == 1024
    assert plan["tail_start"] == 5000 - 1024


def test_bos_strip_plan_disabled_is_plain_create():
    plan = bos_strip_plan(0, list(range(10)))
    assert plan["applied"] is False
    assert plan["decode_tokens"] == 10
    assert plan["delta"] == 0
    assert plan["tail_tokens"] == 0


# ---------------------------------------------------------------------------------------------
# Manager: ram:// swap ops and cartridge ops
# ---------------------------------------------------------------------------------------------
def _arena() -> KvArena:
    return KvArena("model.gguf", exe="kv_arena_cli.exe", n_seq_max=4, scratch_seq=3)


def test_manager_swap_ram_plan_and_cache_ram_flag():
    arena = _arena()
    arena.create(0, [1, 2, 3])
    arena.swap_save(0, "ram://slot0")
    arena.swap_load(0, "ram://slot0")
    assert arena.ops[1] == {"op": "swap_save", "seq": 0, "path": "ram://slot0"}
    assert arena.ops[2] == {"op": "swap_load", "seq": 0, "path": "ram://slot0"}

    arena.swap_save(0, "slot0.ikv", cache_ram=True)
    assert arena.ops[-1]["cache_ram"] is True
    arena.ram_stats()
    assert arena.ops[-1] == {"op": "ram_stats"}


def test_manager_create_with_bos_strip_keeps_real_tokens():
    arena = _arena()
    arena.create(0, [10, 11, 12], bos_strip=8)
    assert arena.ops[-1]["bos_strip"] == 8
    assert arena.session(0).tokens == [10, 11, 12]


def test_manager_compile_cartridge_plan():
    arena = _arena()
    arena.compile_cartridge(0, [10, 11, 12], bos_strip=8, path="ram://cart0")
    op = arena.ops[-1]
    assert op["op"] == "compile_cartridge"
    assert op["bos_strip"] == 8
    assert op["path"] == "ram://cart0"
    assert arena.session(0).tokens == [10, 11, 12]
    arena.check(0)


def test_manager_command_carries_e55_flags():
    arena = _arena()
    cmd = arena.command("s.jsonl", "r.jsonl", exe="e.exe")
    assert "--cold-moe-layers" in cmd
    assert cmd[cmd.index("--cold-moe-layers") + 1] == "-1"
    assert "--ram-cache-mib" in cmd
    assert cmd[cmd.index("--ram-cache-mib") + 1] == "6144"
    assert arena.ram_cache_mib == 6144
