# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for the M9 staged pageable-DRAM ``.ikv`` pool.

They cover the pageable LRU model, the single bounded DMA-ring accounting, Tier-2
NVMe spill naming, the staged swap-parity helper and the M9 gate evaluator.  No model
is loaded and no GPU is touched.  Run with:

    python -m pytest tests/test_m9_staged_dram_ikv_unit.py -q
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "bench"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from hive import arena  # noqa: E402
import verify_m9_staged_dram_ikv as m9  # noqa: E402

MIB = 1048576


def _arena(**kwargs) -> arena.KvArena:
    return arena.KvArena(
        "model.gguf", exe="kv_arena_cli.exe", n_seq_max=4, scratch_seq=3, **kwargs
    )


# ---------------------------------------------------------------------------------------------
# Defaults and flags
# ---------------------------------------------------------------------------------------------
def test_m9_defaults_pageable_pool_and_dma_ring():
    assert arena.RAM_CACHE_MIB_DEFAULT == 6144
    assert arena.RAM_CACHE_MIB_MAX == 10240
    assert arena.DMA_STAGING_MIB_DEFAULT == 512
    assert arena.DMA_STAGING_MIB_MAX == 512
    a = _arena()
    assert a.ram_cache_mib == 6144
    assert a.dma_staging_mib == 512
    assert a.nvme_cache_dir is None


def test_m9_clamps_dma_and_ram_cache():
    a = _arena(ram_cache_mib=99999, dma_staging_mib=99999)
    assert a.ram_cache_mib == arena.RAM_CACHE_MIB_MAX
    assert a.dma_staging_mib == arena.DMA_STAGING_MIB_MAX
    b = _arena(ram_cache_mib=-5, dma_staging_mib=-5)
    assert b.ram_cache_mib == 0
    assert b.dma_staging_mib == 0


def test_m9_command_carries_staged_flags(tmp_path):
    a = _arena(nvme_cache_dir=tmp_path / "tier2")
    cmd = a.command("s.jsonl", "r.jsonl", exe="e.exe")
    assert cmd[cmd.index("--ram-cache-mib") + 1] == "6144"
    assert cmd[cmd.index("--dma-staging-mib") + 1] == "512"
    assert cmd[cmd.index("--nvme-cache-dir") + 1] == str(tmp_path / "tier2")


# ---------------------------------------------------------------------------------------------
# Pageable LRU + Tier-2 spill model
# ---------------------------------------------------------------------------------------------
def test_m9_lru_spills_eviction_to_nvme_and_reports_pageable():
    cache = arena.RamLruCache(1, nvme_cache_dir="tier2", dma_staging_mib=256)
    cache.put("a", 700_000, tokens=[1, 2])
    cache.put("b", 700_000, tokens=[3, 4])
    assert cache.evictions == 1
    assert cache.nvme_spills == 1
    assert "a" not in cache.entries
    hit = cache.get("a")
    assert hit is not None
    assert hit["tier"] == "nvme"
    assert hit["pageable"] is True
    assert cache.nvme_hits == 1
    stats = cache.stats()
    assert stats["pageable_entries"] is True
    assert stats["dma_staging_bytes"] == 256 * MIB
    assert stats["nvme_cache_dir"] == "tier2"


def test_m9_lru_without_nvme_counts_plain_miss():
    cache = arena.RamLruCache(1)
    cache.put("a", 300_000)
    cache.put("b", 900_000)
    assert cache.evictions == 1
    assert cache.nvme_spills == 0
    assert cache.get("a") is None
    assert cache.misses == 1


def test_m9_ram_entries_are_never_pinned():
    cache = arena.RamLruCache(2, pinned_supported=True)
    entry = cache.put("k", 4096, logits=[0.1, 0.9], logits_ok=True)
    assert entry["pinned"] is False
    assert entry["pageable"] is True


# ---------------------------------------------------------------------------------------------
# Tier-2 key sanitization
# ---------------------------------------------------------------------------------------------
def test_m9_sanitize_cache_key_is_safe_and_stable():
    key = "ram://station/aurelia:32k"
    name = arena.sanitize_cache_key(key)
    assert all(c.isascii() and (c.isalnum() or c in "._-") for c in name)
    assert " " not in name and "/" not in name and ":" not in name
    assert name == arena.sanitize_cache_key(key)
    assert name != arena.sanitize_cache_key("ram://station/aurelia:100k")
    assert name.endswith("_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:16])


# ---------------------------------------------------------------------------------------------
# Staged swap parity
# ---------------------------------------------------------------------------------------------
def test_m9_staged_swap_parity_exact_and_mismatch():
    ref = {"tokens": [11, 12, 13], "text": "cobalt"}
    same = {"tokens": [11, 12, 13], "text": "cobalt"}
    other = {"tokens": [11, 12, 99], "text": "cobalt"}
    assert arena.staged_swap_parity(ref, same)["match"] is True
    bad = arena.staged_swap_parity(ref, other)
    assert bad["match"] is False
    assert bad["match_tokens"] is False
    assert (
        arena.staged_swap_parity(
            {"tokens": [], "text": ""}, {"tokens": [], "text": ""}
        )["match"]
        is False
    )


# ---------------------------------------------------------------------------------------------
# M9 gate evaluator
# ---------------------------------------------------------------------------------------------
def _synthetic_pass() -> dict:
    return {
        "peak_vram_mib": 21800,
        "vram_free_mib": 2600,
        "process_rss_mib": 11000,
        "free_system_ram_mib": 7000,
        "prelude_coda_speedup": 1.30,
        "ram_32k_load_ms": 18.0,
        "ram_100k_load_ms": 55.0,
        "ram_240k_load_ms": 150.0,
        "ram_100k_speedup_vs_nvme": 6.0,
        "ram_cache_mib": 6144,
        "parity": {
            "32k": {"match": True},
            "100k": {"match": True},
            "240k": {"match": True},
        },
        "bos_strip_tokens": 8,
        "bos_strip_text": "OBSIDIAN",
        "ram_stats": {"pageable_entries": True, "dma_staging_bytes": 256 * MIB},
        "lru_stats": {"evictions": 1, "used_bytes": 100, "cap_bytes": 200},
    }


def test_m9_evaluate_summary_passes_synthetic():
    checks = m9.evaluate_summary(_synthetic_pass())
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]


def test_m9_evaluate_summary_flags_each_regression():
    base = _synthetic_pass()

    def failed(**overrides) -> set[str]:
        summary = dict(base)
        summary.update(overrides)
        return {c["name"] for c in m9.evaluate_summary(summary) if not c["ok"]}

    assert "peak_vram_mib" in failed(peak_vram_mib=23000)
    assert "vram_free_mib" in failed(vram_free_mib=1024)
    assert "process_rss_mib" in failed(process_rss_mib=13000)
    assert "free_system_ram_mib" in failed(free_system_ram_mib=5000)
    assert "prelude_coda_speedup" in failed(prelude_coda_speedup=1.10)
    assert "ram_32k_load_ms" in failed(ram_32k_load_ms=26.0)
    assert "ram_100k_load_ms" in failed(ram_100k_load_ms=80.0)
    assert "ram_240k_load_ms" in failed(ram_240k_load_ms=210.0)
    assert "ram_100k_speedup_vs_nvme" in failed(ram_100k_speedup_vs_nvme=1.2)
    assert "swap_parity" in failed(
        parity={
            "32k": {"match": True},
            "100k": {"match": False},
            "240k": {"match": True},
        }
    )
    assert "bos_strip_cartridge" in failed(bos_strip_text="wrong")
    assert "pageable_entries" in failed(ram_stats={"dma_staging_bytes": 256 * MIB})
    assert "dma_staging_mib" in failed(
        ram_stats={"pageable_entries": True, "dma_staging_bytes": 513 * MIB}
    )
    assert "ram_cache_mib" in failed(ram_cache_mib=12288)
    assert "lru_cap_respected" in failed(
        lru_stats={"evictions": 0, "used_bytes": 1, "cap_bytes": 2}
    )
    ok = m9.evaluate_summary(
        dict(
            base,
            ram_cache_mib=10240,
            ram_stats={
                "pageable_entries": True,
                "dma_staging_bytes": 512 * MIB,
            },
        )
    )
    assert "total_hive_ram_mib" not in {c["name"] for c in ok if not c["ok"]}


def test_m9_swap_case_saves_prompt_state_before_reference_query():
    ops = m9._swap_case_ops("prompt", "ram://k", n_gen=4)
    kinds = [op["op"] for op in ops]
    assert kinds[:3] == ["create", "swap_save", "query"]
    assert kinds[3] == "drop"
    assert ops[4] == {"op": "swap_load", "seq": 1, "path": "ram://k"}
    assert ops[5]["op"] == "query"
    # The reference row is found by op, independent of the post-load query.
    rows = [
        {"op": "swap_save", "path": "ram://k", "swap_save_ms": 1.0},
        {"op": "query", "tokens": [1, 2]},
        {"op": "swap_load", "path": "ram://k", "swap_load_ms": 2.0},
        {"op": "query", "tokens": [1, 2]},
    ]
    assert m9._row(rows, "swap_load", "ram://k")["swap_load_ms"] == 2.0
    assert m9._row(rows, "query")["tokens"] == [1, 2]
