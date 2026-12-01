# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for the M10 WHT-KV4 3M two-tier warm pool.

These pin the numbers the proof harness claims without loading a model:

* a 64-token page is exactly 540,672 B (8.25 KiB/token),
* :func:`hive.ikv_wht.encode_page` / :func:`decode_page` round-trip one page,
* the unit-Gaussian Lloyd-Max book beats a uniform min-max quantiser,
* WHT-KV4 / DC_mean are scoped to the Global-NoPE layers ``{5, 11, 17, 23}``,
* 64-token pages dedup by content hash,
* Tier-1 honours its DRAM cap and evicts LRU pages to ``.ikv`` cartridges,
* every page, including the needle, reconstructs from either tier,
* each session reserves a 26.25 MiB Tiered-SWA tail, and
* :func:`bench.verify_m10_wht_3m_pool.evaluate_summary` gates correctly.

Run with::

    python -m pytest tests/test_m10_wht_3m_pool_unit.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import verify_m10_wht_3m_pool as harness  # noqa: E402
from hive import ikv_wht as w  # noqa: E402
from hive import wht_pool  # noqa: E402

PAGE_BYTES = 540_672
TAIL_BYTES = 27_525_120  # 26.25 MiB


# ---------------------------------------------------------------------------
# page layout
# ---------------------------------------------------------------------------
def test_page_layout_is_540672_bytes():
    assert w.WHT_PAGE_TOKENS == 64
    assert w.BYTES_WHT_KV4 == 66
    assert (
        w.GLOBAL_PASSES * w.H_KV * 2 * w.WHT_PAGE_TOKENS * w.BYTES_WHT_KV4 == PAGE_BYTES
    )
    assert w.PAGE_PAYLOADS == 8_192
    assert 64 * w.GLOBAL_KV_BYTES == PAGE_BYTES
    assert w.GLOBAL_KV_BYTES / w.KIB == pytest.approx(8.25)
    assert PAGE_BYTES // 4096 == 132 and PAGE_BYTES % 4096 == 0
    assert wht_pool.PAGE_TOKENS == w.WHT_PAGE_TOKENS
    assert wht_pool.PAGE_BYTES == PAGE_BYTES


def test_encode_decode_page_roundtrip():
    rng = np.random.default_rng(101)
    x = rng.normal(size=(w.GLOBAL_PASSES, w.H_KV, 2, w.WHT_PAGE_TOKENS, w.D))
    blob = w.encode_page(x)
    assert len(blob) == PAGE_BYTES
    back = w.decode_page(blob)
    assert back.shape == x.shape
    mse = float(np.mean((back - x) ** 2))
    corr = float(np.corrcoef(back.ravel(), x.ravel())[0, 1])
    assert mse < 0.02, mse
    assert corr > 0.99, corr
    # Deterministic: the same page gives the same content hash input.
    assert w.encode_page(x) == blob
    with pytest.raises(ValueError):
        w.encode_page(x[:, :, :, :32, :])
    with pytest.raises(ValueError):
        w.decode_page(blob[:-1])


# ---------------------------------------------------------------------------
# Lloyd-Max vs a uniform min-max quantiser
# ---------------------------------------------------------------------------
def test_lloyd_max_beats_uniform_minmax():
    rng = np.random.default_rng(202)
    y = w.wht128(rng.normal(size=(256, w.D)), head=3)
    scale = np.sqrt(np.mean(y * y, axis=-1, keepdims=True))
    lloyd = w.LLOYD_MAX_4BIT[w.nearest_levels(y / scale, w.LLOYD_MAX_4BIT)] * scale
    mse_lloyd = float(np.mean((lloyd - y) ** 2))

    n_levels = w.LLOYD_MAX_4BIT.size
    span = np.max(np.abs(y), axis=-1, keepdims=True)
    uniform_levels = np.linspace(-1.0, 1.0, n_levels)[None, :] * span
    codes = np.argmin(np.abs(y[:, :, None] - uniform_levels[:, None, :]), axis=-1)
    uniform = np.take_along_axis(uniform_levels, codes, axis=1)
    mse_uniform = float(np.mean((uniform - y) ** 2))

    assert mse_lloyd < mse_uniform, (mse_lloyd, mse_uniform)
    assert mse_lloyd < 0.9 * mse_uniform, (mse_lloyd, mse_uniform)


# ---------------------------------------------------------------------------
# Global-NoPE layer scoping
# ---------------------------------------------------------------------------
def test_global_nope_layer_scoping():
    assert w.GLOBAL_LAYERS == (5, 11, 17, 23)
    assert w.GLOBAL_SLOT_IDS == (5, 11, 17, 23, 29, 35, 41, 47)
    expected = set(w.GLOBAL_SLOT_IDS)
    for il in range(48):
        assert w.is_global_layer(il) is (il in expected)
    assert sum(w.is_global_layer(il) for il in range(48)) == 8
    assert w.is_global_layer(48) is False


# ---------------------------------------------------------------------------
# two-tier pool
# ---------------------------------------------------------------------------
def test_pool_content_hash_dedup_64tok(tmp_path):
    pool = wht_pool.TwoTierWhtPool(
        4 * wht_pool.PAGE_BYTES, tier2_dir=tmp_path, no_buffering=False
    )
    try:
        page = wht_pool.synthetic_page(7, seed=1)
        first = pool.put_page(page, session="orch0")
        second = pool.put_page(page, session="worker00")
        assert first == second == wht_pool.page_digest(page)

        stats = pool.stats()
        assert stats["page_tokens"] == 64
        assert stats["put_calls"] == 2
        assert stats["dedup_hits"] == 1
        assert stats["unique_pages"] == 1
        assert stats["unique_tokens"] == 64
        assert stats["total_tokens"] == 128

        pool.put_page(wht_pool.synthetic_page(8, seed=1), session="orch0")
        assert pool.stats()["unique_pages"] == 2
    finally:
        pool.close()


def test_tier1_cap_lru_eviction_to_tier2(tmp_path):
    cap = 2 * wht_pool.PAGE_BYTES
    pool = wht_pool.TwoTierWhtPool(
        cap,
        tier2_dir=tmp_path,
        cartridge_bytes=4 * wht_pool.PAGE_BYTES,
        no_buffering=False,
    )
    try:
        pages = [wht_pool.synthetic_page(i, seed=2) for i in range(3)]
        d0 = pool.put_page(pages[0], session="orch0")
        d1 = pool.put_page(pages[1], session="orch0")

        # Touch the oldest page so the LRU victim becomes the second page.
        assert pool.get_page(d0) == pages[0]
        pool.put_page(pages[2], session="orch0")

        records = pool._records
        assert records[d0].resident is True
        assert records[d1].resident is False

        stats = pool.stats()
        assert stats["tier1_pages"] == 2
        assert stats["tier1_bytes"] <= cap
        assert stats["tier2_pages"] == 1
        assert stats["evictions"] == 1

        cartridges = sorted(tmp_path.glob("*.ikv"))
        assert cartridges
        assert all(c.stat().st_size % 4096 == 0 for c in cartridges)

        page, ok = pool.reconstruct(d1)
        assert ok and page == pages[1]
        assert pool.stats()["tier2_hits"] >= 1
    finally:
        pool.close()


def test_full_page_and_needle_recall_across_tiers(tmp_path):
    cap = 2 * wht_pool.PAGE_BYTES
    pool = wht_pool.TwoTierWhtPool(cap, tier2_dir=tmp_path, no_buffering=False)
    try:
        digests = [
            pool.put_page(wht_pool.synthetic_page(100 + i, seed=3), session="orch0")
            for i in range(8)
        ]
        needle = wht_pool.synthetic_page(999, seed=4)
        needle_digest = pool.put_page(needle, session="orch0")
        assert pool.evict_to_tier2(needle_digest) is True

        stats = pool.stats()
        assert stats["tier2_pages"] > 0
        assert stats["unique_pages"] == 9

        recalled = 0
        for digest in list(pool._records):
            page, ok = pool.reconstruct(digest)
            recalled += 1 if page is not None and ok else 0
        assert recalled == stats["unique_pages"]

        got, ok = pool.reconstruct(needle_digest)
        assert ok and np.array_equal(got, needle)

        # The newest page is still resident in Tier-1; spilled pages came back
        # from Tier-2 above, so both tiers returned exact bytes.
        assert pool.get_page(digests[-1]) == wht_pool.synthetic_page(107, seed=3)
        assert pool.stats()["tier1_hits"] >= 1
        assert pool.stats()["tier2_hits"] >= 1
    finally:
        pool.close()


def test_tier2_slab_read_matches_page_reads(tmp_path):
    pool = wht_pool.TwoTierWhtPool(
        0, tier2_dir=tmp_path, cartridge_bytes=8 * PAGE_BYTES, no_buffering=False
    )
    try:
        pages = [wht_pool.synthetic_page(300 + i, seed=8) for i in range(4)]
        digests = [pool.put_page(page, session="slab") for page in pages]
        assert pool.tier2 is not None
        records = [pool._records[d] for d in digests]
        slab = pool.tier2.read_range(
            records[0].cartridge, records[0].offset, 4 * PAGE_BYTES
        )
        assert [slab[i * PAGE_BYTES : (i + 1) * PAGE_BYTES] for i in range(4)] == pages
        assert [pool.get_page(d, promote=False) for d in digests] == pages
    finally:
        pool.close()


def test_no_buffering_swap_session_reads_more_than_32mib_exactly(tmp_path):
    pool = wht_pool.TwoTierWhtPool(
        0, tier2_dir=tmp_path, cartridge_bytes=96 * PAGE_BYTES, no_buffering=True
    )
    try:
        pages = [wht_pool.synthetic_page(700 + i, seed=13) for i in range(75)]
        digests = [pool.put_page(page, session="wide") for page in pages]
        result = pool.swap_session("wide")
        assert result["pages"] == len(pages)
        assert [pool.get_page(d, promote=False) for d in digests] == pages
    finally:
        pool.close()


def test_wht_cli_captures_layer_five():
    source = (
        Path(__file__).resolve().parents[1] / "src/ikv_wht/ikv_wht_cli.cpp"
    ).read_text(encoding="utf-8")
    assert "constexpr int kCaptureLayer = 5;" in source


def test_tiered_swa_tail_math(tmp_path):
    assert w.tiered_swa_bytes() == w.SWA_PAYLOAD_BYTES == TAIL_BYTES
    assert TAIL_BYTES / w.MIB == pytest.approx(26.25)

    pool = wht_pool.TwoTierWhtPool(
        4 * wht_pool.PAGE_BYTES, tier2_dir=tmp_path, no_buffering=False
    )
    try:
        for i, name in enumerate(("orch0", "worker00")):
            pool.put_page(wht_pool.synthetic_page(i, seed=5), session=name)
        stats = pool.stats()
        assert stats["sessions"] == 2
        assert stats["tiered_swa_tail_bytes_per_session"] == TAIL_BYTES
        assert stats["tiered_swa_tail_bytes_total"] == 2 * TAIL_BYTES
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# gate evaluator
# ---------------------------------------------------------------------------
def _passing_summary():
    return {
        "global_passes": {"kv_bytes_per_token": 8_448},
        "tiered_swa": {"payload_bytes": TAIL_BYTES},
        "page_scan": {
            "1m": {"cuda": True, "ms": 1.2, "needle_rank": {"10": 1, "50": 1, "90": 1}}
        },
        "variants": [
            {"name": "wht_kv4", "attention_mse": 0.0004, "output_logit_kl": 0.12},
            {
                "name": "wht_kv4_dc",
                "attention_mse": 0.0002,
                "output_logit_kl": 0.05,
                "top1_match": True,
                "sink_fold_equiv_max_err": 1e-7,
            },
            {
                "name": "wht_combined",
                "attention_mse": 0.0002,
                "output_logit_kl": 0.06,
                "top1_match": True,
                "sink_fold_equiv_max_err": 1e-7,
            },
        ],
        "pool": {
            "unique_tokens": 3_120_000,
            "tier1_mib": 6_143.7,
            "process_rss_mib": 6_000,
            "swap_240k_dram_ms": 120.0,
            "swap_100k_nvme_ms": 200.0,
            "swap_240k_nvme_ms": 500.0,
            "needle_reconstruction_pct": 100.0,
            "unique_pages": 48_750,
            "dedup_hits": 16,
            "tier2_pages": 36_835,
        },
        "free_system_ram_mib": 16_384,
        "vram_used_mib": 18_000,
        "vram_free_mib": 6_000,
    }


def _gates_by_name(summary):
    return {g["name"]: g for g in harness.evaluate_summary(summary)}


def test_as_int_handles_json_numbers():
    assert harness._as_int("6144") == 6144
    assert harness._as_int(6144.9) == 6144
    with pytest.raises(ValueError):
        harness._as_int("not a number")


def test_malformed_probe_fails_its_gate():
    summary = _passing_summary()
    summary["pool"]["process_rss_mib"] = "garbage"
    gate = _gates_by_name(summary)["process_rss_mib"]
    assert gate["ok"] is False
    assert "malformed" in gate["detail"]


def test_evaluate_summary_passes_a_complete_summary():
    gates = harness.evaluate_summary(_passing_summary())
    assert len(gates) == 20
    assert all(g["ok"] for g in gates), [g for g in gates if not g["ok"]]
    assert {
        "global_wht_kv4_8_25_kib",
        "tiered_swa_26_25_mib",
        "needle_page_reconstruction",
        "page_dedup",
        "tier2_nvme_present",
    } <= {g["name"] for g in gates}


@pytest.mark.parametrize(
    "section, key, value, gate",
    [
        ("global_passes", "kv_bytes_per_token", 8_192, "global_wht_kv4_8_25_kib"),
        ("tiered_swa", "payload_bytes", 1, "tiered_swa_26_25_mib"),
        ("page_scan", "ms", 5.0, "page_scan_1m_rank1_fast"),
        ("pool", "unique_tokens", 1_000, "pool_unique_tokens"),
        ("pool", "needle_reconstruction_pct", 99.0, "needle_page_reconstruction"),
        ("pool", "dedup_hits", 0, "page_dedup"),
        ("pool", "tier2_pages", 0, "tier2_nvme_present"),
        ("top", "vram_free_mib", 0, "vram_free_mib"),
    ],
)
def test_evaluate_summary_fails_the_broken_gate(section, key, value, gate):
    summary = _passing_summary()
    target = summary["page_scan"]["1m"] if section == "page_scan" else summary
    if section in ("page_scan", "top"):
        target[key] = value
    else:
        summary[section][key] = value
    gates = _gates_by_name(summary)
    assert gates[gate]["ok"] is False
    assert not all(g["ok"] for g in gates.values())


def test_evaluate_summary_rejects_missing_variants():
    summary = _passing_summary()
    summary["variants"] = []
    gates = _gates_by_name(summary)
    assert gates["dc_mean_beats_plain_wht_kv4"]["ok"] is False
    assert gates["dc_mean_top1_and_kl"]["ok"] is False
    assert gates["combined_top1_and_kl"]["ok"] is False


def test_unit_harness_exits_zero():
    assert harness.run_unit_only(3_120_000) == 0


def test_pool_lru_eviction_order_follows_recency(tmp_path):
    """Oldest-touched resident page is evicted first; get/dedup-put refresh recency."""
    pool = wht_pool.TwoTierWhtPool(
        3 * wht_pool.PAGE_BYTES, tier2_dir=tmp_path, no_buffering=False
    )
    try:
        pages = [wht_pool.synthetic_page(i, seed=5) for i in range(5)]
        d = [pool.put_page(p) for p in pages[:3]]  # a, b, c
        pool.get_page(d[0])  # recency now b, c, a
        pool.put_page(pages[1])  # dedup touch: c, a, b
        d.append(pool.put_page(pages[3]))  # evicts c
        assert set(pool._tier1) == {d[0], d[1], d[3]}
        assert pool._records[d[2]].resident is False
        d.append(pool.put_page(pages[4]))  # evicts a
        assert set(pool._tier1) == {d[1], d[3], d[4]}
        assert pool.stats()["evictions"] == 2
    finally:
        pool.close()
