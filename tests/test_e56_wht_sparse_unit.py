# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for the E56 WHT-KV4 / 2-bit sparse pager.

These never load a model and never touch the GPU.  They pin:

* the 128-point signed WHT is exactly self-inverse and orthonormal,
* per-head Rademacher signs are deterministic and head-specific,
* ``DC_mean`` subtraction plus attention-sink folding is algebraically exact,
* ``WHT-KV4 + DC_mean`` reduces attention KL versus plain ``WHT-KV4`` and the
  block-32 ``Q4_0`` reference,
* the tiered SWA byte accounting, and
* the WHT-2bit page scanner recalls the needle page at 10/50/90 percent depth.

Run with::

    python -m pytest tests/test_e56_wht_sparse_unit.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hive import ikv_wht as w  # noqa: E402


# ---------------------------------------------------------------------------
# transform
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("head", [0, 1, 7])
def test_wht128_is_exactly_self_inverse(head):
    rng = np.random.default_rng(100 + head)
    x = rng.normal(size=(5, w.D))
    y = w.wht128(x, head=head)
    back = w.wht128(y, head=head)
    np.testing.assert_allclose(back, x, atol=1e-12, rtol=0)


def test_wht128_preserves_energy():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3, 4, w.D))
    y = w.wht128(x, head=3)
    np.testing.assert_allclose(
        np.sum(y * y, axis=-1), np.sum(x * x, axis=-1), rtol=1e-12
    )


def test_rademacher_signs_are_deterministic_and_head_specific():
    a = w.rademacher_signs(4)
    b = w.rademacher_signs(4)
    c = w.rademacher_signs(5)
    assert a.shape == (w.D,)
    assert set(np.unique(a)).issubset({-1.0, 1.0})
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_codec_payload_sizes():
    rng = np.random.default_rng(3)
    v = rng.normal(size=w.D)
    assert len(w.wht_kv4_encode(v, head=0)) == w.BYTES_WHT_KV4 == 66
    assert len(w.wht_k2v2_encode(v, head=0)) == w.BYTES_WHT_K2V2 == 34
    assert len(w.q4_0_reference_encode(v)) == w.BYTES_Q4_0 == 72


def test_codec_roundtrip_is_close_for_gaussian_vectors():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(64, w.D))
    err4 = []
    err2 = []
    for v in x:
        err4.append(
            np.mean((w.wht_kv4_decode(w.wht_kv4_encode(v, head=0), head=0) - v) ** 2)
        )
        err2.append(
            np.mean((w.wht_k2v2_decode(w.wht_k2v2_encode(v, head=0), head=0) - v) ** 2)
        )
    assert float(np.mean(err4)) < float(np.mean(err2))
    assert math.isfinite(float(np.mean(err4)))


# ---------------------------------------------------------------------------
# DC mean + sink folding
# ---------------------------------------------------------------------------
def test_dc_mean_sink_folding_is_exact_without_quantisation():
    rng = np.random.default_rng(11)
    keys = rng.normal(size=(96, w.D))
    values = rng.normal(size=(96, w.D))
    q = rng.normal(size=w.D)
    sink = 1.75

    mu = w.per_head_mean(keys)
    p0 = w.attention_distribution(q, keys, sink)
    p1 = w.attention_distribution(q, keys - mu, w.fold_sink_logit(q, mu, sink))
    np.testing.assert_allclose(p1, p0, atol=1e-12, rtol=0)

    out0 = w.attention_output(q, keys, values, sink)
    out1 = w.attention_output(q, keys - mu, values, w.fold_sink_logit(q, mu, sink))
    np.testing.assert_allclose(out1, out0, atol=1e-12, rtol=0)


def test_dc_mean_quantisation_beats_plain_and_q4_0():
    rng = np.random.default_rng(21)
    n_tok = 96
    mean = np.zeros(w.D)
    mean[::4] = 3.0
    keys = mean + rng.normal(scale=0.7, size=(n_tok, w.D))
    q = rng.normal(scale=0.5, size=w.D)
    sink = 0.25

    exact = w.attention_distribution(q, keys, sink)
    mu = w.per_head_mean(keys)

    plain_keys = np.stack(
        [w.wht_kv4_decode(w.wht_kv4_encode(k, head=0), head=0) for k in keys]
    )
    kl_plain = w.kl_categorical(exact, w.attention_distribution(q, plain_keys, sink))

    q4_keys = np.stack(
        [w.q4_0_reference_decode(w.q4_0_reference_encode(k)) for k in keys]
    )
    kl_q4 = w.kl_categorical(exact, w.attention_distribution(q, q4_keys, sink))

    dc_keys = np.stack(
        [w.wht_kv4_decode(w.wht_kv4_encode(k - mu, head=0), head=0) for k in keys]
    )
    kl_dc = w.kl_categorical(
        exact, w.attention_distribution(q, dc_keys, w.fold_sink_logit(q, mu, sink))
    )

    assert kl_dc < kl_plain, (kl_dc, kl_plain)
    assert kl_dc < 0.5 * kl_plain, (kl_dc, kl_plain)
    assert kl_dc < kl_q4, (kl_dc, kl_q4)
    assert kl_dc < 0.02, kl_dc


# ---------------------------------------------------------------------------
# tiered SWA byte accounting
# ---------------------------------------------------------------------------
def test_tiered_swa_byte_math():
    assert w.global_pass_bytes() == w.GLOBAL_KV_BYTES == 8_448
    assert w.GLOBAL_KV_BYTES / w.KIB == 8.25
    assert w.SWA_WINDOW == w.SWA_INNER + w.SWA_OUTER == 1024
    assert w.tiered_swa_bytes() == w.SWA_PAYLOAD_BYTES == 27_525_120
    assert w.tiered_swa_bytes() / w.MIB == pytest.approx(26.25)
    assert w.fp16_bytes() == w.SWA_FP16_BYTES == 167_772_160
    assert w.fp16_bytes() / w.MIB == 160
    assert w.q4_0_bytes() == 47_185_920  # 45 MiB raw block-32 reference
    assert w.SWA_Q4_0_PADDED_BYTES / w.MIB == 188


# ---------------------------------------------------------------------------
# WHT-2bit page scanner
# ---------------------------------------------------------------------------
def _random_sketches(rng, n_pages, page_tokens):
    sketches = np.empty(
        (n_pages, w.H_KV, page_tokens, w.BYTES_WHT_K2V2), dtype=np.uint8
    )
    for p in range(n_pages):
        for h in range(w.H_KV):
            for t in range(page_tokens):
                sketches[p, h, t] = np.frombuffer(
                    w.wht_k2v2_encode(rng.normal(scale=0.05, size=w.D), head=h),
                    dtype=np.uint8,
                )
    return sketches


def _inject_needle(sketches, q, page):
    for h in range(w.H_KV):
        vec = q[h * w.GQA]
        blob = np.frombuffer(w.wht_k2v2_encode(vec, head=h), dtype=np.uint8)
        sketches[page, h, :, :] = blob
    return sketches


@pytest.mark.parametrize("depth", [0.1, 0.5, 0.9])
def test_wht_2bit_scanner_recalls_needle_page(depth):
    rng = np.random.default_rng(31)
    n_pages, page_tokens = 48, 32
    q = rng.normal(size=(w.H_Q, w.D))
    sketches = _random_sketches(rng, n_pages, page_tokens)
    needle = int(n_pages * depth)
    _inject_needle(sketches, q, needle)

    scores = w.page_scores(sketches, q)
    assert w.needle_rank(scores, needle) == 1

    selected = w.select_pages(
        scores, n_pages, pinned_anchors=(0, 1), newest_pages=4, top_k=8
    )
    assert needle in selected


def test_needle_ranks_helper_matches_explicit_rank():
    scores = np.array([0.1, 0.9, 0.4, 0.7, 0.2])
    ranks = w.needle_ranks(scores)
    assert ranks["0.1"] == w.needle_rank(scores, 0)
    assert ranks["0.5"] == w.needle_rank(scores, 2)
    assert ranks["0.9"] == w.needle_rank(scores, 4)


def test_select_pages_has_no_duplicates_and_respects_newest():
    scores = np.array([5.0, 1.0, 4.0, 3.0, 2.0])
    chosen = w.select_pages(scores, 5, pinned_anchors=(0,), newest_pages=2, top_k=3)
    assert chosen == [0, 3, 4, 2, 1]
    assert len(chosen) == len(set(chosen))
