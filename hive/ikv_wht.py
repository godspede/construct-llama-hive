# SPDX-License-Identifier: Apache-2.0
"""WHT-KV4 / WHT-K2V2 KV codecs, sink folding, tiered SWA and page scanner.

This module is the CPU reference for the CUDA implementation in
``src/ikv_wht``.  It pins the numbers used by the tests:

* a 128-point, 7-stage, normalised Walsh-Hadamard transform with deterministic
  per-head Rademacher signs (exact self-inverse),
* the unit-Gaussian Lloyd-Max 4-bit and 2-bit codebooks,
* per-head ``DC_mean`` subtraction with attention-sink folding,
* the tiered SWA ring byte accounting, and
* the WHT-2bit page sketch used by the Quest-style top-k scanner.

Everything is deterministic: the Rademacher signs come from SplitMix64 seeded
by the head index, so the C++ and Python sides agree bit for bit.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

D = 128
H_KV = 8
H_Q = 24
GQA = H_Q // H_KV  # three query heads share one KV head

_MASK64 = (1 << 64) - 1
_SQRT_D = math.sqrt(float(D))

# Unit-Gaussian Lloyd-Max levels.  The 4-bit book is symmetric with 16 levels.
LLOYD_MAX_4BIT = np.array(
    [
        -2.7326,
        -2.0690,
        -1.6180,
        -1.2562,
        -0.9424,
        -0.6568,
        -0.3881,
        -0.1284,
        0.1284,
        0.3881,
        0.6568,
        0.9424,
        1.2562,
        1.6180,
        2.0690,
        2.7326,
    ],
    dtype=np.float64,
)
LLOYD_MAX_2BIT = np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float64)

BYTES_WHT_KV4 = 66  # 2 B FP16 RMS scale + 64 B nibbles (128 x 4 bit)
BYTES_WHT_K2V2 = 34  # 2 B FP16 RMS scale + 32 B crumbs  (128 x 2 bit)
BYTES_Q4_0 = 72  # four block-32 uniform groups: 4 x (2 B scale + 16 B nibbles)

GLOBAL_PASSES = 8
GLOBAL_KV_BYTES = 8_448  # 8.25 KiB/token: 8 passes x 8 KV heads x K+V x 66 B

# Global-NoPE (full attention) layers.  Every other layer is a local W=1024
# sliding-window layer; WHT-KV4 / DC_mean are valid only on these layers.
GLOBAL_LAYERS = (5, 11, 17, 23)
GLOBAL_SLOT_IDS = (5, 11, 17, 23, 29, 35, 41, 47)

# Initial sink tokens stay exact FP16 anchors and are excluded from mu_h.
ANCHOR_TOKENS = 4

# One content-hashed warm-pool page: 64 tokens x 8 passes x 8 KV heads x K+V.
WHT_PAGE_TOKENS = 64
WHT_PAGE_BYTES = 540_672  # 132 x 4096

SWA_WINDOW = 1024
SWA_INNER = 256
SWA_OUTER = 768
SWA_PASSES = 40
SWA_PAYLOAD_BYTES = 27_525_120  # 26.25 MiB
SWA_FP16_BYTES = 167_772_160  # 160 MiB
SWA_Q4_0_PADDED_BYTES = 197_132_288  # 188 MiB, the padded reference named by the brief

KIB = 1024
MIB = 1024 * 1024


# ---------------------------------------------------------------------------
# deterministic per-head Rademacher signs
# ---------------------------------------------------------------------------
def _splitmix64(x: int) -> tuple[int, int]:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z ^= z >> 31
    return x, z & _MASK64


def rademacher_signs(head: int) -> np.ndarray:
    """Return the 128 deterministic {-1, +1} signs for one KV head."""
    if head < 0:
        raise ValueError("head must be non-negative")
    state = (0xE560_0000_0000_0000 + head * 0x9E3779B97F4A7C15) & _MASK64
    out = np.empty(D, dtype=np.float64)
    for i in range(D):
        state, z = _splitmix64(state)
        out[i] = 1.0 if (z >> 63) else -1.0
    return out


# ---------------------------------------------------------------------------
# fast Walsh-Hadamard transform
# ---------------------------------------------------------------------------
def fwht128(x: np.ndarray) -> np.ndarray:
    """Unnormalised in-order FWHT over the last axis (length 128)."""
    a = np.asarray(x, dtype=np.float64)
    if a.shape[-1] != D:
        raise ValueError("last dimension must be 128")
    shape = a.shape
    a = np.ascontiguousarray(a).reshape(-1, D)
    h = 1
    while h < D:
        a = a.reshape(-1, D // (2 * h), 2, h)
        lo = a[:, :, 0, :].copy()
        hi = a[:, :, 1, :].copy()
        a[:, :, 0, :] = lo + hi
        a[:, :, 1, :] = lo - hi
        a = a.reshape(-1, D)
        h *= 2
    return a.reshape(shape)


def wht128(
    x: np.ndarray, head: int | None = None, signs: np.ndarray | None = None
) -> np.ndarray:
    """Normalised signed WHT: ``s * FWHT(s * x) / sqrt(128)``.

    The transform is exactly self-inverse, so ``wht128(wht128(x)) == x``.
    """
    if signs is None:
        if head is None:
            raise ValueError("either head or signs is required")
        signs = rademacher_signs(head)
    s = np.asarray(signs, dtype=np.float64)
    if s.shape[-1] != D:
        raise ValueError("signs must have length 128")
    return s * fwht128(s * np.asarray(x, dtype=np.float64)) / _SQRT_D


# ---------------------------------------------------------------------------
# Lloyd-Max scalar quantisation
# ---------------------------------------------------------------------------
def nearest_levels(values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    d = np.abs(v[..., None] - levels)
    return np.argmin(d, axis=-1).astype(np.uint8)


def _quant_scale(values: np.ndarray) -> float:
    """RMS of the values; 1.0 for a near-zero vector so the divide stays finite."""
    v = np.asarray(values, dtype=np.float64)
    r = float(np.sqrt(np.mean(v * v)))
    return r if r > 1e-12 else 1.0


def _half_bytes(value: float) -> bytes:
    return np.asarray([value], dtype="<f2").tobytes()


def _half_value(blob: bytes) -> float:
    return float(np.frombuffer(blob, dtype="<f2", count=1)[0])


def _pack_codes(codes: np.ndarray, bits: int) -> bytes:
    c = np.asarray(codes, dtype=np.uint8)
    if bits == 4:
        out = np.zeros(D // 2, dtype=np.uint8)
        for i in range(D):
            out[i // 2] |= np.uint8((int(c[i]) & 0xF) << (4 * (i % 2)))
        return out.tobytes()
    if bits == 2:
        out = np.zeros(D // 4, dtype=np.uint8)
        for i in range(D):
            out[i // 4] |= np.uint8((int(c[i]) & 0x3) << (2 * (i % 4)))
        return out.tobytes()
    raise ValueError("bits must be 2 or 4")


def _unpack_codes(blob: bytes, bits: int) -> np.ndarray:
    raw = np.frombuffer(blob, dtype=np.uint8)
    if bits == 4:
        if raw.size != D // 2:
            raise ValueError("4-bit payload must be 64 bytes")
        out = np.empty(D, dtype=np.uint8)
        for i in range(D):
            out[i] = (int(raw[i // 2]) >> (4 * (i % 2))) & 0xF
        return out
    if bits == 2:
        if raw.size != D // 4:
            raise ValueError("2-bit payload must be 32 bytes")
        out = np.empty(D, dtype=np.uint8)
        for i in range(D):
            out[i] = (int(raw[i // 4]) >> (2 * (i % 4))) & 0x3
        return out
    raise ValueError("bits must be 2 or 4")


def _encode(
    vec: np.ndarray,
    head: int | None,
    signs: np.ndarray | None,
    levels: np.ndarray,
    bits: int,
) -> bytes:
    y = wht128(np.asarray(vec, dtype=np.float64), head=head, signs=signs)
    scale = _quant_scale(y)
    codes = nearest_levels(y / scale, levels)
    return _half_bytes(scale) + _pack_codes(codes, bits)


def _decode(
    blob: bytes,
    head: int | None,
    signs: np.ndarray | None,
    levels: np.ndarray,
    bits: int,
) -> np.ndarray:
    expected = BYTES_WHT_KV4 if bits == 4 else BYTES_WHT_K2V2
    if len(blob) != expected:
        raise ValueError(f"payload must be {expected} bytes")
    scale = _half_value(blob[:2])
    codes = _unpack_codes(blob[2:], bits)
    return wht128(levels[codes] * scale, head=head, signs=signs)


def wht_kv4_encode(
    vec: np.ndarray, head: int | None = None, signs: np.ndarray | None = None
) -> bytes:
    return _encode(vec, head, signs, LLOYD_MAX_4BIT, 4)


def wht_kv4_decode(
    blob: bytes, head: int | None = None, signs: np.ndarray | None = None
) -> np.ndarray:
    return _decode(blob, head, signs, LLOYD_MAX_4BIT, 4)


def wht_k2v2_encode(
    vec: np.ndarray, head: int | None = None, signs: np.ndarray | None = None
) -> bytes:
    return _encode(vec, head, signs, LLOYD_MAX_2BIT, 2)


def wht_k2v2_decode(
    blob: bytes, head: int | None = None, signs: np.ndarray | None = None
) -> np.ndarray:
    return _decode(blob, head, signs, LLOYD_MAX_2BIT, 2)


def q4_0_reference_encode(vec: np.ndarray) -> bytes:
    """Block-32 signed 4-bit uniform reference (72 B per 128-vector)."""
    x = np.asarray(vec, dtype=np.float64)
    if x.shape[-1] != D:
        raise ValueError("last dimension must be 128")
    out = bytearray()
    for b in range(D // 32):
        block = x[..., b * 32 : (b + 1) * 32]
        amax = float(np.max(np.abs(block)))
        scale = amax / 7.0 if amax > 1e-12 else 1.0
        codes = np.clip(np.rint(block / scale), -8, 7).astype(np.int8) & 0xF
        out += _half_bytes(scale)
        for i in range(0, 32, 2):
            out.append((int(codes[i]) & 0xF) | ((int(codes[i + 1]) & 0xF) << 4))
    return bytes(out)


def q4_0_reference_decode(blob: bytes) -> np.ndarray:
    if len(blob) != BYTES_Q4_0:
        raise ValueError("Q4_0 payload must be 72 bytes")
    out = np.empty(D, dtype=np.float64)
    off = 0
    for b in range(4):
        scale = _half_value(blob[off : off + 2])
        off += 2
        for i in range(16):
            byte = int(blob[off + i])
            lo = byte & 0xF
            hi = (byte >> 4) & 0xF
            for j, code in enumerate((lo, hi)):
                signed = code - 16 if code >= 8 else code
                out[b * 32 + 2 * i + j] = signed * scale
        off += 16
    return out


# ---------------------------------------------------------------------------
# per-head DC mean and attention sink folding
# ---------------------------------------------------------------------------
def is_global_layer(il: int) -> bool:
    return int(il) in GLOBAL_SLOT_IDS


def per_head_mean(keys: np.ndarray) -> np.ndarray:
    """Mean over the token axis of ``keys`` shaped [..., T, D]."""
    return np.asarray(keys, dtype=np.float64).mean(axis=-2)


def per_head_mean_anchored(keys: np.ndarray, anchor: int = ANCHOR_TOKENS) -> np.ndarray:
    """Mean over the steady-state tokens only, skipping the first ``anchor``.

    ``keys`` is [..., T, D].  When T <= anchor the result is all zeros so a
    caller can still fold a deterministic (zero) mean.
    """
    k = np.asarray(keys, dtype=np.float64)
    n = k.shape[-2]
    a = min(max(int(anchor), 0), n)
    if n - a <= 0:
        return np.zeros(k.shape[:-2] + (k.shape[-1],), dtype=np.float64)
    return k[..., a:, :].mean(axis=-2)


def fold_sink_logit(q: np.ndarray, mu: np.ndarray, sink: float) -> float:
    """Move ``q . mu / sqrt(128)`` from the key logits to the sink logit."""
    qv = np.asarray(q, dtype=np.float64)
    mv = np.asarray(mu, dtype=np.float64)
    return float(sink - float(qv @ mv) / _SQRT_D)


def attention_logits(q: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Key logits ``K q / sqrt(128)`` for keys [T, D] and query [D]."""
    return (
        np.asarray(keys, dtype=np.float64) @ np.asarray(q, dtype=np.float64) / _SQRT_D
    )


def attention_distribution(
    q: np.ndarray, keys: np.ndarray, sink: float = 0.0
) -> np.ndarray:
    """Softmax over the T key logits plus one virtual sink with value 0."""
    s = attention_logits(q, keys)
    z = np.concatenate([s, np.asarray([sink], dtype=np.float64)])
    z = z - np.max(z)
    w = np.exp(z)
    return w / np.sum(w)


def attention_output(
    q: np.ndarray, keys: np.ndarray, values: np.ndarray, sink: float = 0.0
) -> np.ndarray:
    w = attention_distribution(q, keys, sink)
    return w[:-1] @ np.asarray(values, dtype=np.float64)


def kl_categorical(p: np.ndarray, q: np.ndarray, eps: float = 1e-30) -> float:
    pv = np.clip(np.asarray(p, dtype=np.float64), eps, None)
    qv = np.clip(np.asarray(q, dtype=np.float64), eps, None)
    return float(np.sum(pv * (np.log(pv) - np.log(qv))))


# ---------------------------------------------------------------------------
# tiered SWA accounting
# ---------------------------------------------------------------------------
def tiered_swa_bytes(
    inner_tokens: int = SWA_INNER,
    outer_tokens: int = SWA_OUTER,
    n_kv: int = H_KV,
    passes: int = SWA_PASSES,
    include_v: bool = True,
) -> int:
    """Raw payload of the tiered ring: 4-bit inner + 2-bit outer."""
    per_head = inner_tokens * BYTES_WHT_KV4 + outer_tokens * BYTES_WHT_K2V2
    streams = 2 if include_v else 1
    return per_head * n_kv * passes * streams


def global_pass_bytes(
    n_passes: int = GLOBAL_PASSES,
    n_kv: int = H_KV,
    include_v: bool = True,
) -> int:
    """WHT-KV4 payload of one token across the global attention passes."""
    return BYTES_WHT_KV4 * n_kv * n_passes * (2 if include_v else 1)


def fp16_bytes(
    tokens: int = SWA_WINDOW, n_kv: int = H_KV, passes: int = SWA_PASSES
) -> int:
    return tokens * D * 2 * n_kv * passes * 2


def q4_0_bytes(
    tokens: int = SWA_WINDOW, n_kv: int = H_KV, passes: int = SWA_PASSES
) -> int:
    return tokens * BYTES_Q4_0 * n_kv * passes * 2


# ---------------------------------------------------------------------------
# one deduplicated WHT-KV4 warm-pool page
# ---------------------------------------------------------------------------
PAGE_PAYLOADS = GLOBAL_PASSES * H_KV * 2 * WHT_PAGE_TOKENS  # 8192 x 66 B


def encode_page(vectors: np.ndarray) -> bytes:
    """Encode one 64-token WHT-KV4 page.

    ``vectors`` has shape ``[GLOBAL_PASSES, H_KV, 2, WHT_PAGE_TOKENS, D]`` where
    the third axis is K then V.  The result is exactly ``WHT_PAGE_BYTES`` bytes:
    ``PAGE_PAYLOADS`` concatenated 66-byte WHT-KV4 payloads (8,448 B/token).
    """
    x = np.asarray(vectors, dtype=np.float64)
    expected = (GLOBAL_PASSES, H_KV, 2, WHT_PAGE_TOKENS, D)
    if x.shape != expected:
        raise ValueError(f"page vectors must be {expected}")
    out = bytearray(WHT_PAGE_BYTES)
    off = 0
    for p in range(GLOBAL_PASSES):
        for h in range(H_KV):
            signs = rademacher_signs(h)
            for s in range(2):
                block = x[p, h, s]
                y = wht128(block, signs=signs)
                rms = np.sqrt(np.mean(y * y, axis=-1))
                rms = np.where(rms > 1e-12, rms, 1.0)
                codes = nearest_levels(y / rms[:, None], LLOYD_MAX_4BIT)
                packed = _pack_codes_batch(codes)
                for t in range(WHT_PAGE_TOKENS):
                    out[off : off + 2] = _half_bytes(float(rms[t]))
                    out[off + 2 : off + 66] = packed[t].tobytes()
                    off += BYTES_WHT_KV4
    if off != WHT_PAGE_BYTES:
        raise AssertionError("page byte accounting drifted")
    return bytes(out)


def decode_page(blob: bytes) -> np.ndarray:
    """Inverse of :func:`encode_page`; shape ``[8, 8, 2, 64, 128]`` float64."""
    if len(blob) != WHT_PAGE_BYTES:
        raise ValueError(f"page payload must be {WHT_PAGE_BYTES} bytes")
    out = np.empty((GLOBAL_PASSES, H_KV, 2, WHT_PAGE_TOKENS, D), dtype=np.float64)
    off = 0
    for p in range(GLOBAL_PASSES):
        for h in range(H_KV):
            signs = rademacher_signs(h)
            for s in range(2):
                scales = np.empty(WHT_PAGE_TOKENS, dtype=np.float64)
                codes = np.empty((WHT_PAGE_TOKENS, D), dtype=np.uint8)
                for t in range(WHT_PAGE_TOKENS):
                    scales[t] = _half_value(blob[off : off + 2])
                    codes[t] = _unpack_codes(blob[off + 2 : off + BYTES_WHT_KV4], 4)
                    off += BYTES_WHT_KV4
                quant = LLOYD_MAX_4BIT[codes] * scales[:, None]
                out[p, h, s] = wht128(quant, signs=signs)
    return out


def _pack_codes_batch(codes: np.ndarray) -> np.ndarray:
    """Pack [T, 128] 4-bit codes into [T, 64] bytes (even index low nibble)."""
    c = np.asarray(codes, dtype=np.uint8)
    if c.shape[-1] != D:
        raise ValueError("last dimension must be 128")
    packed = np.zeros(c.shape[:-1] + (D // 2,), dtype=np.uint8)
    packed[..., :] = (c[..., 0::2] & 0xF) | ((c[..., 1::2] & 0xF) << 4)
    return packed


# ---------------------------------------------------------------------------
# WHT-2bit page sketches and the Quest-style top-k pager
# ---------------------------------------------------------------------------
def rotate_query(q: np.ndarray) -> np.ndarray:
    """Rotate each query head into its KV head's WHT-2bit sketch basis."""
    qv = np.asarray(q, dtype=np.float64)
    if qv.shape != (H_Q, D):
        raise ValueError("q must be [24, 128]")
    out = np.empty_like(qv)
    for h in range(H_KV):
        signs = rademacher_signs(h)
        for j in range(h * GQA, (h + 1) * GQA):
            out[j] = wht128(qv[j], signs=signs)
    return out


def _dequant_codes(blob: bytes, bits: int, levels: np.ndarray) -> np.ndarray:
    scale = _half_value(blob[:2])
    return levels[_unpack_codes(blob[2:], bits)] * scale


def page_scores(sketches: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Score pages against ``Q[H_Q, D]``.

    ``sketches`` is uint8 [n_pages, H_KV, page_tokens, 34].  For each KV head
    the three query heads of its GQA group are summed per token; the maximum
    over the page's tokens is kept, and the page score is the maximum over the
    eight KV heads.  Queries are first rotated into the sketch basis, exactly
    as ``ikv_wht_scan_pages_cuda`` expects.
    """
    s = np.asarray(sketches, dtype=np.uint8)
    if s.ndim != 4 or s.shape[1] != H_KV or s.shape[3] != BYTES_WHT_K2V2:
        raise ValueError("sketches must be [n_pages, 8, page_tokens, 34]")
    qr = rotate_query(q)
    n_pages, _, page_tokens, _ = s.shape
    out = np.empty(n_pages, dtype=np.float64)
    for p in range(n_pages):
        best_head = -np.inf
        for h in range(H_KV):
            best_token = -np.inf
            group = qr[h * GQA : (h + 1) * GQA]
            for t in range(page_tokens):
                codes = _dequant_codes(s[p, h, t].tobytes(), 2, LLOYD_MAX_2BIT)
                score = float(np.sum(group @ codes))
                if score > best_token:
                    best_token = score
            if best_token > best_head:
                best_head = best_token
        out[p] = best_head
    return out


def select_pages(
    scores: np.ndarray,
    n_pages: int,
    pinned_anchors: Sequence[int] = (0, 1),
    newest_pages: int = 16,
    top_k: int = 8,
) -> list[int]:
    """Pinned anchors + newest pages + top-k far pages (no duplicates)."""
    pinned = [p for p in pinned_anchors if 0 <= p < n_pages]
    newest = list(range(max(0, n_pages - newest_pages), n_pages))
    taken = set(pinned) | set(newest)
    far = [p for p in np.argsort(-np.asarray(scores)) if int(p) not in taken]
    chosen = pinned + newest + [int(p) for p in far[:top_k]]
    seen: set[int] = set()
    out: list[int] = []
    for p in chosen:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def needle_rank(scores: np.ndarray, needle_page: int) -> int:
    """1-based rank of ``needle_page`` in descending page score order."""
    order = np.argsort(-np.asarray(scores))
    pos = int(np.where(order == needle_page)[0][0])
    return pos + 1


def needle_ranks(
    scores: np.ndarray, depths: Iterable[float] = (0.1, 0.5, 0.9)
) -> dict[str, int]:
    n = len(scores)
    return {f"{d:.1f}": needle_rank(scores, int(n * d)) for d in depths}
