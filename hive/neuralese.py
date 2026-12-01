# SPDX-License-Identifier: Apache-2.0
"""M5 continuous <latent_post> neuralese helpers.

The module holds the CPU-side halves of the two-stage design:

* stage 1: a frozen closed-form ridge projector from the sender's
  ``loopvec_p2`` rows to the receiver's Layer-0 ``embd`` rows;
* stage 2: a small residual bottleneck MLP trained with torch plus a paired
  GGUF LoRA adapter exporter;
* deterministic fact instances, dataset assembly, and the M5 summary gates.

Nothing here starts GPU inference.  ``train_projector`` uses CUDA when asked
and available, and the unit checks force ``device="cpu"``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - torch is present in the proof venv
    torch = None
    nn = None

D_MODEL = 2304
K_LATENT = 4
CODES = ("K1", "K2", "K3", "K4")
REGIONS = ("north", "south", "east", "west")
SEVERITIES = ("low", "medium", "high", "critical")
ACTIONS = ("observe", "escalate", "quarantine", "isolate")

CODE_WORDS: dict[str, str] = {"K1": "alpha", "K2": "beta", "K3": "gamma", "K4": "delta"}
ACTION_WORDS: dict[str, str] = {
    "observe": "hold",
    "escalate": "alert",
    "quarantine": "lock",
    "isolate": "drop",
}

SCHEMA = "m5_neuralese/v1"
LIMITS: dict[str, Any] = {
    "min_sender_step_reduction_ratio": 4.0,
    "max_stage2_accuracy_gap": 0.02,
    "min_stage2_receiver_accuracy": 0.90,
    "max_peak_vram_mib": 22323,
}


@dataclass(frozen=True)
class Fact:
    code: str
    region: str
    severity: str
    checksum: int
    action: str = "observe"

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "region": self.region,
            "severity": self.severity,
            "checksum": self.checksum,
            "action": self.action,
        }


def make_fact(index: int, seed: int = 0) -> Fact:
    h = (int(index) * 73 + int(seed) * 37) & 0xFFFFFFFF
    code = CODES[h % len(CODES)]
    region = REGIONS[(h // 4) % len(REGIONS)]
    severity = SEVERITIES[(h // 16) % len(SEVERITIES)]
    action = ACTIONS[(h // 64) % len(ACTIONS)]
    checksum = (
        (index + 1) * 31
        + sum(code.encode("ascii")) * 73
        + sum(region.encode("ascii")) * 101
        + sum(severity.encode("ascii")) * 17
        + sum(action.encode("ascii")) * 13
    ) % 10000
    return Fact(
        code=code, region=region, severity=severity, checksum=checksum, action=action
    )


def compact_fact_text(fact: Fact) -> str:
    return f"code={fact.code} region={fact.region} severity={fact.severity} checksum={fact.checksum:04d}"


def make_instance(index: int, seed: int = 0) -> dict[str, Any]:
    fact = make_fact(index, seed)
    expected = f"{fact.region} {fact.severity} {fact.code} {fact.action}"
    target_text = (
        f" {fact.region} {fact.severity} "
        f"{CODE_WORDS[fact.code]} {ACTION_WORDS[fact.action]}"
    )
    sender_prompt = (
        "Encode the four incident fields into target words "
        "(K1=alpha, K2=beta, K3=gamma, K4=delta; "
        "observe=hold, escalate=alert, quarantine=lock, isolate=drop):\n"
        "Incident: region=north | severity=low | code=K1 | action=observe\n"
        "Query: region north\n"
        "Query: region severity low\n"
        "Query: region severity code alpha\n"
        "Query: region severity code action hold\n"
        "Incident: region=south | severity=high | code=K3 | action=quarantine\n"
        "Query: region south\n"
        "Query: region severity high\n"
        "Query: region severity code gamma\n"
        "Query: region severity code action lock\n"
        "Incident: region=east | severity=medium | code=K2 | action=escalate\n"
        "Query: region east\n"
        "Query: region severity medium\n"
        "Query: region severity code beta\n"
        "Query: region severity code action alert\n"
        "Incident: region=west | severity=critical | code=K4 | action=isolate\n"
        "Query: region west\n"
        "Query: region severity critical\n"
        "Query: region severity code delta\n"
        "Query: region severity code action drop\n"
        f"Incident: region={fact.region} | severity={fact.severity} | code={fact.code} | action={fact.action}\n"
        "Query:"
    )
    english_sender_prompt = (
        "Write a single-line operational dispatch bulletin stating the sector region, "
        "severity level, protocol code, and required crew action.\n"
        "Record: region=north severity=low code=K1 action=observe\n"
        "Dispatch: Field station bulletin confirms north sector incident at low severity "
        "level under protocol K1 requiring immediate observe posture from the duty crew.\n"
        "Record: region=south severity=high code=K3 action=quarantine\n"
        "Dispatch: Field station bulletin confirms south sector incident at high severity "
        "level under protocol K3 requiring immediate quarantine posture from the duty crew.\n"
        "Record: region=west severity=critical code=K4 action=isolate\n"
        "Dispatch: Field station bulletin confirms west sector incident at critical severity "
        "level under protocol K4 requiring immediate isolate posture from the duty crew.\n"
        f"Record: region={fact.region} severity={fact.severity} code={fact.code} action={fact.action}\n"
        "Dispatch:"
    )
    english_receiver_prefix = (
        "Extract the four incident fields from the dispatch as: <region> <severity> <code> <action>\n"
        "Dispatch: Field station bulletin confirms north sector incident at low severity "
        "level under protocol K1 requiring immediate observe posture from the duty crew.\n"
        "Answer: north low K1 observe\n"
        "Dispatch: Field station bulletin confirms south sector incident at high severity "
        "level under protocol K3 requiring immediate quarantine posture from the duty crew.\n"
        "Answer: south high K3 quarantine\n"
        "Dispatch: Field station bulletin confirms east sector incident at medium severity "
        "level under protocol K2 requiring immediate escalate posture from the duty crew.\n"
        "Answer: east medium K2 escalate\n"
        "Dispatch: Field station bulletin confirms west sector incident at critical severity "
        "level under protocol K4 requiring immediate isolate posture from the duty crew.\n"
        "Answer: west critical K4 isolate\n"
        "Dispatch: "
    )
    inject_prefix = (
        "Translate the 4 independent words inside <latent_post> into: <region> <severity> <code> <action>\n"
        "Code table: alpha=K1, beta=K2, gamma=K3, delta=K4\n"
        "Action table: hold=observe, alert=escalate, lock=quarantine, drop=isolate\n"
        "<latent_post> north low alpha hold</latent_post>\n"
        "Answer: north low K1 observe\n"
        "<latent_post> east medium alpha lock</latent_post>\n"
        "Answer: east medium K1 quarantine\n"
        "<latent_post> west low beta drop</latent_post>\n"
        "Answer: west low K2 isolate\n"
        "<latent_post> south medium beta alert</latent_post>\n"
        "Answer: south medium K2 escalate\n"
        "<latent_post> north critical gamma hold</latent_post>\n"
        "Answer: north critical K3 observe\n"
        "<latent_post> east high gamma lock</latent_post>\n"
        "Answer: east high K3 quarantine\n"
        "<latent_post> south high delta alert</latent_post>\n"
        "Answer: south high K4 escalate\n"
        "<latent_post> west critical delta drop</latent_post>\n"
        "Answer: west critical K4 isolate\n"
        "<latent_post>"
    )
    question = "Return the incident fields as <region> <severity> <code> <action>."
    return {
        "id": f"inst-{index:04d}",
        "facts": fact.as_dict(),
        "sender_prompt": sender_prompt,
        "english_sender_prompt": english_sender_prompt,
        "english_receiver_prefix": english_receiver_prefix,
        "english_receiver_suffix": "\nAnswer:",
        "inject_prefix": inject_prefix,
        "inject_suffix": "</latent_post>\nAnswer:",
        "target_text": target_text,
        "question": question,
        "expected": expected,
    }


def make_instances(n: int, seed: int = 0, start: int = 0) -> list[dict[str, Any]]:
    return [make_instance(start + i, seed) for i in range(int(n))]


def split_instances(
    instances: Sequence[dict[str, Any]], n_test: int = 24, seed: int = 0
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    items = list(instances)
    if not 0 < int(n_test) < len(items):
        raise ValueError(f"n_test={n_test} must be between 1 and {len(items) - 1}")
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    test_idx = set(order[: int(n_test)])
    train = [items[i] for i in range(len(items)) if i not in test_idx]
    test = [items[i] for i in range(len(items)) if i in test_idx]
    train_ids = {x["id"] for x in train}
    test_ids = {x["id"] for x in test}
    if train_ids & test_ids:
        raise AssertionError("train/test overlap")
    return train, test


def encode_b64(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr, dtype="<f4")
    return base64.b64encode(a.tobytes()).decode("ascii")


def decode_b64(text: str, shape: Sequence[int]) -> np.ndarray:
    raw = base64.b64decode(text)
    arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    return arr.reshape(tuple(int(x) for x in shape))


def align_target(target: np.ndarray, k: int = K_LATENT) -> np.ndarray:
    t = np.asarray(target, dtype=np.float32)
    if t.ndim != 2:
        raise ValueError("target must be [n_tokens, n_embd]")
    if t.shape[0] == k:
        return t
    if t.shape[0] > k:
        return t[:k]
    if t.shape[0] == 0:
        raise ValueError("target has no rows")
    pad = np.repeat(t[-1:], k - t.shape[0], axis=0)
    return np.concatenate([t, pad], axis=0)


def ridge_digest(arrays: Iterable[np.ndarray]) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype="<f4").tobytes())
    return h.hexdigest()[:16]


class RidgeProjector:
    """Frozen centered dual-form ridge map X [N,D] -> Y [N,D] without a D x D matrix."""

    def __init__(self, lam: float = 1e-3) -> None:
        self.lam = float(lam)
        self.x_train_: np.ndarray | None = None
        self.alpha_: np.ndarray | None = None
        self.x_mean_: np.ndarray | None = None
        self.y_mean_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> RidgeProjector:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError("ridge needs matching 2-D X and Y")
        x_mean = x.mean(axis=0, keepdims=True)
        y_mean = y.mean(axis=0, keepdims=True)
        xc = x - x_mean
        yc = y - y_mean
        gram = xc @ xc.T
        mean_diag = float(np.trace(gram)) / max(1, gram.shape[0])
        eff_lam = self.lam * max(1.0, mean_diag)
        gram.flat[:: gram.shape[0] + 1] += eff_lam
        alpha = np.linalg.solve(gram, yc)
        self.x_train_ = xc.astype(np.float32)
        self.alpha_ = alpha.astype(np.float32)
        self.x_mean_ = x_mean.astype(np.float32)
        self.y_mean_ = y_mean.astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.x_train_ is None or self.alpha_ is None:
            raise RuntimeError("RidgeProjector is not fitted")
        x = np.asarray(x, dtype=np.float32)
        out = ((x - self.x_mean_) @ self.x_train_.T) @ self.alpha_
        return out + self.y_mean_

    def save(self, path: str | Path) -> None:
        if self.x_train_ is None or self.alpha_ is None:
            raise RuntimeError("RidgeProjector is not fitted")
        np.savez_compressed(
            path,
            x_train=self.x_train_,
            alpha=self.alpha_,
            x_mean=self.x_mean_,
            y_mean=self.y_mean_,
            lam=np.float32(self.lam),
        )

    @classmethod
    def load(cls, path: str | Path) -> RidgeProjector:
        with np.load(path) as blob:
            obj = cls(float(blob["lam"]))
            obj.x_train_ = np.asarray(blob["x_train"], dtype=np.float32)
            obj.alpha_ = np.asarray(blob["alpha"], dtype=np.float32)
            obj.x_mean_ = np.asarray(blob["x_mean"], dtype=np.float32)
            obj.y_mean_ = np.asarray(blob["y_mean"], dtype=np.float32)
        return obj


class SlotRidgeProjector:
    """Cross-validated per-slot frozen ridge projector X [N,K,D] -> Y [N,K,D]."""

    def __init__(self, lam: float = 1e-2, folds: int = 5) -> None:
        self.lam = float(lam)
        self.folds = int(folds)
        self.chosen_: list[str] = []
        self.chosen_lam_: list[float] = []
        self.chosen_std_: list[bool] = []
        self.x_scale_: list[np.ndarray] = []
        self.models_: list[RidgeProjector] = []
        self.oof_pred_: np.ndarray | None = None
        self.k_: int = 0
        self.d_: int = 0

    @staticmethod
    def _extract_feature(x: np.ndarray, mode: str) -> np.ndarray:
        if mode.startswith("slot_") and mode.count("_") == 1:
            j = int(mode.split("_")[1])
            return x[:, j, :]
        if mode == "slot_1_2" and x.shape[1] >= 3:
            return np.concatenate([x[:, 1, :], x[:, 2, :]], axis=-1)
        if mode == "slot_2_3" and x.shape[1] >= 4:
            return np.concatenate([x[:, 2, :], x[:, 3, :]], axis=-1)
        return x.reshape(x.shape[0], -1)

    @staticmethod
    def _unique_protos(ys: np.ndarray, max_p: int = 16) -> np.ndarray | None:
        uniq: list[np.ndarray] = [ys[0]]
        for row in ys[1:]:
            dists = [float(np.linalg.norm(row - u)) for u in uniq]
            if min(dists) > 0.05 * float(np.linalg.norm(row) + 1e-6):
                uniq.append(row)
                if len(uniq) > max_p:
                    return None
        return np.stack(uniq, axis=0) if len(uniq) >= 2 else None

    def fit(self, x: np.ndarray, y: np.ndarray) -> SlotRidgeProjector:
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        if x.ndim != 3 or y.ndim != 3 or x.shape != y.shape:
            raise ValueError("SlotRidgeProjector expects matching [N,K,D] arrays")
        n, k, d = x.shape
        self.k_, self.d_ = int(k), int(d)
        modes = [f"slot_{j}" for j in range(k)]
        if k >= 3:
            modes.append("slot_1_2")
        if k >= 4:
            modes.append("slot_2_3")
        modes.append("all")
        cand_lams = sorted({float(self.lam), 1e-3, 1e-2, 5e-2, 1e-1})
        folds = max(2, min(self.folds, n))
        fold_idx = np.arange(n) % folds
        self.chosen_ = []
        self.chosen_lam_ = []
        self.chosen_std_ = []
        self.x_scale_ = []
        self.models_ = []
        oof = np.zeros_like(y, dtype=np.float32)

        for s in range(k):
            ys = y[:, s, :]
            protos = self._unique_protos(ys)
            best_cfg = (f"slot_{s}", float(self.lam), False)
            best_score = (-1.0, float("-inf"))
            best_oof = ys.copy()

            for mode in modes:
                feat = self._extract_feature(x, mode)
                for use_std in (False, True):
                    for lam in cand_lams:
                        oof_s = np.zeros_like(ys, dtype=np.float32)
                        for f in range(folds):
                            val = fold_idx == f
                            trn = ~val
                            if not np.any(val) or not np.any(trn):
                                continue
                            f_tr = feat[trn]
                            f_va = feat[val]
                            if use_std:
                                sc = (
                                    f_tr.std(axis=0, keepdims=True).astype(np.float32)
                                    + 1e-5
                                )
                                f_tr = f_tr / sc
                                f_va = f_va / sc
                            rp = RidgeProjector(lam=lam).fit(f_tr, ys[trn])
                            oof_s[val] = rp.transform(f_va)
                        mse = float(np.mean((oof_s - ys) ** 2))
                        if protos is not None:
                            pd = np.linalg.norm(
                                oof_s[:, None, :] - protos[None, :, :], axis=-1
                            )
                            td = np.linalg.norm(
                                ys[:, None, :] - protos[None, :, :], axis=-1
                            )
                            acc = float(np.mean(pd.argmin(axis=1) == td.argmin(axis=1)))
                        else:
                            acc = 0.0
                        score = (acc, -mse)
                        if score > best_score:
                            best_score = score
                            best_cfg = (mode, lam, use_std)
                            best_oof = oof_s

            b_mode, b_lam, b_std = best_cfg
            feat_full = self._extract_feature(x, b_mode)
            if b_std:
                scale = feat_full.std(axis=0, keepdims=True).astype(np.float32) + 1e-5
                feat_full = feat_full / scale
            else:
                scale = np.ones((1, feat_full.shape[1]), dtype=np.float32)
            self.chosen_.append(b_mode)
            self.chosen_lam_.append(b_lam)
            self.chosen_std_.append(b_std)
            self.x_scale_.append(scale)
            self.models_.append(RidgeProjector(lam=b_lam).fit(feat_full, ys))
            oof[:, s, :] = best_oof

        self.oof_pred_ = oof
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("SlotRidgeProjector is not fitted")
        x = np.asarray(x, dtype=np.float32)
        out = np.zeros((x.shape[0], self.k_, self.d_), dtype=np.float32)
        for s, (mode, scale, rp) in enumerate(
            zip(self.chosen_, self.x_scale_, self.models_)
        ):
            feat = self._extract_feature(x, mode) / scale
            out[:, s, :] = rp.transform(feat)
        return out

    def save(self, path: str | Path) -> None:
        if not self.models_:
            raise RuntimeError("SlotRidgeProjector is not fitted")
        payload: dict[str, Any] = {
            "lam": np.float32(self.lam),
            "k": np.int32(self.k_),
            "d": np.int32(self.d_),
            "chosen": np.asarray(self.chosen_),
            "chosen_lam": np.asarray(self.chosen_lam_, dtype=np.float32),
            "chosen_std": np.asarray(self.chosen_std_, dtype=np.bool_),
        }
        for s, (scale, rp) in enumerate(zip(self.x_scale_, self.models_)):
            payload[f"x_scale_{s}"] = scale
            payload[f"x_train_{s}"] = rp.x_train_
            payload[f"alpha_{s}"] = rp.alpha_
            payload[f"x_mean_{s}"] = rp.x_mean_
            payload[f"y_mean_{s}"] = rp.y_mean_
        np.savez_compressed(path, **payload)


if nn is not None:

    class _SlotCell(nn.Module):
        def __init__(self, d: int, rank: int, hidden: int) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.ones(1))
            self.down = nn.Linear(d, rank, bias=False)
            self.up = nn.Linear(rank, d, bias=False)
            self.inp = nn.Linear(d, hidden)
            self.act = nn.GELU()
            self.out = nn.Linear(hidden, d)
            nn.init.normal_(self.up.weight, mean=0.0, std=1e-3)
            nn.init.normal_(self.out.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.out.bias)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return (
                self.scale * z + self.up(self.down(z)) + self.out(self.act(self.inp(z)))
            )

    class BottleneckProjector(nn.Module):
        def __init__(
            self,
            k: int = K_LATENT,
            d: int = D_MODEL,
            rank: int = 32,
            hidden: int = 128,
            n_proto: int = 16,
        ) -> None:
            super().__init__()
            self.k = int(k)
            self.d = int(d)
            self.dim = self.k * self.d
            self.n_proto = int(n_proto)
            r_slot = max(4, int(rank))
            h_slot = max(16, int(hidden))
            self.cells = nn.ModuleList(
                [_SlotCell(self.d, r_slot, h_slot) for _ in range(self.k)]
            )
            self.proto_keys = nn.Parameter(torch.zeros(self.k, self.n_proto, self.d))
            self.proto_vals = nn.Parameter(torch.zeros(self.k, self.n_proto, self.d))
            self.log_temp = nn.Parameter(torch.tensor(3.2))
            self.proto_gate = nn.Parameter(torch.tensor(0.0))
            self.use_protos = False

        def maybe_init_prototypes(self, y: torch.Tensor) -> None:
            n = int(y.shape[0])
            if n < 16:
                return
            max_distinct = min(self.n_proto, max(2, n // 2))
            slot_banks: list[torch.Tensor] = []
            with torch.no_grad():
                for s in range(self.k):
                    ys = y[:, s, :]
                    distinct: list[torch.Tensor] = [ys[0]]
                    for row in ys[1:]:
                        dists = torch.stack([torch.norm(row - c) for c in distinct])
                        if float(dists.min()) > 0.05 * float(torch.norm(row) + 1e-6):
                            distinct.append(row)
                            if len(distinct) > max_distinct:
                                return
                    while len(distinct) < self.n_proto:
                        distinct.append(distinct[len(distinct) % len(distinct)])
                    slot_banks.append(torch.stack(distinct[: self.n_proto], dim=0))
                for s, bank in enumerate(slot_banks):
                    normed = bank / torch.clamp(
                        torch.norm(bank, dim=-1, keepdim=True), min=1e-6
                    )
                    self.proto_keys[s].copy_(normed)
                    self.proto_vals[s].copy_(bank)
                self.proto_gate.fill_(4.0)
            self.use_protos = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if not self.use_protos:
                slots = [self.cells[s](x[:, s, :]) for s in range(self.k)]
                return torch.stack(slots, dim=1)
            slots = [
                0.92 * x[:, s, :] + 0.08 * self.cells[s](x[:, s, :])
                for s in range(self.k)
            ]
            base = torch.stack(slots, dim=1)
            qn = base / torch.clamp(torch.norm(base, dim=-1, keepdim=True), min=1e-6)
            kn = self.proto_keys / torch.clamp(
                torch.norm(self.proto_keys, dim=-1, keepdim=True), min=1e-6
            )
            temp = torch.clamp(self.log_temp.exp(), 1.0, 50.0)
            sim = torch.einsum("nkd,kmd->nkm", qn, kn) * temp
            attn = torch.softmax(sim, dim=-1)
            snapped = torch.einsum("nkm,kmd->nkd", attn, self.proto_vals)
            g = torch.sigmoid(self.proto_gate)
            return g * snapped + (1.0 - g) * base

else:  # pragma: no cover
    BottleneckProjector = None  # type: ignore[assignment]


def tensor_from_numpy(arr: np.ndarray, device: str = "cpu") -> torch.Tensor:
    if torch is None:
        raise RuntimeError("torch is not available")
    return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float32), device=device)


def train_projector(
    latent: np.ndarray,
    target: np.ndarray,
    epochs: int = 60,
    hidden: int = 128,
    rank: int = 32,
    lr: float = 1e-3,
    device: str = "cpu",
    seed: int = 0,
    batch_size: int = 16,
    log: Any | None = None,
) -> tuple[Any, list[dict[str, float]]]:
    if torch is None or BottleneckProjector is None:
        raise RuntimeError("torch is required to train the projector")
    x = np.asarray(latent, dtype=np.float32)
    y = np.asarray(target, dtype=np.float32)
    if x.shape != y.shape or x.ndim != 3:
        raise ValueError("latent and target must both be [N,K,D]")
    torch.manual_seed(int(seed))
    model = BottleneckProjector(x.shape[1], x.shape[2], rank=rank, hidden=hidden).to(
        device
    )
    xt = tensor_from_numpy(x, device)
    yt = tensor_from_numpy(y, device)
    model.maybe_init_prototypes(yt)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    n = xt.shape[0]
    history: list[dict[str, float]] = []
    for epoch in range(int(epochs)):
        perm = torch.randperm(n, device=device)
        total = 0.0
        for start in range(0, n, max(1, int(batch_size))):
            idx = perm[start : start + max(1, int(batch_size))]
            pred = model(xt[idx])
            loss = torch.mean((pred - yt[idx]) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach().cpu()) * len(idx)
        row = {"epoch": float(epoch + 1), "mse": total / max(1, n)}
        history.append(row)
        if log is not None and (epoch == 0 or epoch + 1 == int(epochs)):
            log(row)
    model.eval()
    return model, history


def projector_predict(
    model: Any, latent: np.ndarray, device: str = "cpu"
) -> np.ndarray:
    if torch is None:
        raise RuntimeError("torch is required")
    with torch.no_grad():
        out = model(tensor_from_numpy(latent, device))
    return out.detach().cpu().numpy().astype(np.float32)


LORA_TARGET_SHAPES: dict[str, tuple[int, int]] = {
    "attn_q": (3072, D_MODEL),
    "attn_v": (1024, D_MODEL),
    "attn_output": (D_MODEL, 3072),
}


def lora_pair(
    name: str, rank: int, seed: int = 0, scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    if name not in LORA_TARGET_SHAPES:
        raise ValueError(f"unknown LoRA target {name!r}")
    out_dim, in_dim = LORA_TARGET_SHAPES[name]
    stable = sum((i + 1) * ord(c) for i, c in enumerate(name))
    rng = np.random.default_rng(int(seed) * 100003 + stable + int(rank) * 101)
    a = rng.normal(
        0.0, 1.0 / math.sqrt(max(1, in_dim)), size=(int(rank), in_dim)
    ).astype(np.float32)
    b = rng.normal(
        0.0, float(scale) / math.sqrt(max(1, out_dim)), size=(out_dim, int(rank))
    ).astype(np.float32)
    return a, b


def build_receiver_lora(
    n_layers: int = 6,
    rank: int = 16,
    seed: int = 0,
    scale: float = 1.0,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for layer in range(int(n_layers)):
        for target in LORA_TARGET_SHAPES:
            name = f"blk.{layer}.{target}.weight"
            pairs[name] = lora_pair(
                target, rank=rank, seed=seed + layer * 97 + len(name), scale=scale
            )
    return pairs


def write_adapter_gguf(
    path: str | Path,
    pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    alpha: float = 16.0,
    arch: str = "inkling2_loop",
) -> Path:
    import gguf

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out), arch)
    writer.add_type("adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", float(alpha))
    for name, (a, b) in sorted(pairs.items()):
        writer.add_tensor(f"{name}.lora_a", np.ascontiguousarray(a, dtype=np.float32))
        writer.add_tensor(f"{name}.lora_b", np.ascontiguousarray(b, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return out


def read_adapter_gguf(path: str | Path) -> dict[str, Any]:
    import gguf

    reader = gguf.GGUFReader(str(path))
    fields: dict[str, Any] = {}
    for key in (
        "general.architecture",
        "general.type",
        "adapter.type",
        "adapter.lora.alpha",
    ):
        field = reader.get_field(key)
        if field is not None:
            fields[key] = field.contents()
    tensors = {t.name: tuple(int(x) for x in t.shape) for t in reader.tensors}
    return {"fields": fields, "tensors": tensors}


def synthetic_dataset(
    instances: Sequence[dict[str, Any]],
    dim: int = 128,
    classes: int = 8,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    k = K_LATENT
    protos = rng.normal(0.0, 1.0, size=(int(classes), k, int(dim))).astype(np.float32)
    mix = rng.normal(0.0, 1.0 / math.sqrt(dim), size=(int(dim), int(dim))).astype(
        np.float32
    )
    latents, targets, labels = [], [], []
    for i, _inst in enumerate(instances):
        cls = i % int(classes)
        target = protos[cls] + rng.normal(0.0, 0.01, size=(k, dim)).astype(np.float32)
        latent = np.einsum("kd,de->ke", target, mix) + rng.normal(
            0.0, 0.005, size=(k, dim)
        ).astype(np.float32)
        latents.append(latent)
        targets.append(target)
        labels.append(cls)
    return {
        "latent": np.stack(latents).astype(np.float32),
        "target": np.stack(targets).astype(np.float32),
        "protos": protos,
        "labels": np.asarray(labels, dtype=np.int32),
    }


def retrieval_accuracy(
    pred: np.ndarray, protos: np.ndarray, labels: np.ndarray
) -> float:
    p = np.asarray(pred, dtype=np.float32)
    pr = np.asarray(protos, dtype=np.float32)
    pn = p / np.maximum(1e-8, np.linalg.norm(p, axis=-1, keepdims=True))
    prn = pr / np.maximum(1e-8, np.linalg.norm(pr, axis=-1, keepdims=True))
    sim = np.einsum("nkd,mkd->nkm", pn, prn).mean(axis=1)
    guess = np.argmax(sim, axis=1)
    return float(np.mean(guess == np.asarray(labels)))


def dataset_arrays(
    train_latent: np.ndarray,
    train_target: np.ndarray,
    test_latent: np.ndarray,
    test_target: np.ndarray,
    train_instances: Sequence[dict[str, Any]],
    test_instances: Sequence[dict[str, Any]],
) -> dict[str, np.ndarray]:
    ids = [str(x["id"]) for x in train_instances] + [
        str(x["id"]) for x in test_instances
    ]
    split = np.asarray(
        ["train"] * len(train_instances) + ["test"] * len(test_instances)
    )
    labels = list(train_instances) + list(test_instances)
    all_latent = np.concatenate([train_latent, test_latent], axis=0).astype(np.float32)
    out: dict[str, np.ndarray] = {
        "schema": np.asarray(SCHEMA),
        "sender_latent": all_latent,
        "Z": all_latent.mean(axis=1).astype(np.float32),
        "target_embd": np.concatenate([train_target, test_target], axis=0).astype(
            np.float32
        ),
        "ids": np.asarray(ids),
        "split": split,
        "code": np.asarray([str(x["facts"]["code"]) for x in labels]),
        "region": np.asarray([str(x["facts"]["region"]) for x in labels]),
        "severity": np.asarray([str(x["facts"]["severity"]) for x in labels]),
        "action": np.asarray(
            [str(x["facts"].get("action", "observe")) for x in labels]
        ),
        "checksum": np.asarray(
            [int(x["facts"]["checksum"]) for x in labels], dtype=np.int32
        ),
    }
    return out


def save_dataset(path: str | Path, arrays: dict[str, np.ndarray]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return out


def evaluate_gates(
    summary: dict[str, Any], limits: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    lim = dict(LIMITS if limits is None else limits)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    try:
        ratio = float(summary.get("sender_step_reduction_ratio", 0.0))
    except (TypeError, ValueError):
        ratio = 0.0
    add(
        "sender_step_reduction_ratio",
        ratio >= float(lim["min_sender_step_reduction_ratio"]),
        f"{ratio:.3f} >= {lim['min_sender_step_reduction_ratio']}",
    )

    try:
        eng = float(summary.get("english_receiver_accuracy", -1.0))
    except (TypeError, ValueError):
        eng = -1.0
    try:
        st2 = float(summary.get("stage2_receiver_accuracy", -1.0))
    except (TypeError, ValueError):
        st2 = -1.0
    add(
        "stage2_non_inferior",
        st2 >= eng - float(lim["max_stage2_accuracy_gap"]),
        f"{st2:.4f} >= {eng:.4f} - {lim['max_stage2_accuracy_gap']}",
    )
    add(
        "stage2_absolute",
        st2 >= float(lim["min_stage2_receiver_accuracy"]),
        f"{st2:.4f} >= {lim['min_stage2_receiver_accuracy']}",
    )

    hot = summary.get("lora_hot_swap_ok")
    add("lora_hot_swap_ok", hot is True, f"{hot!r} is True")

    try:
        drift = float(summary.get("lora_post_detach_max_logit_diff", float("inf")))
    except (TypeError, ValueError):
        drift = float("inf")
    add("lora_post_detach_max_logit_diff", drift == 0.0, f"{drift!r} == 0.0")

    try:
        peak = int(summary.get("peak_vram_mib", -1))
    except (TypeError, ValueError):
        peak = -1
    add(
        "peak_vram_mib",
        0 <= peak <= int(lim["max_peak_vram_mib"]),
        f"{peak} <= {lim['max_peak_vram_mib']}",
    )
    return checks


def all_passed(checks: Iterable[dict[str, Any]]) -> bool:
    return all(bool(c.get("ok")) for c in checks)


def render_summary_md(summary: dict[str, Any], checks: list[dict[str, Any]]) -> str:
    lines = [
        "# M5: Continuous <latent_post> Neuralese",
        "",
        f"schema: `{summary.get('schema')}`",
        f"mode: `{summary.get('mode', 'gpu')}`",
        "",
        "| gate | result | detail |",
        "| --- | --- | --- |",
    ]
    for c in checks:
        lines.append(
            f"| {c['name']} | {'PASS' if c['ok'] else 'FAIL'} | {c['detail']} |"
        )
    lines += [
        "",
        "## Metrics",
        "",
        (
            f"- sender steps: K={summary.get('k_latent')} vs English "
            f"{summary.get('english_sender_steps')} "
            f"({summary.get('sender_step_reduction_ratio')}x fewer)"
        ),
        f"- English receiver accuracy: {summary.get('english_receiver_accuracy')}",
        f"- Stage 1 projector accuracy: {summary.get('stage1_receiver_accuracy')}",
        f"- Stage 2 projector accuracy: {summary.get('stage2_receiver_accuracy')}",
        (
            f"- LoRA hot swap: {summary.get('lora_hot_swap_ok')}; "
            f"post-detach max logit diff: "
            f"{summary.get('lora_post_detach_max_logit_diff')}"
        ),
        f"- peak VRAM: {summary.get('peak_vram_mib')} MiB",
        "",
        "Artifacts: `receiver_lora.gguf`, `latent_dataset.npz`, `summary.json`.",
        "",
    ]
    return "\n".join(lines)


def write_summary(out_dir: str | Path, summary: dict[str, Any]) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    checks = evaluate_gates(summary)
    summary = dict(summary)
    summary["checks"] = checks
    summary["all_passed"] = all_passed(checks)
    jp = out / "summary.json"
    mp = out / "summary.md"
    jp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    mp.write_text(render_summary_md(summary, checks), encoding="utf-8")
    return jp, mp
