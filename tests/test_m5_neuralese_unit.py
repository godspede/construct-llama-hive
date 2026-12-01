"""CPU-only unit tests for the M5 neuralese harness.

These tests never load the model and never touch the GPU: they pin the
deterministic fact instances, the train/test split, the frozen ridge map, the
torch bottleneck projector, the GGUF LoRA round-trip, the dataset layout and
the M5 summary gates.  Run with:

    python -m pytest tests/test_m5_neuralese_unit.py -q
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hive import neuralese as N  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "verify_m5_neuralese", ROOT / "bench" / "verify_m5_neuralese.py"
)
assert _SPEC is not None and _SPEC.loader is not None
verify = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(verify)

GOOD = {
    "sender_step_reduction_ratio": 8.0,
    "english_receiver_accuracy": 1.0,
    "stage2_receiver_accuracy": 1.0,
    "lora_hot_swap_ok": True,
    "lora_post_detach_max_logit_diff": 0.0,
    "peak_vram_mib": 0,
}


def test_facts_are_deterministic_and_have_four_slots():
    a = N.make_fact(17, seed=3)
    b = N.make_fact(17, seed=3)
    assert a == b
    assert a.code.startswith("K")
    assert a.region in N.REGIONS
    assert a.severity in N.SEVERITIES
    assert 0 <= a.checksum < 10000
    text = N.compact_fact_text(a)
    assert text == (
        f"code={a.code} region={a.region} severity={a.severity} checksum={a.checksum:04d}"
    )


def test_instances_and_split_are_disjoint():
    instances = N.make_instances(88, seed=5)
    assert len(instances) == 88
    assert len({x["id"] for x in instances}) == 88
    train, test = N.split_instances(instances, n_test=24, seed=7)
    assert len(train) == 64
    assert len(test) == 24
    assert not ({x["id"] for x in train} & {x["id"] for x in test})
    assert {x["id"] for x in train} | {x["id"] for x in test} == {
        x["id"] for x in instances
    }


def test_split_rejects_bad_sizes():
    instances = N.make_instances(4)
    with pytest.raises(ValueError):
        N.split_instances(instances, n_test=0)
    with pytest.raises(ValueError):
        N.split_instances(instances, n_test=4)


def test_b64_roundtrip_and_target_alignment():
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    back = N.decode_b64(N.encode_b64(arr), arr.shape)
    assert np.array_equal(back, arr)
    aligned = N.align_target(np.ones((2, 5), dtype=np.float32), k=4)
    assert aligned.shape == (4, 5)
    assert np.all(aligned[2:] == 1.0)
    trimmed = N.align_target(np.arange(30, dtype=np.float32).reshape(6, 5), k=4)
    assert trimmed.shape == (4, 5)


def test_ridge_projector_recovers_a_linear_map():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 6)).astype(np.float32)
    w = rng.normal(size=(6, 6)).astype(np.float32)
    y = x @ w
    ridge = N.RidgeProjector(lam=1e-6).fit(x, y)
    pred = ridge.transform(x)
    assert np.max(np.abs(pred - y)) < 1e-3
    assert ridge.x_train_.shape == (40, 6)
    assert ridge.alpha_.shape == (40, 6)


def test_ridge_projector_save_load(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20, 4)).astype(np.float32)
    y = rng.normal(size=(20, 4)).astype(np.float32)
    ridge = N.RidgeProjector(lam=1e-3).fit(x, y)
    path = tmp_path / "ridge.npz"
    ridge.save(path)
    loaded = N.RidgeProjector.load(path)
    assert np.allclose(loaded.transform(x), ridge.transform(x))


def test_bottleneck_projector_reduces_loss_on_cpu():
    pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    latent = rng.normal(size=(32, 2, 8)).astype(np.float32)
    target = (latent * 2.0 + 0.5).astype(np.float32)
    model, history = N.train_projector(
        latent, target, epochs=80, hidden=32, rank=8, lr=5e-3, device="cpu", seed=0
    )
    assert history[-1]["mse"] < history[0]["mse"] * 0.25
    pred = N.projector_predict(model, latent, device="cpu")
    assert pred.shape == latent.shape
    assert np.isfinite(pred).all()


def test_receiver_lora_shapes_and_gguf_roundtrip(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("gguf")
    pairs = N.build_receiver_lora(n_layers=2, rank=4, seed=5)
    path = N.write_adapter_gguf(tmp_path / "receiver_lora.gguf", pairs, alpha=16.0)
    readback = N.read_adapter_gguf(path)
    assert readback["fields"]["general.architecture"] == "inkling2_loop"
    assert readback["fields"]["general.type"] == "adapter"
    assert readback["fields"]["adapter.type"] == "lora"
    assert float(readback["fields"]["adapter.lora.alpha"]) == 16.0
    assert len(readback["tensors"]) == 2 * 6
    tensors = readback["tensors"]
    assert tensors["blk.0.attn_q.weight.lora_a"] == (2304, 4)
    assert tensors["blk.0.attn_q.weight.lora_b"] == (4, 3072)
    assert tensors["blk.0.attn_v.weight.lora_a"] == (2304, 4)
    assert tensors["blk.0.attn_v.weight.lora_b"] == (4, 1024)
    assert tensors["blk.0.attn_output.weight.lora_a"] == (3072, 4)
    assert tensors["blk.0.attn_output.weight.lora_b"] == (4, 2304)


def test_lora_export_is_deterministic():
    a = N.build_receiver_lora(n_layers=1, rank=4, seed=9)
    b = N.build_receiver_lora(n_layers=1, rank=4, seed=9)
    for name in a:
        assert np.array_equal(a[name][0], b[name][0])
        assert np.array_equal(a[name][1], b[name][1])


def test_dataset_arrays_carry_split_and_labels():
    instances = N.make_instances(10)
    train, test = N.split_instances(instances, n_test=3, seed=1)
    data = N.synthetic_dataset(instances, dim=8, classes=4, seed=2)
    arrays = N.dataset_arrays(
        data["latent"][: len(train)],
        data["target"][: len(train)],
        data["latent"][len(train) :],
        data["target"][len(train) :],
        train,
        test,
    )
    assert arrays["sender_latent"].shape == (10, N.K_LATENT, 8)
    assert arrays["target_embd"].shape == (10, N.K_LATENT, 8)
    assert list(arrays["split"][: len(train)]) == ["train"] * len(train)
    assert list(arrays["split"][len(train) :]) == ["test"] * len(test)
    assert arrays["checksum"].dtype == np.int32


def test_gates_pass_and_fail_individually():
    checks = N.evaluate_gates(GOOD)
    assert N.all_passed(checks)
    assert {c["name"] for c in checks} == {
        "sender_step_reduction_ratio",
        "stage2_non_inferior",
        "stage2_absolute",
        "lora_hot_swap_ok",
        "lora_post_detach_max_logit_diff",
        "peak_vram_mib",
    }
    for key, value in [
        ("sender_step_reduction_ratio", 3.9),
        ("english_receiver_accuracy", 1.0),
        ("stage2_receiver_accuracy", 0.89),
        ("lora_hot_swap_ok", False),
        ("lora_post_detach_max_logit_diff", 1e-9),
        ("peak_vram_mib", 22324),
    ]:
        bad = dict(GOOD)
        bad[key] = value
        if key == "english_receiver_accuracy":
            bad["stage2_receiver_accuracy"] = 0.97
        assert not N.all_passed(N.evaluate_gates(bad)), key


def test_parse_output_skips_noise():
    assert verify.parse_output('log\n{"mode": "inject_eval", "accuracy": 1.0}\n') == {
        "mode": "inject_eval",
        "accuracy": 1.0,
    }
    with pytest.raises(ValueError):
        verify.parse_output("no json here")


def test_bench_unit_only_writes_artifacts(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("gguf")
    rc = verify.main(
        [
            "--unit-only",
            "--results-dir",
            str(tmp_path),
            "--unit-dim",
            "64",
            "--unit-epochs",
            "30",
            "--unit-hidden",
            "64",
            "--unit-rank",
            "16",
            "--unit-lora-layers",
            "2",
        ]
    )
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "latent_dataset.npz").exists()
    assert (tmp_path / "receiver_lora.gguf").exists()
    import json

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    # The unit-only run takes no GPU reading (peak_vram_mib is -1/unknown), so
    # that one gate may fail; every other gate must hold.
    failed = {c["name"] for c in summary["checks"] if not c["ok"]}
    assert failed <= {"peak_vram_mib"}, failed
    assert rc == (0 if not failed else 1)
    assert summary["sender_step_reduction_ratio"] >= 4.0
