"""CPU tests of the relay adapter on a tiny random Inkling 2 loop model. No checkpoint, no GPU, no LLM call.

run: python -m pytest -p no:cacheprovider relay -q     (from the worktree root)
"""

import os
import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from hive import local_config as _lc  # noqa: E402

_SCRATCH = str(_lc.get_path("scratch_root", "HIVE_SCRATCH_ROOT", _REPO_ROOT / "build"))
import json  # noqa: E402
import random  # noqa: E402

import pytest  # noqa: E402

torch = pytest.importorskip("torch")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lora"))
loop_lora = pytest.importorskip(
    "loop_lora", reason="needs the unshipped LoRA harness (lora/)"
)
H = pytest.importorskip("hf_harness", reason="needs the unshipped LoRA harness (lora/)")
import data as D  # noqa: E402
import evals as E  # noqa: E402
import relay as R  # noqa: E402
import screen as S  # noqa: E402
import train as T  # noqa: E402


@pytest.fixture()
def model():
    return T.tiny_model()


@pytest.fixture()
def x():
    g = torch.Generator().manual_seed(5)
    return torch.randint(1, 300, (2, 13), generator=g)


def _attach(model, arm="relay", targets="attn", std=0.05):
    st = loop_lora.attach(model, arm, r=4, lora_alpha=8, targets=targets)
    torch.manual_seed(1)
    with torch.no_grad():
        for m in loop_lora.lora_modules(model).values():
            m.lora_B.normal_(0, std)  # a trained-looking, non-zero adapter
    return st


def _logits(model, x, n):
    with R.passes(model, n), torch.no_grad():
        return model(input_ids=x, use_cache=False).logits


# ---- placement ----------------------------------------------------------------------------------------------------------
def test_relay_pass_is_passes_3_to_n_minus_1():
    on = {
        n: [p + 1 for p in range(n) if loop_lora.relay_pass(p, n)]
        for n in (1, 2, 3, 4, 5, 6)
    }
    assert on == {1: [], 2: [], 3: [], 4: [3], 5: [3, 4], 6: [3, 4, 5]}


@pytest.mark.parametrize("targets", ["attn", "gate", "attn+gate"])
def test_at_3_loops_the_adapted_model_equals_stock_exactly(model, x, targets):
    stock = _logits(model, x, 3)
    with torch.no_grad():
        base_h3 = R.hidden(model, x, 3)  # taken before any adapter exists
    _attach(model, targets=targets, std=0.5)
    try:
        assert loop_lora.n_params(model) > 0
        assert torch.equal(
            _logits(model, x, 3), stock
        )  # bit for bit, not approximately
        assert E.n3_gate(model, x, base_h3) == 0.0
    finally:
        loop_lora.detach(model)
    assert torch.equal(_logits(model, x, 3), stock)  # and detach leaves nothing behind


def test_the_n3_gate_can_fail(model, x):
    """The gate compares against the model before attach, so an adapter that does run at 3 loops is caught."""
    with torch.no_grad():
        base_h3 = R.hidden(model, x, 3)
    _attach(model, "core", std=0.5)
    try:
        assert E.n3_gate(model, x, base_h3) > 1e-4
    finally:
        loop_lora.detach(model)


def test_the_tiny_model_has_the_real_models_message_shape(model, x):
    """Two states per message (the real bank: the state entering layer 12 and the core output) and a full-attention loop
    layer in the core (the real layers 11 and 17). A one-state bank would make every message the same vector."""
    tm = R.text_model(model)
    s, e = tm.config.loop_layer_index_start, tm.config.loop_layer_index_end
    assert "full_attention" in {tm.layers[i].attention_type for i in range(s, e)}
    assert "sliding_attention" in {tm.layers[i].attention_type for i in range(s, e)}
    seen = []
    h = tm.message_input.register_forward_hook(
        lambda _m, a, _o: seen.append(a[0].shape[-2] + 1)
    )
    try:
        _logits(model, x, 3)
    finally:
        h.remove()
    assert set(seen) == {2}


def test_with_adapter_refuses_a_dead_adapter_and_runs_a_live_one(model, x, tmp_path):
    loop_lora.attach(
        model, "relay", r=4, lora_alpha=8
    )  # B = 0: attached but changing nothing
    loop_lora.save(
        model,
        str(tmp_path / "dead.pt"),
        {"arm": "relay", "r": 4, "alpha": 8, "ns": [4]},
    )
    loop_lora.detach(model)
    with pytest.raises(SystemExit, match="not running"):
        E.with_adapter(model, f"dead={tmp_path / 'dead.pt'}", x, lambda meta: 1)
    _attach(model)
    loop_lora.save(
        model,
        str(tmp_path / "live.pt"),
        {"arm": "relay", "r": 4, "alpha": 8, "ns": [4]},
    )
    loop_lora.detach(model)
    assert E.with_adapter(
        model, f"live={tmp_path / 'live.pt'}", x, lambda meta: meta["ns"]
    )[2] == [4]
    assert getattr(model, "loop_state", None) is None  # detached again


def test_at_3_loops_generation_with_the_cache_equals_stock_exactly(model, x):
    def gen():
        with torch.no_grad():
            return model.generate(
                input_ids=x,
                max_new_tokens=6,
                do_sample=False,
                pad_token_id=0,
                use_cache=True,
            )

    stock = gen()
    _attach(model, std=0.5)
    try:
        assert torch.equal(gen(), stock)
    finally:
        loop_lora.detach(model)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_the_adapter_runs_only_on_the_middle_trips(model, x, n):
    st = _attach(model)
    try:
        st.track = {}
        _logits(model, x, n)
        assert sorted(st.track) == [
            p for p in range(n) if 2 <= p < n - 1
        ]  # 0-based passes 2..N-2
    finally:
        loop_lora.detach(model)


@pytest.mark.parametrize("n", [4, 5])
def test_above_3_loops_the_adapter_changes_the_model(model, x, n):
    stock = _logits(model, x, n)
    _attach(model, std=0.5)
    try:
        assert not torch.allclose(_logits(model, x, n), stock, atol=1e-4)
    finally:
        loop_lora.detach(model)


def test_a_zero_initialised_adapter_is_stock_at_every_loop_count(model, x):
    stock = {n: _logits(model, x, n) for n in (3, 4, 5)}
    loop_lora.attach(model, "relay")
    try:
        for n in (3, 4, 5):
            assert torch.equal(_logits(model, x, n), stock[n])
    finally:
        loop_lora.detach(model)


# ---- the wire relay: loop 2 again, exactly ----------------------------------------------------------------------------
@pytest.mark.parametrize("n", [4, 5])
def test_the_wire_relay_is_exactly_stock_3_loops(model, x, n):
    """A middle trip that reads the message pass 2 read is pass 2 again, so the last pass reads what pass 3 normally reads."""
    relay = R.Relay(model)
    try:
        h3 = R.hidden(model, x, 3)
        relay.mode = "wire"
        with torch.no_grad():
            hw = R.hidden(model, x, n, relay)
        relay.reset()
        with torch.no_grad():
            hn = R.hidden(model, x, n, relay)
        assert torch.allclose(hw, h3, atol=1e-6)
        assert not torch.allclose(
            hn, h3, atol=1e-4
        )  # while the unedited N-loop model is something else
    finally:
        relay.remove()


def test_blend_runs_from_the_wire_to_stock(model, x):
    relay = R.Relay(model)
    try:
        with torch.no_grad():
            h3, h4 = R.hidden(model, x, 3), R.hidden(model, x, 4)
            relay.mode, relay.t = "blend", 0.0
            b0 = R.hidden(model, x, 4, relay)
            relay.t = 1.0
            b1 = R.hidden(model, x, 4, relay)
            relay.t = 0.5
            bh = R.hidden(model, x, 4, relay)
        assert torch.allclose(b0, h3, atol=1e-6) and torch.allclose(b1, h4, atol=1e-6)
        assert not torch.allclose(bh, h3, atol=1e-4) and not torch.allclose(
            bh, h4, atol=1e-4
        )
    finally:
        relay.remove()


def test_edits_touch_only_the_asked_positions(model, x):
    relay = R.Relay(model)
    try:
        with torch.no_grad():
            h3 = R.hidden(model, x, 3)
            relay.mode, relay.edit_passes, relay.pos_from = (
                "wire",
                {2},
                7,
            )  # at 3 loops, pass 3 reads pass 2's message late
            late = R.hidden(model, x, 3, relay)
        assert torch.allclose(
            late[:, :7], h3[:, :7], atol=1e-6
        )  # causal: earlier positions cannot change
        assert not torch.allclose(late[:, 7:], h3[:, 7:], atol=1e-4)
    finally:
        relay.remove()


# ---- the message loss ---------------------------------------------------------------------------------------------------
def _msg_loss(model, relay, x, n, stop_last, **switches):
    relay.reset()
    for k, v in switches.items():
        setattr(relay, k, v)
    relay.loss_idx = torch.ones_like(x, dtype=torch.bool).nonzero(
        as_tuple=True
    )  # every position
    with torch.no_grad():
        h = R.hidden(model, x, n, relay, stop_last=stop_last)
    terms = [t.item() for t in relay.loss_terms]
    relay.reset()
    return h, terms


@pytest.mark.parametrize("n", [4, 5])
def test_message_loss_is_zero_under_the_wire_and_positive_at_stock(model, x, n):
    relay = R.Relay(model)
    try:
        _, wire = _msg_loss(model, relay, x, n, False, mode="wire")
        _, stock = _msg_loss(model, relay, x, n, False)
        n_core = relay.n_core
        # the messages scored are the ones read by passes 4..N (0-based 3..N-1); under the wire only the last pass's are
        # fresh, and they equal the target; the middle trips' own (unedited) inputs are scored before the edit
        assert len(wire) == len(stock) == n_core * (n - 3)
        assert max(wire[-n_core:]) < 1e-6
        assert min(stock) > 1e-4
    finally:
        relay.remove()


@pytest.mark.parametrize("n", [4, 5])
def test_the_truncated_forward_scores_the_same_messages(model, x, n):
    relay = R.Relay(model)
    try:
        h_full, full = _msg_loss(model, relay, x, n, False)
        h_stop, stop = _msg_loss(model, relay, x, n, True)
        assert h_full is not None and h_stop is None  # stopped before the last pass ran
        assert stop == pytest.approx(full, rel=1e-5, abs=1e-7)
    finally:
        relay.remove()


def test_no_message_is_scored_at_3_loops(model, x):
    relay = R.Relay(model)
    try:
        h, terms = _msg_loss(model, relay, x, 3, True)
        assert h is not None and terms == []
    finally:
        relay.remove()


def test_sampled_positions_are_real_seeded_and_capped():
    mask = torch.zeros(3, 20, dtype=torch.bool)
    mask[0, :20], mask[1, :5], mask[2, :12] = True, True, True
    rows, pos = R.sample_positions(mask, 8, seed=3)
    assert rows.bincount().tolist() == [8, 5, 8] and bool(mask[rows, pos].all())
    assert (
        len({(r, p) for r, p in zip(rows.tolist(), pos.tolist())}) == 21
    )  # no position twice
    again = R.sample_positions(mask, 8, seed=3)
    assert torch.equal(rows, again[0]) and torch.equal(pos, again[1])
    assert not torch.equal(pos, R.sample_positions(mask, 8, seed=4)[1])


def test_message_residual_is_0_at_the_target_and_1_at_pass_2s_message():
    g = torch.Generator().manual_seed(0)
    m3, m2 = torch.randn(2, 5, 4, 8, generator=g), torch.randn(2, 5, 4, 8, generator=g)
    mask = torch.ones(2, 5, dtype=torch.bool)
    assert R.msg_resid(m3, m3, m2, mask) == 0.0
    assert R.msg_resid(m2, m3, m2, mask) == pytest.approx(1.0)
    assert R.msg_resid(m3 + 0.1 * (m2 - m3), m3, m2, mask) == pytest.approx(
        0.1, rel=1e-4
    )


def test_kl_is_zero_against_itself(model, x):
    h = R.hidden(model, x, 3)[0]
    assert R.kl_rows(model, h, h).abs().max().item() < 1e-6


# ---- gradients under checkpointing (the pilot's fast path) -------------------------------------------------------------
@pytest.mark.parametrize(
    "arm,n", [("relay", 4), ("relay", 5), ("pass2", 3), ("alpha", 3)]
)
def test_checkpointed_gradients_equal_plain_ones(model, arm, n):
    """Gradient checkpointing reruns each layer in backward. The pass index must be the same there, or a pass-gated adapter
    is off during the rerun (pass arms: an error; alpha arm: silently wrong gradients)."""
    st = _attach(model, arm)
    try:
        if st.alpha is not None:
            with torch.no_grad():
                st.alpha.copy_(torch.tensor([0.5, 1.0, 2.0]))
        items = D.fake_items(3, 4)
        params = loop_lora.trainable(model)
        model.train()

        def grads():
            for mb in H.micro_batches(items, 48):
                loss, _ = T.loss_task(model, mb, n, 0)
                with R.passes(model, n):
                    loss.backward()
            g = [p.grad.clone() for p in params]
            model.zero_grad(set_to_none=True)
            return g

        plain = grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        ckpt = grads()
        model.gradient_checkpointing_disable()
        assert max(g.abs().max().item() for g in plain) > 0
        for a, b in zip(plain, ckpt):
            assert torch.allclose(a, b, rtol=1e-3, atol=1e-6), (a - b).abs().max()
    finally:
        loop_lora.detach(model)
        model.eval()


# ---- training -----------------------------------------------------------------------------------------------------------
def _state(path):
    return torch.load(path, map_location="cpu")["state"]


def test_stage_1_runs_kl_from_the_first_step_and_lowers_it(model, tmp_path):
    stats = T.train(
        model,
        0,
        "s1",
        "relay",
        D.fake_items(16, 1),
        [],
        str(tmp_path / "s1"),
        ns=(4,),
        epochs=20,
        batch_tokens=96,
        lr=2e-3,
        log=lambda s: None,
    )
    assert all(
        "kl" in s and "msg" in s for s in stats
    )  # KL is the objective at every step
    kl = [s["kl"] for s in stats]
    assert (
        sum(kl[-8:]) / 8 < sum(kl[:8]) / 8
    )  # and it learns something on the tiny model


def test_stage_1_default_length_is_capped(model, tmp_path):
    stats = T.train(
        model,
        0,
        "s1",
        "relay",
        D.fake_items(4, 1),
        [],
        str(tmp_path / "s1"),
        ns=(4,),
        batch_tokens=96,
        steps=3,
        log=lambda s: None,
    )
    assert len(stats) == 3  # the stage's step cap applies when none is given


def test_the_message_only_path_still_works_and_keeps_3_loops_exact(model, x, tmp_path):
    stock3 = _logits(model, x, 3)
    text = D.fake_items(16, 1)
    stats = T.train(
        model,
        0,
        "s1",
        "relay",
        text,
        [],
        str(tmp_path / "s1"),
        ns=(4, 5),
        epochs=12,
        batch_tokens=96,
        kl_from=0.75,
        w_msg=1.0,
        log=lambda s: None,
    )
    msg = [s["msg"] for s in stats if not s["full"]]
    assert sum(msg[-4:]) / 4 < sum(msg[:4]) / 4  # it learns something on the tiny model
    assert any(
        s["full"] and "kl" in s for s in stats
    )  # and the last quarter ran the KL term
    assert torch.equal(
        _logits(model, x, 3), stock3
    )  # train() detached: the model is stock again
    loop_lora.attach(model, "relay", r=T.RANK, lora_alpha=T.ALPHA)
    try:
        meta = loop_lora.load(model, str(tmp_path / "s1" / "adapter.pt"))
        assert meta["arm"] == "relay" and meta["ns"] == [4, 5]
        assert torch.equal(
            _logits(model, x, 3), stock3
        )  # the trained adapter, at 3 loops: exactly stock
        assert not torch.allclose(_logits(model, x, 4), stock3, atol=1e-5)
    finally:
        loop_lora.detach(model)


def test_training_resumes_to_the_same_adapter(model, tmp_path):
    text, task = D.fake_items(12, 1), D.fake_items(12, 2)
    kw = dict(
        ns=(4, 5), batch_tokens=96, save_every=2, epochs=8, log=lambda s: None
    )  # 8 steps on offer, 5 taken
    T.train(
        model, 0, "s2", "relay", text, task, str(tmp_path / "whole"), max_steps=5, **kw
    )

    class Stop(Exception):
        pass

    def die_after_step_2(s):
        if isinstance(s, dict) and s["step"] == 2:
            raise Stop()

    with pytest.raises(Stop):
        T.train(
            model,
            0,
            "s2",
            "relay",
            text,
            task,
            str(tmp_path / "cut"),
            max_steps=5,
            **{**kw, "log": die_after_step_2},
        )
    assert os.path.exists(tmp_path / "cut" / "ckpt.pt") and not os.path.exists(
        tmp_path / "cut" / "adapter.pt"
    )
    stats = T.train(
        model, 0, "s2", "relay", text, task, str(tmp_path / "cut"), max_steps=5, **kw
    )
    assert [s["step"] for s in stats] == [0, 1, 2, 3, 4]
    a, b = (
        _state(tmp_path / "whole" / "adapter.pt"),
        _state(tmp_path / "cut" / "adapter.pt"),
    )
    assert a.keys() == b.keys()
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-7), k
    assert not os.path.exists(tmp_path / "cut" / "ckpt.pt")


def test_the_control_arm_trains_at_3_loops_on_pass_2(model, tmp_path):
    stats = T.train(
        model,
        0,
        "s2",
        "pass2",
        D.fake_items(8, 1),
        D.fake_items(8, 2),
        str(tmp_path / "c"),
        max_steps=2,
        batch_tokens=96,
        log=lambda s: None,
    )
    assert {s["n"] for s in stats} == {3}


def test_token_budget_shrinks_with_the_loop_count(model):
    cfg = R.text_model(model).config
    assert T.token_budget(cfg, 3, 1024) == 1024
    assert T.token_budget(cfg, 5, 1024) < T.token_budget(cfg, 4, 1024) < 1024
    assert T.batch_at(list(range(10)), 3, 4, 0) == T.batch_at(list(range(10)), 3, 4, 0)


# ---- evals --------------------------------------------------------------------------------------------------------------
def test_preview_ranks_the_wire_as_stock_and_scores_the_rest(model):
    items = D.fake_items(6, 9)
    _stats, flag = E.puzzle(model, D.fake_items(6, 8), 0, 96)
    assert flag.shape == (4, 4, 64)
    loop_lora.attach(model, "none")
    try:
        res = E.preview(model, items, 0, E.preview_arms((4,), flag), 96)
    finally:
        loop_lora.detach(model)
    assert (
        res["wire@4"]["kl"] < 1e-9
        and res["wire@4"]["agree"] == 1.0
        and res["wire@4"]["last_msg_resid"] < 1e-5
    )
    assert (
        res["wire@4"]["mid_cos_x2"] > 0.999999
    )  # the wire's middle trip is loop 2's output
    assert res["stock@4"]["kl"] > 1e-6 and res["stock@4"]["last_msg_resid"] > 1e-3
    assert (
        res["stock@4"]["kl_early"] == pytest.approx(res["stock@4"]["kl"])
        and "kl_late" not in res["stock@4"]
    )  # all short
    assert set(res) == {
        "stock@3",
        "stock@4",
        "wire@4",
        "blend0.25@4",
        "blend0.5@4",
        "blend0.75@4",
        "flag@4",
    }


def test_puzzle_statistics_are_sane(model):
    stats, _flag = E.puzzle(model, D.fake_items(6, 8), 0, 96)
    assert (
        stats["late_msg_swap_cos_x2"] <= 1.0 + 1e-6
        and stats["cache_swap_cos_x3"] <= 1.0 + 1e-6
    )
    assert 0.0 <= stats["flag_mean_share"] <= 1.0 + 1e-6
    assert stats["flag_rank64_energy_l0"] == pytest.approx(
        1.0, abs=1e-4
    )  # 64 directions is the whole tiny space
    for k in (
        "cos_m3_m2",
        "cos_m4_m3",
        "cos_m3_m2@0-1",
        "lens_m4_mlp",
        "cos_x4_x3",
        "resid_m4",
        "ref_rank16_energy_l0",
    ):
        assert k in stats
    # the two switch tests are shares of the same span, from "pass 3 stayed pass 3" to "pass 3 became pass 2"
    base = stats["late_cos_x3_x2"]
    assert stats["msg_share"] == pytest.approx(
        (stats["late_msg_swap_cos_x2"] - base) / (1 - base)
    )
    assert stats["cache_share"] == pytest.approx(
        (stats["cache_swap_cos_x2"] - base) / (1 - base)
    )
    assert (
        E.share(1.0, 0.9) == pytest.approx(1.0)
        and E.share(0.9, 0.9) == 0.0
        and E.share(0.95, 0.9) == pytest.approx(0.5)
    )


def test_decode_matches_the_library_at_3_loops(model, x):
    with torch.no_grad():
        want = model.generate(
            input_ids=x,
            max_new_tokens=5,
            do_sample=False,
            pad_token_id=0,
            use_cache=False,
        )[:, x.shape[1] :]
    got = E.decode(model, [r.tolist() for r in x], 3, 5, stop_ids=set(), pad=0)
    assert got == want.tolist()
    assert (
        E.decode(
            model, [x[0].tolist(), x[1].tolist()[:7]], 4, 3, stop_ids=set(), pad=0
        )[1]
        == E.decode(model, [x[1].tolist()[:7]], 4, 3, stop_ids=set(), pad=0)[0]
    )  # right padding changes nothing


def test_chains_eval_runs(model):
    res = E.chains(model, E.fake_chain_items(6, 7), 4, 0, {1}, lambda g: "7")
    assert res.pop("ok") == [True] * 6
    assert set(res) == {"1", "2", "3", "4", "5", "6"} and all(
        v["acc"] == 1.0 and v["nll"] > 0 and v["n"] == 1 for v in res.values()
    )


def test_chains_with_the_wire_on_score_as_stock_3_loops(model):
    """The free control's mechanics: with the wire on and no adapter, 4 loops answer exactly as 3 loops do."""
    items = E.fake_chain_items(6, 7)
    relay = R.Relay(model)
    try:
        s3 = E.chains(
            model, items, 3, 0, {1}, lambda g: "7", relay, None, do_decode=False
        )
        w4 = E.chains(
            model,
            items,
            4,
            0,
            {1},
            lambda g: "7",
            relay,
            {"mode": "wire"},
            do_decode=False,
        )
        s4 = E.chains(
            model, items, 4, 0, {1}, lambda g: "7", relay, None, do_decode=False
        )
    finally:
        relay.remove()
    assert s3["ok"] == [] and "acc" not in s3["1"]
    assert all(w4[k]["nll"] == pytest.approx(s3[k]["nll"], abs=1e-5) for k in "123456")
    assert any(
        abs(s4[k]["nll"] - s3[k]["nll"]) > 1e-4 for k in "123456"
    )  # and the switch was reset afterwards
    names = [a[0] for a in E.chain_arms(flag=torch.zeros(4, 4, 64))]
    assert names[:3] == ["stock@3", "stock@4", "stock@5"] and {
        "wire@4",
        "blend0.5@4",
        "flag@4",
    } <= set(names)
    acc, ok = E.deep_acc(
        {"a": {"ok": [True, False, True, True, False, True]}}, "a", items
    )
    assert ok == [True, False, True] and acc == pytest.approx(
        2 / 3
    )  # depths 4, 5, 6 only


def test_primary_verdict_follows_the_prereg_rule():
    assert E.primary_verdict([0.06]).startswith("seed 0: run")
    assert E.primary_verdict([0.04]).startswith("seed 0: stop")
    assert E.primary_verdict([0.12, 0.15, 0.02]).startswith("fail")  # mean 0.097
    assert E.primary_verdict([0.20, 0.20, -0.01]).startswith(
        "fail"
    )  # one seed behind the control
    assert E.primary_verdict([0.12, 0.15, 0.06]).startswith(
        "pass on the control"
    )  # no wire-on runs given
    assert E.primary_verdict([0.12, 0.15, 0.06], [0.01, 0.02, 0.03]).startswith(
        "fine-tuning"
    )
    assert E.primary_verdict([0.12, 0.15, 0.06], [0.08, 0.06, 0.07]).startswith(
        "pass: mean"
    )


def test_the_command_lines_run_end_to_end_on_the_tiny_model(tmp_path, capsys):
    """puzzle -> preview -> two stage-2 arms -> chains with both adapters, the wire-on control and the verdict."""
    out, runs = str(tmp_path / "results"), str(tmp_path / "runs")
    E.main(["puzzle", "--fake", "--out", out])
    E.main(["preview", "--fake", "--out", out, "--ns", "4"])
    prev = json.loads(_Path(out, "preview.json").read_text(encoding="utf-8"))
    assert {"stock@3", "stock@4", "wire@4", "blend0.5@4", "flag@4"} <= set(
        prev
    ) and prev["wire@4"]["kl"] < 1e-9
    for run, arm in (("relay_0", "relay"), ("pass2_0", "pass2")):
        T.main(
            [
                "--stage",
                "s2",
                "--run",
                run,
                "--arm",
                arm,
                "--fake",
                "--max-steps",
                "2",
                "--out",
                runs,
            ]
        )

    def ad(run):
        return f"{run}={os.path.join(runs, run, 'adapter.pt')}"

    E.main(
        [
            "chains",
            "--fake",
            "--out",
            out,
            "--adapter",
            ad("relay_0"),
            "--adapter",
            ad("pass2_0"),
            "--primary",
            "relay_0",
        ]
    )
    res = json.loads(_Path(out, "chains.json").read_text(encoding="utf-8"))
    assert {
        "stock@3",
        "stock@4",
        "stock@5",
        "wire@4",
        "flag@4",
        "relay_0@4",
        "relay_0@4+wire",
        "pass2_0@3",
    } <= set(res)
    assert set(res["pairs_deep"]) == {
        "relay_0@4:pass2_0@3",
        "relay_0@4:relay_0@4+wire",
        "relay_0@4:stock@3",
    }
    assert (
        res["primary"].startswith("seed 0:")
        and "PRIMARY seed 0:" in capsys.readouterr().out
    )
    assert all(
        res["wire@4"][k]["nll"] == pytest.approx(res["stock@3"][k]["nll"], abs=1e-4)
        for k in "123456"
    )


def test_mcnemar_exact():
    a = [True] * 8 + [False] * 2
    b = [False] * 8 + [False] * 2
    assert D.mcnemar(a, b) == (8, 0, pytest.approx(2 / 2**8))
    assert D.mcnemar(a, a) == (0, 0, 1.0)
    assert D.mcnemar([True, False], [False, True]) == (1, 1, 1.0)


def test_screen_report_runs_on_recorded_arms(tmp_path, monkeypatch, capsys):
    import csv

    data = tmp_path / "data"
    data.mkdir()
    with open(data / "simpleqa.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["problem", "answer"])
        w.writeheader()
        for i in range(200):
            w.writerow({"problem": f"q{i}?", "answer": f"gold{i}"})
    with open(data / "triviaqa.jsonl", "w", encoding="utf-8") as f:
        for i in range(3):
            f.write(
                json.dumps(
                    {
                        "idx": i,
                        "question": f"t{i}?",
                        "answer": f"tgold{i}",
                        "aliases": [],
                    }
                )
                + "\n"
            )
    items = S.screen_items(str(data), 2)
    assert [it[0] for it in items] == ["simpleqa", "simpleqa", "triviaqa", "triviaqa"]
    monkeypatch.setattr(S, "OUT", str(tmp_path / "screen"))
    os.makedirs(S.OUT)
    for arm, good in (("stock3", True), ("relay4", False)):
        rows = [
            {
                "set": s,
                "idx": i,
                "finish": "stop",
                "reasoning": "",
                "n_pred": 3,
                "content": gold if good else "something else",
            }
            for s, i, _m, gold, _al in items
        ]
        D.write_jsonl(os.path.join(S.OUT, arm + ".jsonl"), rows)
    S.main(["report", "--data", str(data)])
    out = capsys.readouterr().out
    assert (
        "| stock3 | 4 | 4 |" in out
        and "| relay4 | 4 | 4 |" in out
        and "0/4" in out
        and "0 / 4 (0.125)" in out
    )


# ---- data and graders ---------------------------------------------------------------------------------------------------
def test_chain_items_compute_what_they_say():
    rng = random.Random(3)
    for k in (1, 3, 6):
        it = D.chain_item(rng, k)
        env = {}
        stmts = it["messages"][-1]["content"].split(". What is ")[0].split(". ")
        assert len(stmts) == k + 1
        for s in reversed(stmts):  # the text lists the last step first
            name, expr = s.split(" = ")
            env[name] = eval(expr, {}, env)  # noqa: S307  (our own generated arithmetic)
        asked = it["messages"][-1]["content"].rsplit("What is ", 1)[1].rstrip("?")
        assert str(env[asked]) == it["answer"] and 0 <= env[asked] <= 999


def test_chain_splits_are_disjoint_and_seeded():
    train, test = D.build_chains()
    assert (len(train), len(test)) == (4 * 300, 6 * 60)
    assert not {r["messages"][-1]["content"] for r in train} & {
        r["messages"][-1]["content"] for r in test
    }
    assert D.build_chains()[1][:5] == test[:5]
    assert {r["k"] for r in test} - {r["k"] for r in train} == {1, 6}


@pytest.mark.parametrize(
    "reply,answer,ok",
    [
        ("42", "42", True),
        (" 42.", "42", True),
        ("The answer is 1,234", "1234", True),
        ("41", "42", False),
        ("", "42", False),
        ("-7", "7", False),
        ("12.0", "12", True),
    ],
)
def test_answer_grader(reply, answer, ok):
    assert D.answer_ok(reply, answer) is ok


def test_held_out_split_is_stable():
    pids = [f"p{i}" for i in range(500)]
    held = [p for p in pids if D.held_out(p)]
    assert 60 < len(held) < 140 and held == [p for p in pids if D.held_out(p)]


def test_coherent_rule():
    def grade(_name, rec, gold, _al):
        return (
            "truncated"
            if rec["finish"] == "length"
            else ("right" if gold in rec["content"] else "wrong")
        )

    ok = {
        "set": "simpleqa",
        "idx": 1,
        "finish": "stop",
        "content": "Paris",
        "reasoning": "The capital of France is Paris.",
    }
    loop = dict(ok, reasoning="so it is " * 60)
    cut = dict(ok, finish="length")
    assert S.cell(ok, "Paris", [], grade) == {
        "grade": "right",
        "rep": False,
        "coherent": True,
    }
    assert (
        S.cell(loop, "Paris", [], grade)["coherent"] is False
        and S.cell(loop, "Paris", [], grade)["rep"] is True
    )
    assert S.cell(cut, "Paris", [], grade)["coherent"] is False
    items = [("simpleqa", 1, [], "Paris", [])]
    assert (
        S.summarize([ok], items, grade)["coherent"] == 1
        and S.summarize([loop], items, grade)["repetition"] == 1
    )
    assert S.count_same_text([ok], [dict(ok)]) == (1, 1) and S.count_same_text(
        [ok], [loop]
    ) == (
        0,
        1,
    )


def test_screen_verdict_needs_right_answers_not_only_coherence():
    stock3 = {"n": 120, "coherent": 92, "right": 60, "abstain": 10}
    assert (
        S.verdict({"n": 120, "coherent": 90, "right": 55, "abstain": 12}, stock3)
        == "pass"
    )
    assert S.verdict(
        {"n": 120, "coherent": 118, "right": 30, "abstain": 10}, stock3
    ).startswith("fail: right")  # short and wrong
    assert S.verdict(
        {"n": 120, "coherent": 118, "right": 55, "abstain": 40}, stock3
    ).startswith("fail: abstain")  # "I don't know"
    assert S.verdict(
        {"n": 120, "coherent": 79, "right": 60, "abstain": 10}, stock3
    ).startswith("fail: coherent")
    assert (
        S.verdict({"n": 40, "coherent": 27, "right": 0, "abstain": 0}, stock3)
        == "first look: continue"
    )
    assert (
        S.verdict({"n": 40, "coherent": 26, "right": 0, "abstain": 0}, stock3)
        == "first look: stop"
    )  # no band between
    assert S.verdict(
        {"n": 120, "coherent": 90, "right": 55, "abstain": 12}, dict(stock3, n=40)
    ).startswith("no verdict")


def test_parity_parse_mismatch_and_gate():
    import parity as P

    resp = {
        "completion_probabilities": [
            {
                "id": 2,
                "logprob": -0.1,
                "top_logprobs": [
                    {"id": 2, "logprob": -0.1},
                    {"id": 0, "logprob": -2.5},
                ],
            },
            {
                "id": 1,
                "logprob": -0.3,
                "top_logprobs": [
                    {"id": 1, "logprob": -0.3},
                    {"id": 2, "logprob": -1.5},
                ],
            },
        ]
    }
    rows = P.parse_probs(resp)
    assert rows == [(2, [(2, -0.1), (0, -2.5)]), (1, [(1, -0.3), (2, -1.5)])]
    logp = [
        [-2.5, -9.0, -0.2],
        [-0.2, -0.5, -1.5],
    ]  # step 2: transformers prefers token 0, llama.cpp chose 1
    mm, top1, steps = P.mismatch(rows, logp)
    assert (
        mm == pytest.approx((0.1 + 0.0 + 0.2 + 0.0) / 4) and top1 == 0.5 and steps == 2
    )
    with pytest.raises(ValueError):
        P.parse_probs(
            {
                "completion_probabilities": [
                    {"content": "a", "probs": [{"tok_str": "a", "prob": 0.9}]}
                ]
            }
        )
    with pytest.raises(ValueError):
        P.parse_probs({"content": "no probabilities"})
    stock = {"mismatch": 0.10, "top1": 0.90}
    assert P.gate(stock, {"mismatch": 0.19, "top1": 0.85})[0] is True
    assert (
        P.gate(stock, {"mismatch": 0.21, "top1": 0.90})[0] is False
    )  # 1.5 x 0.10 + 0.05 = 0.20
    assert P.gate(stock, {"mismatch": 0.10, "top1": 0.75})[0] is False
    assert P.pool([(0.1, 1.0, 10), (0.3, 0.5, 30)]) == {
        "mismatch": pytest.approx(0.25),
        "top1": pytest.approx(0.625),
        "steps": 40,
    }


class _CharTok:
    """A stand-in tokenizer: one id per character, a chat template that is plain concatenation."""

    def apply_chat_template(self, messages, tokenize=False, **_kw):
        out = ""
        for m in messages:
            if m["role"] == "assistant":
                out += (
                    "[model]<think>"
                    + m.get("reasoning_content", "")
                    + "</think>"
                    + m["content"]
                    + "<end>"
                )
            else:
                out += f"[{m['role']}]" + m["content"]
        return out + ("" if messages[-1]["role"] == "assistant" else "[model]")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_replay_items_keep_only_transcripts_that_match_the_dump(tmp_path):
    from pilot_common import SQA_SYS

    tok, dump, runs = _CharTok(), tmp_path / "dump", tmp_path / "runs"
    n_prompt = len(f"[system]{SQA_SYS}[user]q1?[model]")
    D.write_jsonl(
        str(runs / "run_simpleqa.jsonl"),
        [
            {
                "set": "simpleqa",
                "idx": 1,
                "prompt": "q1?",
                "content": "Paris",
                "reasoning": "think",
                "finish": "stop",
            },
            {
                "set": "simpleqa",
                "idx": 2,
                "prompt": "q2?",
                "content": "",
                "reasoning": "loop loop loop",
                "finish": "length",
            },
            {
                "set": "simpleqa",
                "idx": 3,
                "prompt": "q3?",
                "content": "x",
                "reasoning": "",
                "finish": "stop",
            },
        ],
    )
    D.write_jsonl(str(runs / "run_triviaqa.jsonl"), [])
    full = len("<think>think</think>Paris<end>")
    D.write_jsonl(
        str(dump / "meta.jsonl"),
        [
            {
                "set": "simpleqa",
                "idx": 1,
                "cls": "right",
                "n_prompt": n_prompt,
                "n_gen": full,
            },
            {
                "set": "simpleqa",
                "idx": 2,
                "cls": "capped",
                "n_prompt": n_prompt,
                "n_gen": 12,
            },  # cut inside the thinking
            {
                "set": "simpleqa",
                "idx": 3,
                "cls": "wrong",
                "n_prompt": n_prompt + 1,
                "n_gen": 3,
            },  # a different prompt
            {"set": "refusal", "idx": 9, "cls": "refused", "n_prompt": 5, "n_gen": 5},
        ],
    )  # no reply on record
    items, metas, rep = D.replay_items(tok, str(dump), str(runs))
    assert rep == {"kept": 2, "no_source": 1, "prompt_differs": 1, "reply_short": 0}
    assert [m["cls"] for m in metas] == ["right", "capped"]
    assert [len(ids) - n for ids, n in items] == [full, 12] and all(
        n == n_prompt for _ids, n in items
    )
    assert "".join(map(chr, items[1][0][n_prompt:])) == "<think>loop "
    assert (
        len(D.replay_items(tok, str(dump), str(runs), max_len=n_prompt + 4)[0][0][0])
        == n_prompt + 4
    )


def test_replay_items_rebuild_the_real_dump_token_for_token_in_length():
    """On this box: the transformers chat template gives exactly the prompt and reply lengths llama.cpp replayed."""
    hf = os.path.join(_SCRATCH, "lora", "hf", "Inkling-2-Mini")
    if not (
        os.path.exists(os.path.join(D.REPLAY_DUMP, "meta.jsonl"))
        and os.path.exists(hf)
        and os.path.exists(D.STOCK_RUNS)
    ):
        pytest.skip(
            "the loopmsg dump, the stock runs or the tokenizer are not on this box"
        )
    from transformers import AutoTokenizer

    _items, metas, rep = D.replay_items(AutoTokenizer.from_pretrained(hf))
    assert rep["prompt_differs"] == 0 and rep["reply_short"] == 0 and rep["kept"] >= 60
    assert {"right", "wrong", "abstain", "capped"} <= {m["cls"] for m in metas}


def test_smoke_verdict_fails_over_the_memory_cap(tmp_path, capsys):
    ok = [{"peak_gib": 20.0, "tok_s": 100.0}, {"peak_gib": 20.5, "tok_s": 120.0}]
    (tmp_path / "run").mkdir()
    T.smoke_verdict(ok, str(tmp_path / "run"))
    assert (
        "110 tok/s, peak 20.50 GiB" in capsys.readouterr().out
        and not (tmp_path / "run").exists()
    )
    with pytest.raises(SystemExit, match="SMOKE FAILED"):
        T.smoke_verdict([{"peak_gib": 22.0, "tok_s": 50.0}], str(tmp_path / "run2"))


def test_repetition_rule_is_e17s():
    """Our copy of the rule must be the looptable's, or the coherent counts do not compare with E17."""
    src = os.environ.get(
        "LOOPTABLE_SPOT_LOOPS",
        str(_REPO_ROOT.parent / "looptable" / "depth" / "spot_loops.py"),
    )
    if not os.path.exists(src):
        pytest.skip("looptable worktree not on this box")
    import inspect

    def body(text):
        start = text.index("def is_repetition(text):")
        end = text.index("    return False", start) + len("    return False")
        return text[start:end]

    assert body(inspect.getsource(S)) == body(_Path(src).read_text(encoding="utf-8"))


# ---- export -------------------------------------------------------------------------------------------------------------
def test_a_relay_adapter_exports_under_checkpoint_names(model, tmp_path):
    pytest.importorskip("safetensors")
    _attach(model)
    try:
        loop_lora.save(
            model, str(tmp_path / "a.pt"), {"arm": "relay", "r": 4, "alpha": 8}
        )
    finally:
        loop_lora.detach(model)
    out = loop_lora.export_peft(
        _state(tmp_path / "a.pt"), str(tmp_path / "peft"), 4, 8, "base"
    )
    from safetensors.torch import load_file

    names = set(load_file(os.path.join(out, "adapter_model.safetensors")))
    assert "base_model.model.model.llm.layers.2.attn.wq_du.lora_A.weight" in names
    assert {n.split(".layers.")[1].split(".")[0] for n in names} == {
        "2",
        "3",
        "4",
        "5",
    }  # the tiny core
    _attach(model, targets="gate")
    try:
        loop_lora.save(
            model,
            str(tmp_path / "g.pt"),
            {"arm": "relay", "r": 4, "alpha": 8, "targets": "gate"},
        )
    finally:
        loop_lora.detach(model)
    with pytest.raises(ValueError):
        loop_lora.export_peft(
            _state(tmp_path / "g.pt"), str(tmp_path / "peft_g"), 4, 8, "base"
        )
