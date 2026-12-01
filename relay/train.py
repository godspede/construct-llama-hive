"""Train the relay adapter, resumable. It takes the GPU lock (HIVE_GPU_LOCK) itself (not with --fake).

  stage s1  A short safety probe and optional warm start (64 steps). Text: the stock model's own transcripts. Loss, from step
            0: KL(stock 3 loops || relay N loops) on the reply tokens, plus 0.25 x the message term on 64 sampled positions
            per sequence. The message term is state matching (its exact solution is "be pass 2 again"), so it only helps
            the adapter leave the broken start; KL is the objective.
  stage s2  "make extra loops useful". Task: answer-only items (the chains). Loss: answer NLL at N = 4, plus the same KL on
            two transcripts per step as a trust region. Both arms start from a zero adapter (no --init): `--arm relay` and
            the control `--arm pass2`, the same adapter budget on pass 2 of a 3-loop run, same data, steps and seed.

usage: python relay/train.py --stage s1 --run smoke --smoke                    (first GPU command: memory and speed at N = 5)
       python relay/train.py --stage s1 --run s1
       python relay/train.py --stage s2 --run s2_relay_0 --seed 0
       python relay/train.py --stage s2 --run s2_pass2_0 --seed 0 --arm pass2
       python relay/train.py --stage s1 --run fake --fake --max-steps 4        (CPU, tiny random model, random tokens)
Output under RELAY_ROOT\\runs\\<run>\\: ckpt.pt (every --save-every steps; a rerun continues from it), adapter.pt, train.json.
"""

import argparse
import json
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lora"))
import data as D  # noqa: E402
import hf_harness as H  # noqa: E402
import loop_lora  # noqa: E402
import relay as R  # noqa: E402

STAGES = {
    "s1": dict(lr=2e-4, epochs=4, steps=64, seqs=8, w_msg=0.25, w_kl=1.0),
    "s2": dict(lr=1e-4, epochs=2, steps=150, seqs=16, w_kl=1.0),
}
RANK, ALPHA = 8, 16
MAX_LEN = 640  # training text is cut here: the bench peaked at 20.9 of 21.5 GiB with 1024 padded tokens at L <= 256
BASE_TOKENS = (
    768  # padded tokens per micro-batch at 3 loops; fewer at more loops (token_budget)
)
MSG_POS = 64  # token positions per sequence the message loss is scored on
ANCHOR_SEQS = 2  # transcripts per stage-2 step for the KL trust region
GIB_CAP = 21.5


def tiny_model(seed=0, passes=3):
    """A small random Inkling 2 loop model for the CPU pipeline run and the tests. Like the real one where it matters here:
    the core (layers 2-5) spans two residual blocks, so a message mixes two states (the real bank: the state entering layer
    12 and the core output), and its last layer is a full-attention loop layer (the real 11 and 17); the rest slide."""
    from transformers.models.inkling2_loop import modeling_inkling2_loop as M
    from transformers.models.inkling2_loop.configuration_inkling2_loop import (
        Inkling2LoopTextConfig,
    )

    cfg = Inkling2LoopTextConfig(
        hidden_size=64,
        num_hidden_layers=8,
        vocab_size=300,
        unpadded_vocab_size=300,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        d_rel=4,
        rel_extent=16,
        sliding_window_size=16,
        n_layers_per_attn_res_block=2,
        n_routed_experts=8,
        num_experts_per_tok=2,
        intermediate_size=32,
        moe_intermediate_size=32,
        local_layer_ids=[0, 2, 4, 6],
        loop_config={
            "core_start": 2,
            "core_end": 6,
            "num_passes": passes,
            "gate_rank": 8,
            "is_varloop": False,
        },
    )
    torch.manual_seed(seed)
    model = M.Inkling2LoopForCausalLM(cfg).float()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.05)
        model.model.message_input.query.normal_(
            0, 1.0
        )  # zero queries would make every message the plain mean
    return model.eval()


def layer_calls(cfg, n):
    return cfg.num_hidden_layers + (n - 1) * (
        cfg.loop_layer_index_end - cfg.loop_layer_index_start
    )


def token_budget(cfg, n, base=None):
    """Padded tokens per micro-batch at n passes: the pilot's budget, scaled down by the extra layer calls kept for backward."""
    base = base or BASE_TOKENS
    return max(1, int(base * layer_calls(cfg, 3) / layer_calls(cfg, max(n, 3))))


def batch_at(data, step, seqs, seed):
    """The step's sequences: a pure function of (step, seed), so a resumed run sees the same order."""
    out = []
    for i in range(step * seqs, (step + 1) * seqs):
        epoch, j = divmod(i, len(data))
        perm = list(range(len(data)))
        random.Random(seed * 100003 + epoch).shuffle(perm)
        out.append(data[perm[j]])
    return out


def _dev(model):
    return next(model.parameters()).device


def teacher_rows(model, x, rows, pos):
    """Hidden rows of the stock model at 3 passes (adapter scale 0)."""
    st = model.loop_state
    st.scale = 0.0
    try:
        with torch.no_grad():
            return R.hidden(model, x, 3)[rows, pos]
    finally:
        st.scale = 1.0


def loss_s1(model, relay, mb, n, pad, w_msg, w_kl, seed=0):
    x, mask, (rows, pos, _tgt) = R.pad_batch(mb, pad, _dev(model))
    h_t = teacher_rows(model, x, rows, pos)
    relay.reset()
    if w_msg:
        relay.loss_idx = R.sample_positions(mask, MSG_POS, seed)
    h = R.hidden(model, x, n, relay)
    msg = (
        torch.stack(relay.loss_terms).mean()
        if relay.loss_terms
        else torch.zeros((), device=x.device)
    )
    relay.reset()
    loss, parts = w_msg * msg, {"msg": msg.item()}
    kl = R.kl_rows(model, h_t, h[rows, pos]).mean()
    loss, parts["kl"] = loss + w_kl * kl, kl.item()
    return loss, parts


def loss_task(model, mb, n, pad):
    x, _mask, (rows, pos, tgt) = R.pad_batch(mb, pad, _dev(model))
    nll = H._head_nll(model, R.hidden(model, x, n)[rows, pos], tgt).mean()
    return nll, {"nll": nll.item()}


def loss_anchor(model, mb, n, pad, w_kl):
    x, _mask, (rows, pos, _tgt) = R.pad_batch(mb, pad, _dev(model))
    h_t = teacher_rows(model, x, rows, pos)
    kl = R.kl_rows(model, h_t, R.hidden(model, x, n)[rows, pos]).mean()
    return w_kl * kl, {"kl": kl.item()}


def train(
    model,
    pad,
    stage,
    arm,
    text,
    task,
    run_dir,
    ns=(4, 5),
    rank=RANK,
    alpha=ALPHA,
    targets="attn",
    init=None,
    epochs=None,
    max_steps=None,
    seed=0,
    save_every=10,
    batch_tokens=None,
    log=print,
    **override,
):
    """text: [(ids, n_prompt)] transcripts; task: the same for stage s2's answer-only items. Returns the per-step stats.
    override: any STAGES key (w_msg, w_kl, lr, seqs). An explicit `epochs` lifts the stage's default step cap."""
    cfgS = dict(STAGES[stage], **override)
    if epochs:
        cfgS["epochs"] = epochs
    elif max_steps is None:
        max_steps = cfgS["steps"]
    if arm == "pass2":
        ns = (3,)
    os.makedirs(run_dir, exist_ok=True)
    ck, ad, tj = (
        os.path.join(run_dir, f) for f in ("ckpt.pt", "adapter.pt", "train.json")
    )
    torch.manual_seed(
        seed
    )  # the adapter's A matrices are drawn at attach: the seed fixes the run
    loop_lora.attach(model, arm, r=rank, lora_alpha=alpha, targets=targets)
    relay = R.Relay(model)
    tcfg = R.text_model(model).config
    try:
        if init:
            loop_lora.load(model, init)
        params = loop_lora.trainable(model)
        opt = torch.optim.AdamW(params, lr=cfgS["lr"], weight_decay=0.0)
        main = text if stage == "s1" else task
        seqs = cfgS["seqs"]
        n_steps = cfgS["epochs"] * -(-len(main) // seqs)
        if max_steps is not None:
            n_steps = min(n_steps, max_steps)
        warm = max(1, n_steps // 10)
        start, stats = 0, []
        if os.path.exists(ck):
            blob = torch.load(ck, map_location="cpu")
            mods = loop_lora.lora_modules(model)
            for k, v in blob["state"].items():
                name, attr = k.rsplit(".", 1)
                getattr(mods[name], attr).data.copy_(v)
            opt.load_state_dict(blob["opt"])
            start, stats = blob["step"], blob["stats"]
            log(f"resumed at step {start}/{n_steps}")
        meta = {
            "stage": stage,
            "arm": arm,
            "r": rank,
            "alpha": alpha,
            "targets": targets,
            "ns": list(ns),
            "seed": seed,
        }

        def state():
            return {
                n + "." + k: getattr(m, k).detach().cpu().clone()
                for n, m in loop_lora.lora_modules(model).items()
                for k in ("lora_A", "lora_B")
            }

        def checkpoint(step):
            tmp = ck + ".tmp"
            torch.save(
                {
                    "state": state(),
                    "opt": opt.state_dict(),
                    "step": step,
                    "stats": stats,
                    "meta": meta,
                },
                tmp,
            )
            os.replace(tmp, ck)

        model.train()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        try:
            for step in range(start, n_steps):
                t0 = time.time()
                for g in opt.param_groups:
                    g["lr"] = cfgS["lr"] * min(1.0, (step + 1) / warm)
                n = ns[step % len(ns)]
                budget = token_budget(tcfg, n, batch_tokens)
                batch = batch_at(main, step, seqs, seed)
                agg, ntok = {}, 0
                # N stays set through backward: gradient checkpointing reruns the layers there, and the relay gate reads N
                with R.passes(model, n):
                    for mb in H.micro_batches(batch, budget):
                        if stage == "s1":
                            loss, parts = loss_s1(
                                model,
                                relay,
                                mb,
                                n,
                                pad,
                                cfgS["w_msg"],
                                cfgS["w_kl"],
                                seed * 100003 + step,
                            )
                        else:
                            loss, parts = loss_task(model, mb, n, pad)
                        (loss * len(mb) / seqs).backward()
                        for k, v in parts.items():
                            agg[k] = agg.get(k, 0.0) + v * len(mb) / seqs
                        ntok += sum(len(i[0]) for i in mb)
                    if (
                        stage == "s2" and text
                    ):  # the trust region: stay close to stock 3 loops on ordinary text
                        for mb in H.micro_batches(
                            batch_at(text, step, ANCHOR_SEQS, seed + 1), budget
                        ):
                            loss, parts = loss_anchor(model, mb, n, pad, cfgS["w_kl"])
                            (loss * len(mb) / ANCHOR_SEQS).backward()
                            agg["kl"] = (
                                agg.get("kl", 0.0) + parts["kl"] * len(mb) / ANCHOR_SEQS
                            )
                            ntok += sum(len(i[0]) for i in mb)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                dt = time.time() - t0
                s = {
                    "step": step,
                    "n": n,
                    **{k: round(v, 5) for k, v in agg.items()},
                    "tok_s": round(ntok / dt, 1),
                    "s": round(dt, 2),
                    "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)
                    if torch.cuda.is_available()
                    else 0,
                }
                stats.append(s)
                log(s)
                if (step + 1) % save_every == 0 and step + 1 < n_steps:
                    checkpoint(step + 1)
        finally:
            model.gradient_checkpointing_disable()
            model.eval()
        loop_lora.save(model, ad, meta)
        with open(tj, "w", encoding="utf-8", newline="\n") as f:
            json.dump(
                {"meta": meta, "params": loop_lora.n_params(model), "steps": stats},
                f,
                indent=1,
            )
        if os.path.exists(ck):
            os.remove(ck)
        return stats
    finally:
        relay.remove()
        loop_lora.detach(model)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=tuple(STAGES), required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--arm", choices=("relay", "pass2"), default="relay")
    ap.add_argument(
        "--ns",
        help="loop counts trained at; default 4,5 for s1 and 4 for s2 (pre-registered: N = 4 is the primary)",
    )
    ap.add_argument(
        "--w-msg",
        type=float,
        help="s1: weight of the message term (default 0.25; 0 = KL only)",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="2 steps at N = 5 on the longest transcripts; prints tok/s and peak GiB, keeps nothing. Run first.",
    )
    ap.add_argument("--rank", type=int, default=RANK)
    ap.add_argument("--targets", default="attn", choices=("attn", "gate", "attn+gate"))
    ap.add_argument("--init")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task-file", default=os.path.join(D.DATA, "chains_train.jsonl"))
    ap.add_argument("--text-file", default=os.path.join(D.DATA, "transcripts.jsonl"))
    ap.add_argument("--out", default=os.path.join(D.RELAY_ROOT, "runs"))
    ap.add_argument(
        "--fake",
        action="store_true",
        help="tiny random model and random tokens on the CPU",
    )
    a = ap.parse_args(argv)
    ns = tuple(int(x) for x in (a.ns or ("4,5" if a.stage == "s1" else "4")).split(","))
    run_dir = os.path.join(a.out, a.run)
    if os.path.exists(os.path.join(run_dir, "adapter.pt")):
        print(f"{run_dir}\\adapter.pt exists; nothing to do")
        return
    kw = dict(
        ns=ns,
        rank=a.rank,
        alpha=2 * a.rank,
        targets=a.targets,
        init=a.init,
        epochs=a.epochs,
        max_steps=a.max_steps,
        seed=a.seed,
        save_every=a.save_every,
        log=lambda s: print(f"[{a.run}] {s}", flush=True),
    )
    if a.w_msg is not None:
        kw["w_msg"] = a.w_msg
    if a.smoke:
        kw.update(ns=(5,), max_steps=2, epochs=None, init=None)
    if a.fake:
        model = tiny_model()
        stats = train(
            model,
            0,
            a.stage,
            a.arm,
            D.fake_items(24, 1),
            D.fake_items(24, 2),
            run_dir,
            batch_tokens=96,
            **kw,
        )
        return smoke_verdict(stats, run_dir) if a.smoke else None
    from pilot_common import HF_DIR, GpuLock

    with GpuLock(owner=f"looprelay train {a.run}"):
        model, tok = H.load(HF_DIR)
        task = D.encode_file(tok, a.task_file, "task") if a.stage == "s2" else []
        if a.smoke:  # the worst case for memory: every sequence at the cut. The replayed transcripts are eval text, so
            #              they serve only here, where nothing is kept; no training text has to exist yet.
            text = sorted(
                D.replay_items(tok, max_len=MAX_LEN)[0], key=lambda it: -len(it[0])
            )[: STAGES[a.stage]["seqs"]]
        else:
            text = D.encode_file(
                tok, a.text_file, "transcript", max_len=MAX_LEN, split="train"
            )
        if not text or (a.stage == "s2" and not task):
            raise SystemExit(
                "no training data: run relay/data.py chains and relay/data.py transcripts first"
            )
        print(
            f"{len(text)} transcripts (longest {max(len(i[0]) for i in text)} tokens), {len(task)} task items",
            flush=True,
        )
        stats = train(
            model, tok.pad_token_id, a.stage, a.arm, text, task, run_dir, **kw
        )
        if a.smoke:
            smoke_verdict(stats, run_dir)


def smoke_verdict(stats, run_dir):
    """Print the smoke's speed and memory, remove its adapter, and exit non-zero when the peak is over the cap."""
    import shutil

    peak, tok_s = (
        max(s["peak_gib"] for s in stats),
        sum(s["tok_s"] for s in stats) / len(stats),
    )
    shutil.rmtree(run_dir, ignore_errors=True)
    print(
        f"SMOKE: N = 5, {len(stats)} steps, {tok_s:.0f} tok/s, peak {peak:.2f} GiB (cap {GIB_CAP})",
        flush=True,
    )
    if peak > GIB_CAP:
        raise SystemExit(
            f"SMOKE FAILED: peak {peak:.2f} GiB is over {GIB_CAP}; lower BASE_TOKENS or MAX_LEN before any run"
        )


if __name__ == "__main__":
    main()
