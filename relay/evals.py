"""Relay evals on the transformers model, all scored by program. Each command takes the GPU lock (HIVE_GPU_LOCK) itself
(not with --fake). The pre-registered rules each number decides are stated where it is computed (deep_acc, primary_verdict).

  chains   Answer-only chains by depth. With no adapter it is the depth dial (stock at 3, 4, 5 loops) and the only
           zero-training preview of usefulness (the wire, the blend sweep and the flag relay at 4 loops, scored on answer
           NLL). With adapters: each at its loop counts, and each relay adapter again with the wire on (the middle trip
           reads pass 2's message): if its accuracy holds there, its gain does not come from reading a newer draft.
  puzzle   Message statistics at 4 loops, no adapter, on the transcripts loopmsg replayed for MSGSTAT (rebuilt from the
           stock replies on record; nothing is generated): MSGSTAT's cosines recomputed in transformers, the same by
           position, how much of m3 - m2 is one constant vector and how few directions hold it (against the message's own
           spectrum), the two switch tests as shares, and the message lens. Writes flag.pt for the flag arms.
  preview  Teacher-forced arms on the other half of those transcripts, ranked by KL(stock 3 loops || arm): stock 4 and 5,
           the wire (must equal stock 3), the blend sweep, the flag relay, and any trained adapters.

usage: python relay/evals.py chains  [--adapter NAME=PATH ...] [--pair A:B ...] [--primary relay0,relay1,relay2] [--per-depth 60]
       python relay/evals.py puzzle  [--cls capped]
       python relay/evals.py preview [--adapter NAME=PATH ...]
       add --fake to run any of them on the tiny random model on the CPU
Results land in RELAY_ROOT\\results\\<cmd>.json; the table is printed.
"""

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lora"))
import data as D  # noqa: E402
import hf_harness as H  # noqa: E402
import loop_lora  # noqa: E402
import relay as R  # noqa: E402
import train as T  # noqa: E402

BUCKETS = (
    (0, 1),
    (1, 8),
    (8, 64),
    (64, 640),
    (640, 10**9),
)  # token positions; the first token has no cache at all
TRAINED_LEN = T.MAX_LEN  # KL is also split at the length training text is cut to
BLEND_T = (0.25, 0.5, 0.75)
MAX_NEW = 12
EVAL_TOKENS = 1024
EVAL_MAX_LEN = 1024
EVAL_MICRO_BATCH_TOKENS = 2048


class Mean:
    """Weighted running means by key."""

    def __init__(self):
        self.s, self.w = {}, {}

    def add(self, key, value, weight=1.0):
        self.s[key] = self.s.get(key, 0.0) + float(value) * weight
        self.w[key] = self.w.get(key, 0.0) + weight

    def get(self):
        return {k: self.s[k] / self.w[k] for k in self.s if self.w[k] > 0}


def _dev(model):
    return next(model.parameters()).device


def _cos(a, b, mask):
    c = F.cosine_similarity(a.float(), b.float(), dim=-1)
    while mask.dim() < c.dim():
        mask = mask[..., None]
    w = mask.expand_as(c).to(c.dtype)
    return ((c * w).sum() / w.sum().clamp_min(1)).item(), w.sum().item()


@torch.no_grad()
def run(model, relay, x, n, **switches):
    """One recorded forward at n passes with the relay switches given. Returns (hidden, msgs, states)."""
    relay.reset()
    relay.record = True
    for k, v in switches.items():
        setattr(relay, k, v)
    h = R.hidden(model, x, n, relay)
    msgs, states = relay.msgs, relay.states
    relay.reset()
    return h, msgs, states


@torch.no_grad()
def n3_gate(model, x, base_h3):
    """Largest |difference| at 3 loops between the attached model and `base_h3`, the hidden state of the same model taken
    BEFORE the adapter was attached. Must be exactly 0 for a relay adapter. (Comparing against the attached model at scale 0
    would compare two runs that both skip the adapter, and prove nothing.)"""
    return (R.hidden(model, x, 3).float() - base_h3.float()).abs().max().item()


# ---- puzzle -------------------------------------------------------------------------------------------------------------
def share(swap, base):
    """Where a swapped run sits between "nothing changed" (base) and "fully converted" (1): (swap - base) / (1 - base)."""
    return (swap - base) / max(1e-9, 1 - base)


def _rank_energy(rows, ks=(1, 4, 16, 64)):
    s = torch.linalg.svdvals(rows - rows.mean(0, keepdim=True)).pow(2)
    return {k: (s[:k].sum() / s.sum().clamp_min(1e-12)).item() for k in ks}


@torch.no_grad()
def puzzle(model, items, pad, batch_tokens=None, svd_rows=2048):
    """Stock model, no adapter. items: [(ids, n_prompt)]. Returns (stats, flag [n_core, 4, H]).
    Names are 1-based: m2, m3, m4 = the message pass 2, 3, 4 reads; x2, x3 = the core output of pass 2, 3."""
    relay = R.Relay(model)
    cfg = R.text_model(model).config
    n_core = relay.n_core
    m, flag_sum, flag_n, sq_sum = Mean(), None, 0.0, None
    svd = {li: {"diff": [], "ref": []} for li in sorted({0, n_core // 2, n_core - 1})}
    try:
        for mb in H.micro_batches(
            items, T.token_budget(cfg, 4, batch_tokens or EVAL_TOKENS)
        ):
            x, mask, (rows, pos, tgt) = R.pad_batch(mb, pad, _dev(model))
            _h, msgs, st = run(model, relay, x, 4)
            idx = torch.arange(x.shape[1], device=x.device)
            fs, qs = [], []
            for li in range(n_core):  # layer by layer: a whole stack would not fit
                a, b, c = msgs[1][li], msgs[2][li], msgs[3][li]
                for name, u, v in (("cos_m3_m2", b, a), ("cos_m4_m3", c, b)):
                    val, w = _cos(u, v, mask)
                    m.add(name, val, w)
                    for lo, hi in BUCKETS:
                        val, w = _cos(u, v, mask & (idx >= lo)[None] & (idx < hi)[None])
                        m.add(f"{name}@{lo}-{min(hi, 9999)}", val, w)
                m.add("resid_m4", R.msg_resid(c, b, a, mask), mask.sum().item())
                d = (b.float() - a.float())[
                    mask
                ]  # [T, 4, H]: what tells pass 3 from pass 2
                fs.append(d.sum(0))
                qs.append(d.pow(2).sum((0, 2)))
                if li in svd and sum(r.shape[0] for r in svd[li]["diff"]) < svd_rows:
                    svd[li]["diff"].append(d.reshape(-1, d.shape[-1]).cpu())
                    svd[li]["ref"].append(
                        a.float()[mask].reshape(-1, d.shape[-1]).cpu()
                    )
            flag_sum = (
                torch.stack(fs) if flag_sum is None else flag_sum + torch.stack(fs)
            )
            sq_sum = torch.stack(qs) if sq_sum is None else sq_sum + torch.stack(qs)
            flag_n += mask.sum().item()
            for name, u, v in (
                ("cos_x3_x2", st[2], st[1]),
                ("cos_x4_x3", st[3], st[2]),
            ):
                val, w = _cos(u, v, mask)
                m.add(name, val, w)
            # the switch tests, at 3 loops, scored on the second half of the shortest sequence
            p = min(len(ids) for ids, _ in mb) // 2
            late = mask & (idx >= p)[None]
            x2, x3 = st[1], st[2]
            _h, _m, s_a = run(
                model, relay, x, 3, mode="wire", edit_passes={2}, pos_from=p
            )  # late tokens read pass 2's message
            _h, _m, s_b = run(
                model, relay, x, 3, mode="wire", edit_passes={2}, pos_to=p
            )  # early tokens do: a pass-2 cache
            for name, u, v in (
                ("late_msg_swap_cos_x2", s_a[2], x2),
                ("cache_swap_cos_x3", s_b[2], x3),
                ("cache_swap_cos_x2", s_b[2], x2),
                ("late_cos_x3_x2", x3, x2),
            ):
                val, w = _cos(u, v, late)
                m.add(name, val, w)
            # the message lens on the last core layer: how often a message decodes to the token written next
            for p_, name in ((1, "lens_m2"), (2, "lens_m3"), (3, "lens_m4")):
                hit = R.lens_top1(model, msgs[p_][-1][rows, pos], tgt)
                for i, inp in enumerate(("q", "k", "v", "mlp")):
                    m.add(f"{name}_{inp}", hit[i], len(rows))
        flag = flag_sum / flag_n  # [n_core, 4, H]
        out = m.get()
        base = out[
            "late_cos_x3_x2"
        ]  # what either cosine reads when pass 3 stays pass 3 (to x2) ...
        # ... so both tests are shares of the way from "still pass 3" to "became pass 2" on the late tokens
        out["msg_share"] = share(
            out["late_msg_swap_cos_x2"], base
        )  # the token's own message, with a pass-3 cache
        out["cache_share"] = share(
            out["cache_swap_cos_x2"], base
        )  # a pass-2 cache, with the token's own message
        out["flag_mean_share"] = (
            (flag.pow(2).sum(-1) * flag_n / sq_sum.clamp_min(1e-12)).mean().item()
        )  # 1 = one constant vector
        for li, rows_ in svd.items():
            for kind in (
                "diff",
                "ref",
            ):  # ref: the message itself, the spectrum a "low rank" claim has to beat
                for k, v in _rank_energy(torch.cat(rows_[kind])[:svd_rows]).items():
                    out[
                        f"{'flag' if kind == 'diff' else 'ref'}_rank{k}_energy_l{li}"
                    ] = v
        return out, flag.to(torch.float32).cpu()
    finally:
        relay.remove()


# ---- preview ------------------------------------------------------------------------------------------------------------
def preview_arms(ns=(4, 5), flag=None, adapter=False, adapter_ns=None):
    """[(name, n, scale, switches)]. scale 0 = the base weights."""
    if adapter:
        return [(f"adapter@{n}", n, 1.0, {}) for n in (adapter_ns or ns)]
    arms = []
    for n in ns:
        arms.append((f"stock@{n}", n, 0.0, {}))
        arms.append((f"wire@{n}", n, 0.0, {"mode": "wire"}))
        arms += [(f"blend{t}@{n}", n, 0.0, {"mode": "blend", "t": t}) for t in BLEND_T]
        if flag is not None:
            arms.append((f"flag@{n}", n, 0.0, {"mode": "offset", "offset": flag}))
    return arms


@torch.no_grad()
def preview(model, items, pad, arms, batch_tokens=None):
    """Teacher-forced on stock transcripts. Per arm, over the reply tokens:
      kl, kl_early, kl_late   KL(stock 3 || arm); split at the length training text is cut to (640)
      agree, nll              top-1 agreement with stock 3; the NLL of the tokens stock wrote
      last_msg_resid          rms distance of the message the LAST pass reads from the one pass 3 normally reads, in units of
                              rms|m3 - m2|. 0 = the finaliser is fed what it was trained on; 1 = as far off as pass 2's own
                              message, which is known to give the 2-loop model. (A cosine cannot show this: m2 is 0.93.)
      mid_cos_x2              cosine of pass 3's output with pass 2's (1 = a no-op trip)
    The model must have a loop_state (attach "none" for a bare model)."""
    relay = R.Relay(model)
    cfg = R.text_model(model).config
    st = model.loop_state
    m = Mean()
    try:
        for mb in H.micro_batches(
            items,
            T.token_budget(cfg, max(a[1] for a in arms), batch_tokens or EVAL_TOKENS),
        ):
            x, mask, (rows, pos, tgt) = R.pad_batch(mb, pad, _dev(model))
            early = pos < TRAINED_LEN
            st.scale = 0.0
            h3, msgs3, _ = run(model, relay, x, 3)
            ref, top3 = h3[rows, pos], R.top1_rows(model, h3[rows, pos])
            m.add(("stock@3", "nll"), H._head_nll(model, ref, tgt).mean(), len(rows))
            for name, n, scale, sw in arms:
                st.scale = scale
                h, msgs, sts = run(model, relay, x, n, **sw)
                hr = h[rows, pos]
                kl = R.kl_rows(model, ref, hr)
                m.add((name, "kl"), kl.mean(), len(rows))
                for key, sel in (("kl_early", early), ("kl_late", ~early)):
                    if sel.any():
                        m.add((name, key), kl[sel].mean(), sel.sum().item())
                m.add(
                    (name, "agree"),
                    (R.top1_rows(model, hr) == top3).float().mean(),
                    len(rows),
                )
                m.add((name, "nll"), H._head_nll(model, hr, tgt).mean(), len(rows))
                for li in range(relay.n_core):
                    m.add(
                        (name, "last_msg_resid"),
                        R.msg_resid(msgs[n - 1][li], msgs3[2][li], msgs3[1][li], mask),
                        mask.sum().item(),
                    )
                if n >= 4:
                    val, w = _cos(sts[2], sts[1], mask)
                    m.add((name, "mid_cos_x2"), val, w)
        out = {}
        for (name, k), v in m.get().items():
            out.setdefault(name, {})[k] = v
        return out
    finally:
        st.scale = 1.0
        relay.remove()


# ---- chains -------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def decode(model, prefixes, n, max_new, stop_ids, pad, batch=32):
    """Greedy continuation at n passes without a cache (the prompts are short): [[new token ids]] in input order."""
    out = [None] * len(prefixes)
    order = sorted(range(len(prefixes)), key=lambda i: -len(prefixes[i]))
    for b0 in range(0, len(order), batch):
        idx = order[b0 : b0 + batch]
        seqs, new, live = (
            [list(prefixes[i]) for i in idx],
            [[] for _ in idx],
            [True] * len(idx),
        )
        for _ in range(max_new):
            L = max(len(s) for s in seqs)
            x = torch.full((len(seqs), L), pad, dtype=torch.long)
            for j, s in enumerate(seqs):
                x[j, : len(s)] = torch.tensor(s)
            h = R.hidden(model, x.to(_dev(model)), n)
            last = torch.stack([h[j, len(s) - 1] for j, s in enumerate(seqs)])
            top = R.top1_rows(model, last).tolist()
            for j, t in enumerate(top):
                if live[j]:
                    if t in stop_ids:
                        live[j] = False
                    else:
                        new[j].append(t)
                        seqs[j].append(t)
            if not any(live):
                break
        for j, i in enumerate(idx):
            out[i] = new[j]
    return out


@torch.no_grad()
def chains(
    model, items, n, pad, stop_ids, text_of, relay=None, switches=None, do_decode=True
):
    """items: [{k, prefix, target_ids, answer}]. Returns {depth: {acc, nll, n}, "ok": [per item]} at n passes: greedy answer-only
    accuracy (skipped with do_decode=False) and the teacher-forced NLL of the right answer, the finer measure.
    relay + switches: run with those message edits on the middle trips (the Relay's switches persist across forwards)."""
    if relay is not None:
        relay.reset()
        for k, v in (switches or {}).items():
            setattr(relay, k, v)
    try:
        m, oks = Mean(), []
        if do_decode:
            gens = decode(
                model, [it["prefix"] for it in items], n, MAX_NEW, stop_ids, pad
            )
            oks = [D.answer_ok(text_of(g), it["answer"]) for it, g in zip(items, gens)]
            for it, ok in zip(items, oks):
                m.add((it["k"], "acc"), ok)
        for mb in H.micro_batches(
            [
                (it["prefix"] + it["target_ids"], len(it["prefix"]), it["k"])
                for it in items
            ],
            EVAL_MICRO_BATCH_TOKENS,
        ):
            x, _mask, (rows, pos, tgt) = R.pad_batch(
                [(ids, np_) for ids, np_, _k in mb], pad, _dev(model)
            )
            nll = H._head_nll(model, R.hidden(model, x, n)[rows, pos], tgt)
            for b, (_ids, _np, k) in enumerate(mb):
                m.add((k, "nll"), nll[rows == b].sum())
    finally:
        if relay is not None:
            relay.reset()
    out = {}
    for (k, key), v in m.get().items():
        out.setdefault(str(k), {})[key] = v
    for k in list(out):
        out[k]["n"] = sum(it["k"] == int(k) for it in items)
    out["ok"] = oks  # per item, in input order: the pairs for McNemar
    return out


def chain_arms(flag=None, ns=(4, 5)):
    """The no-adapter arms: [(name, n, switches, do_decode)]. The edit arms are scored on NLL only."""
    arms = [("stock@3", 3, None, True)] + [(f"stock@{n}", n, None, True) for n in ns]
    arms.append(("wire@4", 4, {"mode": "wire"}, False))
    arms += [(f"blend{t}@4", 4, {"mode": "blend", "t": t}, False) for t in BLEND_T]
    if flag is not None:
        arms.append(("flag@4", 4, {"mode": "offset", "offset": flag}, False))
    return arms


def deep_acc(res, arm, items):
    """Accuracy on the pre-registered primary items: depths 4-6 (or every item of a set without depths, k = 0)."""
    deep = [i for i, it in enumerate(items) if it["k"] >= 4 or it["k"] == 0]
    ok = [res[arm]["ok"][i] for i in deep]
    return sum(ok) / max(1, len(ok)), ok


PRIMARY_MEAN, SEED0_MIN, WIRE_MIN = (
    0.10,
    0.05,
    0.05,
)  # pre-registered (amendment R1), fixed before any run: mean >= +0.10, seed 0 >= +0.05, relay - wire-on >= +0.05


def primary_verdict(diffs, wire_diffs=()):
    """The pre-registered stage-2 rule (amendment R1): seed 0 runs first and stops below +0.05; a pass needs a 3-seed mean
    >= +0.10 with every seed > 0, and a relay-minus-wire-on mean >= +0.05 (else the gain is fine-tuning).
    diffs: per seed, deep accuracy of the relay at 4 loops minus the pass-2 control's at 3.
    wire_diffs: per seed, the relay at 4 loops minus the same adapter with the wire on."""
    if len(diffs) == 1:
        return (
            "seed 0: run seeds 1 and 2"
            if diffs[0] >= SEED0_MIN
            else f"seed 0: stop (difference {diffs[0]:+.3f} < {SEED0_MIN})"
        )
    mean = sum(diffs) / len(diffs)
    if mean < PRIMARY_MEAN or min(diffs) <= 0:
        return f"fail: mean {mean:+.3f} (bar {PRIMARY_MEAN}), smallest seed {min(diffs):+.3f} (bar > 0)"
    if len(wire_diffs) != len(diffs):
        return f"pass on the control (mean {mean:+.3f}); the wire-on control is missing, so no claim about extra loops yet"
    wire = sum(wire_diffs) / len(wire_diffs)
    if wire < WIRE_MIN:
        return (
            f"fine-tuning, not extra loops: beats the control (mean {mean:+.3f}) but keeps its accuracy with the wire on "
            f"(relay - wire {wire:+.3f} < {WIRE_MIN})"
        )
    return (
        f"pass: mean {mean:+.3f} over the control, {wire:+.3f} over its own wire-on run"
    )


def chain_items(tok, rows):
    out = []
    for r in rows:
        prefix = D.answer_prefix(tok, r["messages"])
        out.append(
            {
                "k": r["k"],
                "prefix": prefix,
                "answer": r["answer"],
                "target_ids": tok(r["target"], add_special_tokens=False)["input_ids"],
            }
        )
    return out


def fake_chain_items(n, seed):
    out = []
    for i, (ids, n_prompt) in enumerate(D.fake_items(n, seed)):
        out.append(
            {
                "k": 1 + i % 6,
                "prefix": ids[:n_prompt],
                "target_ids": ids[n_prompt : n_prompt + 2],
                "answer": "7",
            }
        )
    return out


# ---- command line -------------------------------------------------------------------------------------------------------
def _table(rows, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r)
            + " |"
        )
    return "\n".join(lines)


def with_adapter(model, spec, x, fn):
    """spec NAME=PATH. Take the base model's 3-loop and 4-loop states on x, attach the adapter with the arm, rank and targets
    its file records, and check the gates before fn(meta) runs: a relay adapter must leave 3 loops exactly as they were,
    and any adapter must change the loop count it was trained at (a dead adapter passes every "do no harm" test)."""
    name, path = spec.split("=", 1)
    meta = torch.load(path, map_location="cpu")["meta"]
    n_live = meta["ns"][0]
    with torch.no_grad():
        base3, base_live = R.hidden(model, x, 3), R.hidden(model, x, n_live)
    loop_lora.attach(
        model,
        meta["arm"],
        r=meta["r"],
        lora_alpha=meta["alpha"],
        targets=meta.get("targets", "attn"),
    )
    try:
        loop_lora.load(model, path)
        gate = n3_gate(model, x, base3) if meta["arm"] == "relay" else None
        if gate not in (None, 0.0):
            raise SystemExit(
                f"{name}: the adapter changes the model at 3 loops (max |diff| {gate}); this must be exactly 0"
            )
        with torch.no_grad():
            live = (
                (R.hidden(model, x, n_live).float() - base_live.float())
                .abs()
                .max()
                .item()
            )
        if live == 0.0:
            raise SystemExit(
                f"{name}: the adapter changes nothing at {n_live} loops; it is not running"
            )
        return name, meta, fn(meta)
    finally:
        loop_lora.detach(model)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("puzzle", "preview", "chains"))
    ap.add_argument(
        "--text",
        default="replay",
        help="'replay' = the transcripts loopmsg replayed (default), or a transcripts.jsonl",
    )
    ap.add_argument(
        "--cls", help="replay only: keep one class (right, wrong, abstain, capped)"
    )
    ap.add_argument("--max-len", type=int, default=EVAL_MAX_LEN)
    ap.add_argument("--ns", default="4,5")
    ap.add_argument(
        "--adapter",
        action="append",
        default=[],
        help="NAME=PATH of an adapter.pt; repeat for several",
    )
    ap.add_argument(
        "--pair",
        action="append",
        default=[],
        help="chains: ARM:ARM to compare on depths 4-6, e.g. relay0@4:pass2_0@3",
    )
    ap.add_argument(
        "--primary",
        help="chains: the relay adapters' names, one per seed (e.g. relay0,relay1,relay2); each needs "
        "its control loaded as pass2<same suffix>. Adds the pairs and prints the pre-registered verdict.",
    )
    ap.add_argument("--per-depth", type=int, default=60)
    ap.add_argument("--chains-file", default=os.path.join(D.DATA, "chains_test.jsonl"))
    ap.add_argument("--out", default=os.path.join(D.RELAY_ROOT, "results"))
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args(argv)
    ns = tuple(int(v) for v in a.ns.split(","))
    os.makedirs(a.out, exist_ok=True)

    def transcripts(tok):
        """(the puzzle's half, the preview's half): disjoint, alternating, so both hold every class."""
        if tok is None:
            text = D.fake_items(12, 5)
        elif a.text == "replay":
            text, metas, rep = D.replay_items(tok, max_len=a.max_len)
            print(f"replay transcripts: {rep}", flush=True)
            if a.cls:
                text = [t for t, mt in zip(text, metas) if mt["cls"] == a.cls]
        else:
            text = D.encode_file(
                tok, a.text, "transcript", max_len=a.max_len, split="held"
            )
        if len(text) < 2:
            raise SystemExit("no transcripts to score")
        return text[0::2], text[1::2]

    def run_eval_command(model, tok):
        pad = 0 if tok is None else tok.pad_token_id
        flag_path = os.path.join(a.out, "flag.pt")
        flag = torch.load(flag_path) if os.path.exists(flag_path) else None
        bt = 96 if tok is None else None
        if a.cmd == "puzzle":
            res, flag = puzzle(
                model, transcripts(tok)[0], pad, bt
            )  # the flag comes from the half the preview never scores
            torch.save(flag, flag_path)
            print(_table(sorted(res.items()), ["statistic", "value"]))
        elif a.cmd == "preview":
            held = transcripts(tok)[1]
            loop_lora.attach(model, "none")
            try:
                res = preview(model, held, pad, preview_arms(ns, flag), bt)
            finally:
                loop_lora.detach(model)
            x = R.pad_batch(held[-2:], pad, _dev(model))[0]
            for spec in a.adapter:
                name, meta, r = with_adapter(
                    model,
                    spec,
                    x,
                    lambda meta: preview(
                        model,
                        held,
                        pad,
                        preview_arms(adapter=True, adapter_ns=meta["ns"]),
                        bt,
                    ),
                )
                res.update({f"{name}:{k}": v for k, v in r.items() if k != "stock@3"})
            cols = (
                "kl",
                "kl_early",
                "kl_late",
                "agree",
                "nll",
                "last_msg_resid",
                "mid_cos_x2",
            )
            print(
                _table(
                    [
                        (k, *(v.get(c, float("nan")) for c in cols))
                        for k, v in sorted(
                            res.items(), key=lambda kv: kv[1].get("kl", -1)
                        )
                    ],
                    ["arm", *cols],
                )
            )
        else:
            if tok is None:
                items, stop, text_of = (
                    fake_chain_items(12, 7),
                    {1},
                    lambda g: "7" if g and g[0] % 2 else "8",
                )
            else:
                rows, per = D.read_jsonl(a.chains_file), {}
                kept = []
                for r in rows:
                    per[r["k"]] = per.get(r["k"], 0) + 1
                    if per[r["k"]] <= a.per_depth:
                        kept.append(r)
                rows = kept
                items = chain_items(tok, rows)
                stop = {
                    tok.convert_tokens_to_ids("<|end_message|>"),
                    tok.eos_token_id,
                    *H._eos_ids(model),
                }

                def text_of(g):
                    return tok.decode(g, skip_special_tokens=True)

            relay = R.Relay(model)
            try:
                res = {
                    name: chains(model, items, n, pad, stop, text_of, relay, sw, dec)
                    for name, n, sw, dec in chain_arms(flag, ns)
                }
                longest = max(items, key=lambda it: len(it["prefix"]))
                x = torch.tensor([longest["prefix"]], device=_dev(model))
                for spec in a.adapter:

                    def chains_for_adapter(meta):
                        r = {
                            f"@{n}": chains(model, items, n, pad, stop, text_of, relay)
                            for n in meta["ns"]
                        }
                        if (
                            meta["arm"] == "relay"
                        ):  # the free control: same adapter, but the middle trip re-reads pass 2's message
                            r.update(
                                {
                                    f"@{n}+wire": chains(
                                        model,
                                        items,
                                        n,
                                        pad,
                                        stop,
                                        text_of,
                                        relay,
                                        {"mode": "wire"},
                                    )
                                    for n in meta["ns"]
                                }
                            )
                        return r

                    name, meta, r = with_adapter(model, spec, x, chains_for_adapter)
                    res.update({name + k: v for k, v in r.items()})
            finally:
                relay.remove()
            depths = sorted({k for v in res.values() for k in v if k != "ok"}, key=int)

            def cell(v, k):
                return (
                    f"{v[k]['acc']:.2f} " if "acc" in v[k] else ""
                ) + f"({v[k]['nll']:.2f})"

            for v in res.values():  # the pre-registered usefulness preview (P3): mean answer NLL on the primary items
                deep = [k for k in depths if int(k) >= 4 or int(k) == 0]
                v["deep_nll"] = sum(v[k]["nll"] * v[k]["n"] for k in deep) / max(
                    1, sum(v[k]["n"] for k in deep)
                )
            print(
                _table(
                    [
                        (arm, *(cell(v, k) for k in depths), v["deep_nll"])
                        for arm, v in res.items()
                    ],
                    ["arm: accuracy (answer NLL) at depth", *depths, "NLL, depths 4-6"],
                )
            )
            pairs, names = {}, a.primary.split(",") if a.primary else []
            wanted = [
                f"{nm}@4:{c}"
                for nm in names
                for c in (
                    nm.replace("relay", "pass2") + "@3",
                    nm + "@4+wire",
                    "stock@3",
                )
            ]
            for spec in a.pair + [w for w in wanted if w not in a.pair]:
                first, second = spec.split(":", 1)
                (acc_a, ok_a), (acc_b, ok_b) = (
                    deep_acc(res, first, items),
                    deep_acc(res, second, items),
                )
                b, c, p = D.mcnemar(ok_a, ok_b)
                pairs[spec] = {
                    "acc_first": acc_a,
                    "acc_second": acc_b,
                    "only_first": b,
                    "only_second": c,
                    "p": p,
                    "n": len(ok_a),
                }
                print(
                    f"depths 4-6: {first} {acc_a:.3f} vs {second} {acc_b:.3f} ({b} only first, {c} only second, n {len(ok_a)}; McNemar exact p = {p:.4f})"
                )
            res["pairs_deep"] = pairs
            if names:  # the relay adapters, one per seed, each against its control and its own wire-on run

                def diff(key):
                    return pairs[key]["acc_first"] - pairs[key]["acc_second"]

                res["primary"] = primary_verdict(
                    [diff(f"{nm}@4:{nm.replace('relay', 'pass2')}@3") for nm in names],
                    [diff(f"{nm}@4:{nm}@4+wire") for nm in names],
                )
                print("PRIMARY " + res["primary"])
        with open(
            os.path.join(a.out, a.cmd + ".json"), "w", encoding="utf-8", newline="\n"
        ) as f:
            json.dump(res, f, indent=1)

    if a.fake:
        return run_eval_command(T.tiny_model(), None)
    from pilot_common import HF_DIR, GpuLock

    with GpuLock(owner=f"looprelay evals {a.cmd}"):
        run_eval_command(*H.load(HF_DIR))


if __name__ == "__main__":
    main()
