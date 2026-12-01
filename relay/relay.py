"""The relay (middle-trip) machinery for Inkling 2 Mini in transformers: run the core N times, tap and edit the cross-pass
messages, and compute the relay losses.

Passes are 0-based here: pass 0 has no message; pass p >= 1 "consumes" the message built from pass p-1. A middle trip
(relay pass) is 2 <= p < N-1, i.e. passes 3..N-1 of N; `loop_lora.relay_pass` is the one definition. At N = 3 there is none.

Relay(model)         hooks on the text model: counts the consuming pass, records messages, edits the messages a relay pass
                     reads (wire | blend | offset), can stop the forward before the last pass
passes(model, n)     context manager: config.loop_num_passes = n for the block
hidden(...)          last_hidden_state at n passes (None when stopped before the last pass)
pad_batch(...)       right-padded ids, the real-token mask, and the rows that predict the reply tokens
msg_pair_loss, msg_resid, kl_rows, top1_rows, lens_top1   the losses and diagnostics

What a message is (verified in modeling_inkling2_loop.py, `Inkling2LoopMessageAttentionResidual`, and by the loopmsg dump's
info.json, n_items = 2): per token, a softmax mix of exactly TWO RMS-normalised vectors of the previous pass, the state
entering the second core block (layer 12) and the core's output. So matching all 48 messages after a pass to pass 2's pins
both vectors: the message loss is state matching, and its only exact solution is "be pass 2 again". It is a warm-start aid,
never a goal.
"""

import contextlib
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lora")
)
import loop_lora  # noqa: E402

HEAD_CHUNK = 256


class StopForward(Exception):
    """Raised by the message hook to end a forward before the last pass (the message loss needs nothing after it)."""


def text_model(model):
    tm = model.model
    return getattr(tm, "language_model", tm)


@contextlib.contextmanager
def passes(model, n):
    cfg = text_model(model).config
    old = cfg.loop_num_passes
    cfg.loop_num_passes = n
    try:
        yield
    finally:
        cfg.loop_num_passes = old


class Relay:
    """One per model. All switches are plain attributes; `reset()` puts every one back to "do nothing".

    mode        None | "wire" | "blend" | "offset": what a relay pass reads instead of the fresh message m(x_{p-1})
                wire    the message pass 2 read, m(x1): the pass is then loop 2 again, exactly (the trivial solution, by wire)
                blend   m(x1) + t * (m(x_{p-1}) - m(x1)); t = 0 is wire, t = 1 is stock
                offset  m(x_{p-1}) - offset[layer]  (offset [n_core, 4, H]: the "pass flag" preview)
    edit_passes None = the relay passes of the current N; or an explicit set of 0-based passes (for the puzzle checks at N = 3)
    pos_from    edit only positions >= pos_from of this forward (None = all)
    pos_to      edit only positions < pos_to (None = all)
    record      keep the raw messages: msgs[p] = [n_core tensors [B, L, 4, H]], the message pass p consumes
    states      with record: the core output of each pass, states[p] (eval only)
    loss_idx    (rows, pos) index tensors of sampled token positions; when set, every message consumed by a pass p >= 3 is
                scored there against the one pass 2 consumes (the message pass 3 normally receives) and the terms land in
                `loss_terms`. Only the sampled rows are kept, so the loss costs megabytes, not gigabytes.
    stop_last   end the forward when the last pass asks for its first message, after scoring all of that pass's messages
    """

    def __init__(self, model):
        self.model = model
        self.tm = tm = text_model(model)
        cfg = tm.config
        self.n_core = cfg.loop_layer_index_end - cfg.loop_layer_index_start
        self.reset()
        self.hooks = [
            tm.register_forward_pre_hook(self._start),
            tm.message_input.register_forward_hook(self._on_msg),
            tm.layers[cfg.loop_layer_index_end - 1].register_forward_hook(
                self._on_core_out
            ),
        ]

    def reset(self):
        self.mode, self.t, self.offset, self.edit_passes, self.pos_from, self.pos_to = (
            None,
            1.0,
            None,
            None,
            None,
            None,
        )
        self.record, self.loss_idx, self.stop_last = False, None, False
        self.p, self.msgs, self.states, self.base, self.loss_terms, self.tgt = (
            0,
            {},
            [],
            {},
            [],
            [],
        )

    def remove(self):
        for h in self.hooks:
            h.remove()

    # ---- hooks ------------------------------------------------------------------------------------------------------
    def _start(self, _mod, _args):
        self.p, self.msgs, self.states, self.base, self.loss_terms, self.tgt = (
            0,
            {},
            [],
            {},
            [],
            [],
        )

    def _on_core_out(self, _mod, _args, out):
        if self.record and not torch.is_grad_enabled():
            self.states.append(out)

    def _edits(self, p, n):
        return (
            p in self.edit_passes
            if self.edit_passes is not None
            else loop_lora.relay_pass(p, n)
        )

    def _on_msg(self, mod, args, out):
        blocks, final, layer = args
        n = self.tm.config.loop_num_passes
        if layer == 0:
            self.p += 1
        p = self.p
        last = p == n - 1
        if self.stop_last and last and p >= 3:
            # the last pass's messages depend only on the pass before it: score all of them now and stop
            for li in range(self.n_core):
                m = mod.forward(blocks, final, li)
                self._keep(p, li, m)
            raise StopForward()
        self._keep(p, layer, out)
        if self.mode in ("wire", "blend") and p == 1:
            self.base[layer] = out
        if self.mode is None or not self._edits(p, n):
            return None
        if self.mode == "wire":
            new = self.base[layer]
        elif self.mode == "blend":
            new = self.base[layer] + self.t * (out - self.base[layer])
        elif self.mode == "offset":
            new = out - self.offset[layer].to(out.dtype).to(out.device)
        else:
            raise ValueError(f"unknown relay mode {self.mode}")
        if self.pos_from is not None or self.pos_to is not None:
            idx = torch.arange(out.shape[1], device=out.device)
            keep = (idx >= (self.pos_from or 0)) & (
                idx < (out.shape[1] if self.pos_to is None else self.pos_to)
            )
            new = torch.where(keep[None, :, None, None], new, out)
        return new

    def _keep(self, p, layer, m):
        if self.record:
            self.msgs.setdefault(p, []).append(m.detach() if p <= 2 else m)
        if self.loss_idx is not None:
            rows, pos = self.loss_idx
            if p == 2:
                self.tgt.append(m[rows, pos].detach())
            elif p >= 3:
                self.loss_terms.append(msg_pair_loss(m[rows, pos], self.tgt[layer]))


def hidden(model, x, n, relay=None, stop_last=False):
    """The text model's last hidden state [B, L, H] with the core run n times; None when `stop_last` ended it early."""
    if relay is not None:
        relay.stop_last = stop_last
    try:
        with passes(model, n):
            return text_model(model)(input_ids=x, use_cache=False).last_hidden_state
    except StopForward:
        return None
    finally:
        if relay is not None:
            relay.stop_last = False


# ---- batches ------------------------------------------------------------------------------------------------------------
def pad_batch(items, pad_id, device):
    """items: [(ids, n_prompt)] -> x [B, L] right padded (causal, so no mask is needed), mask [B, L] of real tokens, and
    (rows, pos, tgt): the positions that predict the reply tokens ids[n_prompt:] and those tokens."""
    L = max(len(ids) for ids, _ in items)
    x = torch.full((len(items), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(items), L), dtype=torch.bool)
    rows, pos, tgt = [], [], []
    for b, (ids, n_prompt) in enumerate(items):
        x[b, : len(ids)] = torch.tensor(ids)
        mask[b, : len(ids)] = True
        n = len(ids) - n_prompt
        rows += [b] * n
        pos += range(n_prompt - 1, len(ids) - 1)
        tgt += ids[n_prompt:]

    def t(v):
        return torch.tensor(v, dtype=torch.long, device=device)

    return x.to(device), mask.to(device), (t(rows), t(pos), t(tgt))


# ---- losses and diagnostics ---------------------------------------------------------------------------------------------
def sample_positions(mask, k, seed):
    """Up to k real token positions per row of mask [B, L], drawn without replacement: (rows, pos). A pure function of the
    seed, so a resumed run scores the same positions."""
    g = torch.Generator().manual_seed(seed)
    rows, pos = [], []
    for b in range(mask.shape[0]):
        idx = mask[b].nonzero()[:, 0].cpu()
        if len(idx) > k:
            idx = idx[torch.randperm(len(idx), generator=g)[:k]].sort().values
        rows.append(torch.full_like(idx, b))
        pos.append(idx)
    return torch.cat(rows).to(mask.device), torch.cat(pos).to(mask.device)


def msg_pair_loss(m, target, eps=1e-8):
    """Message consistency: (1 - cos) + relative squared error, per sampled token and input (q, k, v, mlp), averaged.
    m, target [K, 4, H]. Zero exactly when the pass after would read what pass 3 normally reads there."""
    m, target = m.float(), target.float()
    cos = F.cosine_similarity(m, target, dim=-1, eps=eps)
    rel = (m - target).pow(2).sum(-1) / target.pow(2).sum(-1).clamp_min(eps)
    return ((1 - cos) + rel).mean()


def msg_resid(m, m3, m2, mask):
    """How far a message is from the one pass 3 normally reads (m3), in units of the distance between m3 and the message
    pass 2 reads (m2): rms|m - m3| / rms|m3 - m2| over the real tokens. 0 = the finaliser is fed exactly what it was trained
    on; 1 = as wrong as feeding it pass 2's message, which is known to give the 2-loop model. All [.., B, L, 4, H]."""
    w = mask[..., None, None].to(torch.float32)
    num = ((m.float() - m3.float()).pow(2) * w).sum()
    den = ((m3.float() - m2.float()).pow(2) * w).sum()
    return (num / den.clamp_min(1e-12)).sqrt().item()


def _logp(model, h):
    return F.log_softmax(model.logit_softcap(model.lm_head(h).float()), -1)


def kl_rows(model, h_teacher, h_student):
    """KL(teacher || student) per row [N] from hidden rows [N, H]; chunked and checkpointed like the pilot's NLL head."""
    from torch.utils.checkpoint import checkpoint

    def f(hs, ht):
        with torch.no_grad():
            lt = _logp(model, ht)
        return (lt.exp() * (lt - _logp(model, hs))).sum(-1)

    if h_student.shape[0] == 0:
        return h_student.new_zeros(0, dtype=torch.float32)
    return torch.cat(
        [
            checkpoint(
                f,
                h_student[i : i + HEAD_CHUNK],
                h_teacher[i : i + HEAD_CHUNK],
                use_reentrant=False,
            )
            for i in range(0, h_student.shape[0], HEAD_CHUNK)
        ]
    )


@torch.no_grad()
def top1_rows(model, h):
    """The head's argmax per hidden row [N]."""
    return (
        torch.cat(
            [
                model.logit_softcap(
                    model.lm_head(h[i : i + HEAD_CHUNK]).float()
                ).argmax(-1)
                for i in range(0, h.shape[0], HEAD_CHUNK)
            ]
        )
        if h.shape[0]
        else h.new_zeros(0, dtype=torch.long)
    )


@torch.no_grad()
def lens_top1(model, msg_rows, tgt):
    """Message lens (loopmsg MSG_LENS): decode message rows [N, 4, H] through the final norm and the head; the share of rows
    whose top-1 is the token the model wrote next, per input [4]. A loop-2-like message decodes less often than a final one."""
    tm = text_model(model)
    dtype = model.lm_head.weight.dtype
    hits = torch.zeros(msg_rows.shape[1])
    for i in range(0, msg_rows.shape[0], HEAD_CHUNK):
        h = tm.norm(msg_rows[i : i + HEAD_CHUNK]).to(dtype)
        top = model.logit_softcap(model.lm_head(h).float()).argmax(-1)  # [n, 4]
        hits += (top == tgt[i : i + HEAD_CHUNK, None]).float().sum(0).cpu()
    return (hits / max(1, msg_rows.shape[0])).tolist()
