"""The parity gate: does llama.cpp run the relay adapter the way transformers trained it? Takes gpu.lock itself.

Training and every teacher-forced eval run in transformers on the NVFP4 checkpoint. The 120-question screen runs in
llama.cpp on the IQ4_NL GGUF with a q8 KV cache, a converted adapter and the relay patch. Nothing has ever shown the two
agree with an adapter loaded (the pilot's one llama.cpp adapter check, runs/smoke/smoke.json, returned empty text). So no
screen result counts until this passes.

For each of 5 prompts (the same token ids on both sides), llama.cpp continues greedily for 16 tokens and reports its top-10
log-probabilities at every step; transformers then scores the same token path. Per arm:
  mismatch   mean |log p(llama.cpp) - log p(transformers)| over llama.cpp's top-10 tokens at every step
  top1       how often transformers' best token is the one llama.cpp chose
Arms: stock@3 and stock@4 (no adapter: the mismatch the two stacks have anyway) and adapter@4.
GATE (pre-registered, amendment R1): adapter@4 mismatch <= 1.5 x stock@4 mismatch + 0.05, and top1 >= stock@4's top1 - 0.10.

usage: python relay/parity.py --adapter RUNS\\X\\adapter.pt --lora RUNS\\X\\adapter.gguf [--passes 4] [--exe SERVER]
Writes RELAY_ROOT\\results\\parity.json; exits 1 when the gate fails.
"""

import argparse
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lora"))
import data as D  # noqa: E402

N_PROMPTS, N_NEW, TOP_K = 5, 16, 10
RATIO, SLACK, TOP1_DROP = 1.5, 0.05, 0.10


def parse_probs(resp):
    """A llama-server /completion reply -> [(chosen id, [(id, logprob), ...])], one entry per generated token. Needs the
    reply format that carries token ids (`completion_probabilities[i].id` and `.top_logprobs[j].id`)."""
    out = []
    for step in resp.get("completion_probabilities") or []:
        if (
            "id" not in step
            or "top_logprobs" not in step
            or any("id" not in t for t in step["top_logprobs"])
        ):
            raise ValueError(
                "this llama-server's n_probs reply has no token ids; parity needs a build whose "
                "completion_probabilities carry `id` and `top_logprobs`"
            )
        out.append(
            (step["id"], [(t["id"], t["logprob"]) for t in step["top_logprobs"]])
        )
    if not out:
        raise ValueError(
            "the reply has no completion_probabilities (was n_probs sent?)"
        )
    return out


def mismatch(rows, logp):
    """rows: parse_probs output for T steps; logp: transformers' log-probabilities [T][vocab] on the same path (anything
    indexable by [step][token id]). Returns (mean |difference| over the listed tokens, top-1 agreement, steps)."""
    diffs, agree = [], 0
    for t, (chosen, top) in enumerate(rows):
        row = logp[t]
        diffs += [abs(lp - float(row[i])) for i, lp in top]
        agree += int(max(range(len(row)), key=lambda i: float(row[i])) == chosen)
    return sum(diffs) / max(1, len(diffs)), agree / max(1, len(rows)), len(rows)


def gate(stock, adapter):
    """The pre-registered parity gate (R1): adapter@4 mismatch <= 1.5 x stock@4 + 0.05 and top1 >= stock@4 - 0.10.
    (ok, reason) from two {mismatch, top1} dicts at the same loop count."""
    limit = RATIO * stock["mismatch"] + SLACK
    if adapter["mismatch"] > limit:
        return (
            False,
            f"adapter mismatch {adapter['mismatch']:.4f} > {RATIO} x stock {stock['mismatch']:.4f} + {SLACK} = {limit:.4f}",
        )
    if adapter["top1"] < stock["top1"] - TOP1_DROP:
        return (
            False,
            f"adapter top-1 agreement {adapter['top1']:.3f} < stock {stock['top1']:.3f} - {TOP1_DROP}",
        )
    return (
        True,
        f"adapter mismatch {adapter['mismatch']:.4f} <= {limit:.4f}; top-1 {adapter['top1']:.3f} vs stock {stock['top1']:.3f}",
    )


def llama_rows(prompts, passes, lora, exe, log_path):
    import pilot_common as P
    import screen as S

    rows = []
    with S.serve(exe, passes, lora, None, log_path):
        for ids in prompts:
            body = {
                "prompt": ids,
                "n_predict": N_NEW,
                "temperature": 0,
                "n_probs": TOP_K,
                "cache_prompt": False,
            }
            req = urllib.request.Request(
                P.URL + "/completion",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=None) as r:
                rows.append(parse_probs(json.loads(r.read())))
    return rows


def hf_scores(model, prompts, rows, n):
    """Per prompt, transformers' (mismatch, top1, steps) at n passes on llama.cpp's own token path."""
    import torch
    import relay as R

    out = []
    for ids, r in zip(prompts, rows):
        path = ids + [chosen for chosen, _ in r]
        x = torch.tensor([path], device=next(model.parameters()).device)
        with torch.no_grad():
            logp = R._logp(
                model, R.hidden(model, x, n)[0, len(ids) - 1 : len(path) - 1]
            ).cpu()
        out.append(mismatch(r, logp))
    return out


def pool(scores):
    steps = sum(s[2] for s in scores)
    return {
        "mismatch": sum(s[0] * s[2] for s in scores) / steps,
        "top1": sum(s[1] * s[2] for s in scores) / steps,
        "steps": steps,
    }


def main(argv=None):
    import screen as S

    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="adapter.pt (transformers side)")
    ap.add_argument(
        "--lora",
        required=True,
        help="the same adapter as GGUF (lora/convert_adapter.py)",
    )
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--exe", default=S.EXE)
    ap.add_argument("--out", default=os.path.join(D.RELAY_ROOT, "results"))
    a = ap.parse_args(argv)
    import torch
    import hf_harness as H
    import loop_lora
    import pilot_common as P
    from transformers import AutoTokenizer

    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(P.HF_DIR)
    msgs = [
        p["messages"]
        for p in P.read_jsonl(os.path.join(P.DATA, "prompts.jsonl"))
        if p["split"] == "kl"
    ][:N_PROMPTS]
    prompts = [D.encode(tok, m)[0] for m in msgs]
    arms = (
        ("stock@3", 3, None),
        (f"stock@{a.passes}", a.passes, None),
        (f"adapter@{a.passes}", a.passes, a.lora),
    )
    with P.GpuLock(owner="looprelay parity"):
        rows = {
            name: llama_rows(
                prompts, n, lora, a.exe, os.path.join(a.out, "parity.server.log")
            )
            for name, n, lora in arms
        }
        model, _tok = H.load(
            P.HF_DIR
        )  # only after the last server has stopped: both do not fit on the card
        res = {
            name: pool(hf_scores(model, prompts, rows[name], n))
            for name, n, lora in arms
            if lora is None
        }
        meta = torch.load(a.adapter, map_location="cpu")["meta"]
        loop_lora.attach(
            model,
            meta["arm"],
            r=meta["r"],
            lora_alpha=meta["alpha"],
            targets=meta.get("targets", "attn"),
        )
        try:
            loop_lora.load(model, a.adapter)
            name = f"adapter@{a.passes}"
            res[name] = pool(hf_scores(model, prompts, rows[name], a.passes))
        finally:
            loop_lora.detach(model)
    ok, why = gate(res[f"stock@{a.passes}"], res[f"adapter@{a.passes}"])
    res["gate"] = {"ok": ok, "why": why}
    with open(
        os.path.join(a.out, "parity.json"), "w", encoding="utf-8", newline="\n"
    ) as f:
        json.dump(res, f, indent=1)
    for k, v in res.items():
        print(k, v)
    print("PARITY " + ("PASS: " if ok else "FAIL: ") + why)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
