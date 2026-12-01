"""Pure data generation, template rendering, scoring, and summary writers for kvsplice."""

# ruff: noqa: E501
import json
import math
import os
import random
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
CHARS_PER_TOKEN = 3.3  # rough; the tool reports the real token counts

COLOURS = [
    "amber",
    "azure",
    "crimson",
    "ivory",
    "jade",
    "indigo",
    "olive",
    "scarlet",
    "teal",
    "violet",
    "umber",
    "coral",
]
ORIGINS = [
    "Lyon",
    "Osaka",
    "Quito",
    "Tromso",
    "Perth",
    "Lagos",
    "Minsk",
    "Hanoi",
    "Cork",
    "Lima",
    "Turin",
    "Accra",
]
FIELDS = ["colour", "weight", "origin", "code"]
FILLER = [
    "The archive keeps its ledgers in grey boxes along the north wall.",
    "Rain had fallen overnight and the courtyard smelled of wet stone.",
    "Staff are reminded that the reading room closes at five.",
    "A short note about the weather was pinned beside the door.",
    "Nothing in this paragraph concerns any record above or below it.",
    "The clerk copied the next page by hand before lunch.",
    "Several drawers were relabelled during the spring inventory.",
    "A faded map of the harbour hung crooked above the desk.",
    "Visitors sign the book in the hall and leave through the garden.",
    "The lamp on the second shelf flickers when the heating starts.",
]


# ---- data generation (deterministic, no model) ------------------------------------------------------------------------------
def make_records(rng, n, used):
    recs = []
    while len(recs) < n:
        rid = rng.randint(1000, 9999)
        if rid in used:
            continue
        used.add(rid)
        recs.append(
            {
                "id": rid,
                "colour": rng.choice(COLOURS),
                "weight": f"{rng.randint(10, 99)} kg",
                "origin": rng.choice(ORIGINS),
                "code": f"{rng.choice('QXZKWV')}{rng.choice('QXZKWV')}-{rng.randint(10, 99)}",
            }
        )
    return recs


def record_line(r):
    return f"record {r['id']}: colour {r['colour']}, weight {r['weight']}, origin {r['origin']}, code {r['code']}."


def make_doc(rng, label, records, target_chars):
    """Records one per line, each followed by a filler sentence, repeated filler padding to the target length."""
    lines = [f"Document {label}."]
    for r in records:
        lines.append(record_line(r))
        lines.append(rng.choice(FILLER))
    text = "\n".join(lines)
    while len(text) < target_chars:
        text += "\n" + rng.choice(FILLER)
    return text + "\n\n"


def records_per_doc(target_chars):
    return max(4, int(target_chars / 120))


def make_filler_text(rng, n_chars):
    out, n = [], 0
    while n < n_chars:
        s = rng.choice(FILLER)
        out.append(s)
        n += len(s) + 1
    return " ".join(out)


def make_splice_case(seed, K, T, idx, cpt=CHARS_PER_TOKEN):
    rng = random.Random(f"splice/{seed}/{K}/{T}/{idx}")
    used = set()
    target_chars = int(T * cpt)
    n_rec = records_per_doc(target_chars)
    recs = [make_records(rng, n_rec, used) for _ in range(K)]
    docs = [make_doc(rng, j + 1, recs[j], target_chars) for j in range(K)]
    target = idx % K
    rec = rng.choice(recs[target])
    field = rng.choice(FIELDS)
    question = f"In the documents above, what is the {field} of record {rec['id']}? Answer with the value only."
    return {
        "id": f"s-K{K}-T{T}-{idx}",
        "docs": docs,
        "question": question,
        "answer": rec[field],
        "meta": {
            "K": K,
            "T": T,
            "idx": idx,
            "target": target,
            "field": field,
            "answer": rec[field],
            "record": rec["id"],
        },
    }


def make_multihop_splice_case(seed, K, T, idx, cpt=CHARS_PER_TOKEN):
    """Two-hop cross-document splice case: doc src_idx defines `alias <code> -> record <id>`,
    a different doc dst_idx defines `record <id>: ... <field> <value>`, and the question asks
    for `<field>` of `alias <code>`. Alternates src < dst and src > dst across idx."""
    if K < 2:
        raise ValueError(f"multihop requires K >= 2, got {K}")
    rng = random.Random(f"multihop/{seed}/{K}/{T}/{idx}")
    used = set()
    target_chars = int(T * cpt)
    n_rec = records_per_doc(target_chars)
    recs = [make_records(rng, n_rec, used) for _ in range(K)]

    fwd = [(s, d) for s in range(K) for d in range(s + 1, K)]
    bwd = [(d, s) for s, d in fwd]
    pairs = [p for pair in zip(fwd, bwd) for p in pair]
    src_idx, dst_idx = pairs[idx % len(pairs)]

    target_rec = rng.choice(recs[dst_idx])
    field = rng.choice(FIELDS)

    used_aliases = set()

    def next_alias():
        while True:
            code = (
                f"{rng.choice('BCDFGH')}{rng.choice('JKLMNP')}-{rng.randint(100, 999)}"
            )
            if code not in used_aliases:
                used_aliases.add(code)
                return code

    target_alias = next_alias()
    doc_aliases = [[] for _ in range(K)]
    for j in range(K):
        other_docs = [o for o in range(K) if o != j]
        for _ in range(2):
            o = rng.choice(other_docs)
            r = rng.choice(recs[o])
            if r["id"] == target_rec["id"]:
                continue
            doc_aliases[j].append(f"alias {next_alias()} -> record {r['id']}.")
    doc_aliases[src_idx].append(f"alias {target_alias} -> record {target_rec['id']}.")
    rng.shuffle(doc_aliases[src_idx])

    docs = []
    for j in range(K):
        lines = [f"Document {j + 1}."]
        body = [record_line(r) for r in recs[j]] + doc_aliases[j]
        rng.shuffle(body)
        for line in body:
            lines.append(line)
            lines.append(rng.choice(FILLER))
        text = "\n".join(lines)
        while len(text) < target_chars:
            text += "\n" + rng.choice(FILLER)
        docs.append(text + "\n\n")

    direction = "src < dst" if src_idx < dst_idx else "src > dst"
    question = f"In the documents above, follow the alias to its record: what is the {field} of alias {target_alias}? Answer with the value only."
    return {
        "id": f"mh-K{K}-T{T}-{idx}",
        "docs": docs,
        "question": question,
        "answer": target_rec[field],
        "meta": {
            "K": K,
            "T": T,
            "idx": idx,
            "src": src_idx,
            "dst": dst_idx,
            "direction": direction,
            "alias": target_alias,
            "record": target_rec["id"],
            "field": field,
            "answer": target_rec[field],
        },
    }


def make_relocation_case(seed, p, idx, T=512, cpt=CHARS_PER_TOKEN):
    rng = random.Random(f"reloc/{seed}/{p}/{idx}")
    recs = make_records(rng, records_per_doc(int(T * cpt)), set())
    doc = make_doc(rng, 1, recs, int(T * cpt))
    rec = rng.choice(recs)
    field = rng.choice(FIELDS)
    return {
        "id": f"r-p{p}-{idx}",
        "docs": [doc],
        "question": f"In the document above, what is the {field} of record {rec['id']}? Answer with the value only.",
        "p": p,
        "filler_a": make_filler_text(
            random.Random(f"fa/{seed}/{p}/{idx}"), int(p * cpt * 1.2)
        ),
        "filler_b": "Unrelated notes. "
        + make_filler_text(random.Random(f"fb/{seed}/{p}/{idx}"), int(p * cpt * 1.2))
        + " Dates: "
        + ", ".join(str(rng.randint(1900, 2100)) for _ in range(p // 8)),
        "meta": {"p": p, "idx": idx, "field": field, "answer": rec[field]},
    }


def make_gate_case(seed, T=512, cpt=CHARS_PER_TOKEN):
    c = make_splice_case(seed, 1, T, 0, cpt)
    c["id"] = f"gate-T{T}"
    c["R"] = [0]
    return c


# ---- the chat template ------------------------------------------------------------------------------------------------------
# llama_chat_apply_template only knows the built-in templates and returns -1 for Inkling's Jinja one, so the driver renders it
# (chat_template.jinja, the GGUF's tokenizer.chat_template) with jinja2, as llama-server's --jinja does, and hands the tool the
# text before and after the documents.  The template has no generation prompt, so the assistant turn is opened by hand, with
# reasoning off (effort "none") and a plain-text content block, so the first answer token is the answer.
DOCS_MARK = "[[DOCS]]"
ASSISTANT_OPEN = "<|message_model|><|content_text|>"
_TEMPLATE = {}


def render_chat(question, template_path=None, effort="none"):
    import re

    import jinja2

    path = template_path or os.path.join(HERE, "chat_template.jinja")
    if path not in _TEMPLATE:
        src = re.sub(
            r"\{%-?\s*(end)?generation\s*-?%\}",
            "",
            Path(path).read_text(encoding="utf-8"),
        )
        env = jinja2.Environment()

        def raise_template_error(m):
            raise ValueError(m)

        env.globals["raise_exception"] = raise_template_error
        env.filters["tojson"] = lambda v, **k: json.dumps(v)
        _TEMPLATE[path] = env.from_string(src)
    text = _TEMPLATE[path].render(
        messages=[{"role": "user", "content": DOCS_MARK + question}],
        add_generation_prompt=True,
        reasoning_effort=effort,
    )
    head, tail = text.split(DOCS_MARK)
    return head, tail + ASSISTANT_OPEN


def with_template(case, **kw):
    case["head_text"], case["tail_text"] = render_chat(case["question"], **kw)
    return case


# ---- scoring ----------------------------------------------------------------------------------------------------------------
def norm_answer(s):
    s = s.strip().split("\n")[0].strip().strip("\"'`*").strip().rstrip(".").strip()
    return " ".join(s.lower().split())


def exact_match(text, answer):
    return norm_answer(text) == norm_answer(answer)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize_splice(rows):
    """Per (K, T, R): accuracy full vs splice, first-token agreement and KL, accuracy by the target document's index."""
    groups = {}
    for r in rows:
        if "error" in r or "splice" not in r:
            continue
        m = r["meta"]
        for s in r["splice"]:
            g = groups.setdefault(
                (m["K"], m["T"], s["R"]),
                {"n": 0, "full": [], "spl": [], "agree": [], "kl": [], "by": {}},
            )
            ok_f, ok_s = (
                exact_match(r["full"]["text"], m["answer"]),
                exact_match(s["text"], m["answer"]),
            )
            g["n"] += 1
            g["full"].append(ok_f)
            g["spl"].append(ok_s)
            g["agree"].append(bool(s["top1_first"]))
            g["kl"].append(s["kl_first"])
            b = g["by"].setdefault(m["target"], [0, 0, 0])
            b[0] += 1
            b[1] += ok_f
            b[2] += ok_s
    out = []
    for (K, T, R), g in sorted(groups.items()):
        out.append(
            {
                "K": K,
                "T": T,
                "R": R,
                "n": g["n"],
                "acc_full": mean(g["full"]),
                "acc_splice": mean(g["spl"]),
                "top1_agree": mean(g["agree"]),
                "kl_mean": mean(g["kl"]),
                "by_target": {
                    str(j): {
                        "n": b[0],
                        "acc_full": b[1] / b[0],
                        "acc_splice": b[2] / b[0],
                    }
                    for j, b in sorted(g["by"].items())
                },
            }
        )
    return out


def summarize_multihop(rows):
    """Per (K, T, R, direction): accuracy full vs splice, first-token agreement and KL, split by src < dst vs src > dst."""
    groups = {}
    for r in rows:
        if "error" in r or "splice" not in r:
            continue
        m = r["meta"]
        direction = m.get("direction") or (
            "src < dst" if m["src"] < m["dst"] else "src > dst"
        )
        for s in r["splice"]:
            g = groups.setdefault(
                (m["K"], m["T"], s["R"], direction),
                {"n": 0, "full": [], "spl": [], "agree": [], "kl": []},
            )
            ok_f, ok_s = (
                exact_match(r["full"]["text"], m["answer"]),
                exact_match(s["text"], m["answer"]),
            )
            g["n"] += 1
            g["full"].append(ok_f)
            g["spl"].append(ok_s)
            g["agree"].append(bool(s["top1_first"]))
            g["kl"].append(s["kl_first"])
    out = []
    for (K, T, R, direction), g in sorted(groups.items()):
        out.append(
            {
                "K": K,
                "T": T,
                "R": R,
                "direction": direction,
                "n": g["n"],
                "acc_full": mean(g["full"]),
                "acc_splice": mean(g["spl"]),
                "top1_agree": mean(g["agree"]),
                "kl_mean": mean(g["kl"]),
            }
        )
    return out


def summarize_relocation(rows):
    groups = {}
    for r in rows:
        if "error" in r:
            continue
        for v in r["variants"]:
            g = groups.setdefault(
                (r["p"], v["variant"]), {"kl": [], "top1": [], "md": []}
            )
            g["kl"].append(v["kl"])
            g["top1"].append(bool(v["top1"]))
            g["md"].append(v["max_logit_diff"])
    return [
        {
            "p": p,
            "variant": name,
            "n": len(g["kl"]),
            "kl_mean": mean(g["kl"]),
            "top1_agree": mean(g["top1"]),
            "max_logit_diff_mean": mean(g["md"]),
        }
        for (p, name), g in sorted(groups.items())
    ]


def gate_verdict(rows):
    """K = 1 splice against full: identical tokens for 32 steps and max |logit diff| < 1e-3."""
    res = []
    for r in rows:
        if "error" in r:
            res.append({"id": r.get("id", "?"), "pass": False, "error": r["error"]})
            continue
        s = r["splice"][0]
        md = max(s.get("max_logit_diff_all_steps", 1e9), s["max_logit_diff_first"])
        res.append(
            {
                "id": r["id"],
                "pass": bool(s["identical_tokens"]) and md < 1e-3,
                "identical_tokens": s["identical_tokens"],
                "max_logit_diff": md,
                "steps": s["steps_compared"],
            }
        )
    return res


def timing_rows(rows):
    """One row per case: wall seconds of the full prefill against the splice paths, per R."""
    out = []
    for r in rows:
        if "error" in r:
            continue
        full = r["full"]["t_prefill_s"] + r["full"]["t_tail_s"]
        for s in r["splice"]:
            first_time = (
                r["t_docs_parallel_s"] + s["t_copy_s"] + s["t_repair_s"] + s["t_tail_s"]
            )
            cached = s["t_copy_s"] + s["t_repair_s"] + s["t_tail_s"]
            out.append(
                {
                    "id": r["id"],
                    "K": r["K"],
                    "total_tokens": r["total_tokens"],
                    "R": s["R"],
                    "t_full_s": full,
                    "t_splice_first_s": first_time,
                    "t_splice_cached_docs_s": cached,
                    "speedup_first": full / first_time if first_time else float("nan"),
                    "speedup_cached": full / cached if cached else float("nan"),
                }
            )
    return out


def pct(x):
    return "n/a" if math.isnan(x) else f"{100 * x:.0f}%"


def write_summary(outdir, notes=""):
    not_run = []

    def mode_rows(name):
        # A mode left out by ``--only`` has no file; say so in the summary.
        try:
            return read_jsonl(os.path.join(outdir, f"{name}.jsonl"))
        except FileNotFoundError:
            not_run.append(name)
            return []

    gate = gate_verdict(mode_rows("gate"))
    reloc = summarize_relocation(mode_rows("relocation"))
    spl_rows = mode_rows("splice")
    spl = summarize_splice(spl_rows)
    mh = summarize_multihop(mode_rows("multihop"))
    tim = timing_rows(mode_rows("timing_raw"))
    if not_run:
        notes = f"{notes}\n\nNo results file for: {', '.join(not_run)}.".strip()
    with open(os.path.join(outdir, "timing.jsonl"), "w", encoding="utf-8") as f:
        for t in tim:
            f.write(json.dumps(t) + "\n")
    L = [
        "# kvsplice summary",
        "",
        notes,
        "",
        "## Gate (K=1, splice path against full prefill)",
        "",
    ]
    for g in gate:
        L.append(
            f"- {g['id']}: {'PASS' if g['pass'] else 'FAIL'}; "
            + (
                f"identical tokens {g['identical_tokens']}, max |logit diff| {g['max_logit_diff']:.3g} over {g['steps']} steps"
                if "error" not in g
                else g["error"]
            )
        )
    L += [
        "",
        "## Relocation (next-token logits after a probe question, against the reference: same filler kept in cache)",
        "",
        "| p | variant | n | mean KL | top-1 agree | mean max abs logit diff |",
        "|---|---|---|---|---|---|",
    ]
    for r in reloc:
        L.append(
            f"| {r['p']} | {r['variant']} | {r['n']} | {r['kl_mean']:.4g} | {pct(r['top1_agree'])} | {r['max_logit_diff_mean']:.3g} |"
        )
    L += [
        "",
        "## Splicing QA (exact answer, greedy, first-token agreement and KL against full prefill)",
        "",
        "| K | T | R | n | acc full | acc splice | top-1 agree | mean KL | acc by target doc (full/splice) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in spl:
        by = " ".join(
            f"{j}:{pct(b['acc_full'])}/{pct(b['acc_splice'])}"
            for j, b in r["by_target"].items()
        )
        L.append(
            f"| {r['K']} | {r['T']} | {r['R']} | {r['n']} | {pct(r['acc_full'])} | {pct(r['acc_splice'])} | {pct(r['top1_agree'])} | {r['kl_mean']:.4g} | {by} |"
        )
    L += [
        "",
        "## Cross-Doc Multi-Hop Splicing (two-hop alias -> record across distinct docs, split by src < dst vs src > dst)",
        "",
        "| K | T | R | order | n | acc full | acc splice | top-1 agree | mean KL |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in mh:
        L.append(
            f"| {r['K']} | {r['T']} | {r['R']} | {r['direction']} | {r['n']} | {pct(r['acc_full'])} | {pct(r['acc_splice'])} | {pct(r['top1_agree'])} | {r['kl_mean']:.4g} |"
        )
    L += [
        "",
        "## Timing (wall seconds)",
        "",
        "| id | tokens | R | full | splice (docs read now) | splice (docs cached) | speedup now | speedup cached |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in tim:
        L.append(
            f"| {t['id']} | {t['total_tokens']} | {t['R']} | {t['t_full_s']:.1f} | {t['t_splice_first_s']:.1f} | {t['t_splice_cached_docs_s']:.1f} | {t['speedup_first']:.2f}x | {t['speedup_cached']:.2f}x |"
        )
    with open(os.path.join(outdir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    return {
        "gate": gate,
        "relocation": reloc,
        "splice": spl,
        "multihop": mh,
        "timing": tim,
    }
