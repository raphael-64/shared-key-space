"""Why does a model's own key only work about two times in three?

Self-swap is the ceiling every other number is divided by: the recipient B reads a base
prompt, and at the last subject token we write in B's *own* state for a source fact of the
same relation. No other model and no map is involved, yet B gives the source's answer only
52-73% of the time. Two things could be left over from the base prompt:

  earlier subject tokens   a multi-token base subject keeps all but its last token
  later tokens             below the patched layer, the tokens after the subject have
                           already read the base subject

Within one relation the few-shot examples and the template are identical, so the source
and base prompts differ only in the subject. That lets us patch more than one position,
taking the states from a live run of the source prompt:

  last      the last subject token only (the ordinary self-swap)
  subject   every subject token, right-aligned (min of the two subject lengths)
  after     the last subject token and every token after it

`subject` removes the first leftover when the base subject is no longer than the source's;
`after` removes the second. Every condition runs at every layer, and each swap's outcome is
kept (source answer / base answer / something else) with the subject lengths, so the
analysis in finalize() can be redone without a GPU.

The layer is chosen on the even-numbered swaps and everything is reported on the odd ones.
"""

from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import e2
from .e1 import free, make_swaps
from .keys import encode
from .patch import patch_positions

CONDITIONS = ("last", "subject", "after")


@torch.no_grad()
def stage_model(cfg: dict, model: str) -> dict:
    ctx = e2.Ctx(cfg, model)
    lm, B = ctx.lm, ctx.B
    pool = [ctx.facts[i] for i in sorted(B.recalled) if i in ctx.facts]
    pool = [f for f in pool if f.split == "test"]
    rng = random.Random(f"{cfg['seed']}|ceiling|{model}")
    swaps = make_swaps(pool, pool, B.target, rng, cfg["n_test"])
    layers = list(range(1, lm.n_layers))
    bs = cfg["batch_size"]
    meta = defaultdict(list)
    # outcome codes per swap: 1 source answer, 2 base answer, 0 anything else
    codes = {c: {layer: [] for layer in layers} for c in CONDITIONS}

    def spans(facts):
        prompts = [f.prompt for f in facts]
        enc, last, ok = encode(lm, prompts, [f.subject_end for f in facts])
        starts = [len(f.context) + f.template.index("{}") for f in facts]
        _, before, ok2 = encode(lm, prompts, starts)
        return enc, last, last - before, ok & ok2

    for i in range(0, len(swaps), bs):
        batch = swaps[i : i + bs]
        n = len(batch)
        enc_s, last_s, len_s, ok_s = spans([s for s, _ in batch])
        enc_b, last_b, len_b, ok_b = spans([b for _, b in batch])
        hidden = lm.model(**enc_s, output_hidden_states=True).hidden_states
        t_s, t_b = enc_s.input_ids.shape[1], enc_b.input_ids.shape[1]
        suffix = t_b - 1 - last_b
        same_suffix = suffix == (t_s - 1 - last_s)
        src = torch.tensor([B.target[s.id] for s, _ in batch])
        base = torch.tensor([B.target[b.id] for _, b in batch])

        # positions to overwrite: (row, column in base, column in source)
        rows = torch.arange(n, device=lm.device)
        k_subject = torch.minimum(len_s, len_b).clamp(min=1)
        where = {"last": (rows, last_b, last_s)}
        r, cb, cs = [], [], []
        for j in range(n):
            for k in range(int(k_subject[j])):
                r.append(j), cb.append(int(last_b[j]) - k), cs.append(int(last_s[j]) - k)
        where["subject"] = tuple(torch.tensor(x, device=lm.device) for x in (r, cb, cs))
        r, cb, cs = [], [], []
        for j in range(n):
            extra = int(suffix[j]) if bool(same_suffix[j]) else 0
            for k in range(extra + 1):
                r.append(j), cb.append(int(last_b[j]) + k), cs.append(int(last_s[j]) + k)
        where["after"] = tuple(torch.tensor(x, device=lm.device) for x in (r, cb, cs))

        for layer in layers:
            for c, (r, cb, cs) in where.items():
                with patch_positions(lm, layer, r, cb, hidden[layer][r, cs], t_b):
                    pred = lm.model(**enc_b).logits[:, -1].argmax(-1).cpu()
                code = (pred == src).int() + 2 * (pred == base).int()
                codes[c][layer] += code.tolist()
        meta["relation"] += [s.relation for s, _ in batch]
        meta["len_source"] += len_s.tolist()
        meta["len_base"] += len_b.tolist()
        meta["suffix"] += suffix.tolist()
        meta["same_suffix"] += same_suffix.tolist()
        meta["spans_ok"] += (ok_s & ok_b).tolist()
        del hidden
    free(lm)
    row = {"model": model, "n": len(swaps), "layers": layers, "meta": dict(meta), "codes": codes}
    best = max(layers, key=lambda layer: np.mean(np.array(codes["last"][layer]) == 1))
    print(f"{model}: {len(swaps)} swaps; best layer {best}: " + ", ".join(
        f"{c} {np.mean(np.array(codes[c][best]) == 1):.1%}" for c in CONDITIONS))  # fmt: skip
    return row


def analyse(row: dict) -> dict:
    layers = row["layers"]
    code = {c: np.array([row["codes"][c][str(x)] for x in layers]) for c in CONDITIONS}
    hit = {c: code[c] == 1 for c in CONDITIONS}  # [layers, swaps]
    m = {k: np.array(v) for k, v in row["meta"].items() if k != "relation"}
    n = hit["last"].shape[1]
    pick, report = np.arange(n) % 2 == 0, np.arange(n) % 2 == 1

    def chosen(c: str) -> int:
        return int(np.argmax(hit[c][:, pick].mean(1)))

    li = chosen("last")

    def acc(c: str, mask=None, layer: int = li) -> float | None:
        keep = report if mask is None else report & mask
        return float(hit[c][layer, keep].mean()) if keep.sum() >= 20 else None

    def share(mask) -> float:
        return float(mask[report].mean())

    one_tok = m["len_base"] == 1
    erased = m["spans_ok"] & (m["len_base"] <= m["len_source"])
    equal = m["spans_ok"] & (m["len_base"] == m["len_source"])
    tail = m["same_suffix"] & (m["suffix"] > 0)
    fails = report & ~hit["last"][li]
    by_relation = defaultdict(list)
    for j, rel in enumerate(row["meta"]["relation"]):
        if report[j]:
            by_relation[rel].append(bool(hit["last"][li, j]))
    rel_acc = sorted(float(np.mean(v)) for v in by_relation.values() if len(v) >= 20)
    return {
        "model": row["model"],
        "n": int(report.sum()),
        "layer": layers[li],
        "last": acc("last"),
        # what the model says when the ordinary swap fails
        "fail_base_answer": float((code["last"][li, fails] == 2).mean()) if fails.any() else None,
        # leftover 1: earlier subject tokens
        "share_base_one_token": share(one_tok),
        "last_base_one_token": acc("last", one_tok),
        "last_base_multi_token": acc("last", ~one_tok),
        "share_erased": share(erased),
        "last_on_erased": acc("last", erased),
        "subject_on_erased": acc("subject", erased),
        "share_equal": share(equal),  # subjects of equal length: a clean subject-for-subject swap
        "last_on_equal": acc("last", equal),
        "subject_on_equal": acc("subject", equal),
        "subject_best_on_erased": acc("subject", erased, chosen("subject")),
        "subject_best_layer": layers[chosen("subject")],
        # leftover 2: later tokens that already read the base subject
        "share_tail": share(tail),
        "last_on_tail": acc("last", tail),
        "after_on_tail": acc("after", tail),
        "last_no_tail": acc("last", m["suffix"] == 0),
        # other readings
        "any_layer": float(hit["last"][:, report].any(0).mean()),
        "relations": len(rel_acc),
        "relation_min": rel_acc[0] if rel_acc else None,
        "relation_median": statistics.median(rel_acc) if rel_acc else None,
        "relation_max": rel_acc[-1] if rel_acc else None,
        "curves": {c: [float(v) for v in hit[c][:, report].mean(1)] for c in CONDITIONS},
        "curve_layers": layers,
    }


def finalize(cfg: dict, rows: list[dict]) -> dict:
    rows = json.loads(json.dumps(rows))  # same shape whether in-process or from Modal
    models = [analyse(r) for r in rows]
    keys = [k for k, v in models[0].items() if isinstance(v, float) or v is None]
    median = {}
    for k in keys:
        values = [m[k] for m in models if m[k] is not None]
        median[k] = statistics.median(values) if values else None
    out = {"config": cfg, "median": median, "models": models}
    path = Path(cfg["ceiling_out"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    path.with_name(path.stem + "_outcomes.json").write_text(json.dumps(rows))

    def pct(x):
        return " n/a " if x is None else f"{x:5.1%}"

    print()
    cols = ("last", "fail_base_answer", "last_base_one_token", "last_base_multi_token",
            "last_on_erased", "subject_on_erased", "last_on_equal", "subject_on_equal",
            "last_on_tail", "after_on_tail", "any_layer")  # fmt: skip
    print(f"{'model':<14}" + " ".join(f"{c[:12]:>12}" for c in cols))
    for m in [*models, {"model": "median", **median}]:
        print(f"{m['model']:<14}" + " ".join(f"{pct(m[c]):>12}" for c in cols))
    print(f"wrote {path}")
    return out


def run(cfg: dict) -> dict:
    """Everything in one process. Needs cached keys (for which facts each model recalls)."""
    return finalize(cfg, [stage_model(cfg, m) for m in cfg["models"]])
