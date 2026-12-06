"""Hub ratio at full scale, with bootstrap intervals.

For every ordered pair, on the same test swaps as E1 and E4, record whether each single swap
succeeded under:

  direct      the pair's own rotation at the layers E1's search chose (cfg["out"])
  hub         routed through each hub in cfg["ci_hubs"], at the layers E4 found for it
  self        the recipient's own key, at each layer used above (the ceilings)

Keeping the per-swap outcomes makes paired statistics possible:

  hub ratio          hub accuracy / direct accuracy
  retention (direct) direct accuracy / self accuracy at the direct layer
  retention (hub)    hub accuracy / self accuracy at the hub receive layer

Each is reported as the median over pairs with a 95% interval from a two-level bootstrap:
pairs are resampled, and within each pair its swaps are resampled, so the interval reflects
both which pairs we happened to have and how few swaps each one has.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import e2, patch, procrustes
from .e1 import free, pair_data


def outcomes(ctx: e2.Ctx, swaps, vectors, layer: int) -> list[int]:
    """1 where the recipient's first token is the source fact's answer, per swap."""
    bs = ctx.cfg["batch_size"]
    out = []
    for i in range(0, len(swaps), bs):
        batch = swaps[i : i + bs]
        pred, _ = patch.run(
            ctx.lm,
            [b.prompt for _, b in batch],
            [b.subject_end for _, b in batch],
            layer,
            vectors[i : i + bs],
            subject_starts=[b.subject_start for _, b in batch],
        )
        out += [int(int(p) == ctx.B.target[s.id]) for p, (s, _) in zip(pred, batch)]
    return out


def setup(cfg: dict) -> dict:
    hubs = {}
    for hub, path in cfg["ci_hubs"].items():
        e4 = json.loads(Path(path).read_text())
        hubs[hub] = {"hub_layer": e4["hub_layer"], "layers": e4["layers"]}
    pairs = json.loads(Path(cfg["out"]).read_text())["pairs"]
    direct = {
        f"{p['donor']}>{p['recipient']}": [p["donor_layer"], p["recipient_layer"]] for p in pairs
    }
    return {"hubs": hubs, "direct": direct}


def stage_test(cfg: dict, recipient: str, s: dict) -> list[dict]:
    """Runs on `recipient`: per-swap outcomes for every donor."""
    ctx = e2.Ctx(cfg, recipient)
    B = ctx.B

    def to_hub(model: str, layer: int, hub: str, lh: int) -> procrustes.Map | None:
        if model == hub and layer == lh:
            return None
        ids = ctx.train(model, hub)
        return procrustes.fit(
            ctx.stores[model].get(ids, layer), ctx.stores[hub].get(ids, lh), ctx.device
        )

    recv_maps = {
        hub: to_hub(recipient, h["layers"][recipient]["recv"], hub, h["hub_layer"])
        for hub, h in s["hubs"].items()
        if recipient in h["layers"]
    }
    rows = []
    for donor in cfg["models"]:
        key = f"{donor}>{recipient}"
        if donor == recipient or key not in s["direct"]:
            continue
        A = ctx.stores[donor]
        data = pair_data(cfg, ctx.facts, A, B)
        if data is None:
            continue
        test = data[2]
        src = [f.id for f, _ in test]
        la, lb = s["direct"][key]
        row = {
            "donor": donor,
            "recipient": recipient,
            "n": len(test),
            "direct": outcomes(ctx, test, ctx.fit(donor, la, recipient, lb)(A.get(src, la)), lb),
            "direct_layer": lb,
            "self": {lb: outcomes(ctx, test, B.get(src, lb), lb)},
            "hub": {},
            "hub_layer": {},
        }
        for hub, h in s["hubs"].items():
            if donor not in h["layers"] or hub not in recv_maps:
                continue
            ls, lr = h["layers"][donor]["send"], h["layers"][recipient]["recv"]
            send = to_hub(donor, ls, hub, h["hub_layer"])
            z = A.get(src, ls)
            z = send(z) if send else z
            z = recv_maps[hub].inverse(z) if recv_maps[hub] else z
            row["hub"][hub] = outcomes(ctx, test, z, lr)
            row["hub_layer"][hub] = lr
            if lr not in row["self"]:
                row["self"][lr] = outcomes(ctx, test, B.get(src, lr), lr)
        rows.append(row)
        d = np.mean(row["direct"])
        print(f"{donor} -> {recipient}: direct {d:.1%}, " + ", ".join(
            f"via {hub} {np.mean(o):.1%} ({np.mean(o) / d:.0%})" for hub, o in row["hub"].items()
        ) + f" | n {len(test)}")  # fmt: skip
    free(ctx.lm)
    return rows


def _resampled_means(x: list[int], reps: int, rng: np.random.Generator, idx=None):
    """Mean of x under `reps` resamples of its entries; pass idx to reuse the same resample
    for several outcome vectors of one pair (keeps them paired)."""
    x = np.asarray(x, dtype=np.float32)
    if idx is None:
        idx = rng.integers(len(x), size=(reps, len(x)))
    return x[idx].mean(1), idx


def finalize(cfg: dict, s: dict, rows: list[dict]) -> dict:
    reps = cfg.get("ci_reps", 2000)
    rng = np.random.default_rng(cfg["seed"])
    hubs = list(s["hubs"])
    stage_a = set(cfg["models"][:3])

    # Per pair: point estimates, and the same quantities under `reps` resamples of its swaps.
    point, boot = [], []
    for r in rows:
        d, idx = _resampled_means(r["direct"], reps, rng)
        self_of = {
            int(layer): _resampled_means(o, reps, rng, idx)[0] for layer, o in r["self"].items()
        }
        raw_self = {int(layer): float(np.mean(o)) for layer, o in r["self"].items()}
        p = {"retention_direct": float(np.mean(r["direct"])) / raw_self[int(r["direct_layer"])]}
        b = {"retention_direct": d / self_of[int(r["direct_layer"])]}
        for hub in hubs:
            if hub not in r["hub"]:
                continue
            h = _resampled_means(r["hub"][hub], reps, rng, idx)[0]
            lr = int(r["hub_layer"][hub])
            p[f"hub_ratio:{hub}"] = float(np.mean(r["hub"][hub]) / np.mean(r["direct"]))
            p[f"retention_hub:{hub}"] = float(np.mean(r["hub"][hub])) / raw_self[lr]
            b[f"hub_ratio:{hub}"] = h / d
            b[f"retention_hub:{hub}"] = h / self_of[lr]
        point.append(p)
        boot.append(b)

    def interval(metric: str, keep) -> dict | None:
        ids = [i for i, r in enumerate(rows) if keep(r) and metric in point[i]]
        if not ids:
            return None
        values = np.stack([boot[i][metric] for i in ids])  # [pairs, reps]
        pick = rng.integers(len(ids), size=(reps, len(ids)))  # resample pairs per rep
        medians = np.median(values[pick, np.arange(reps)[:, None]], axis=1)
        lo, hi = np.percentile(medians, [2.5, 97.5])
        per_pair = [point[i][metric] for i in ids]
        return {
            "pairs": len(ids),
            "median": float(np.median(per_pair)),
            "lo": float(lo),
            "hi": float(hi),
            "min": float(min(per_pair)),
            "share_at_least_95": float(np.mean([v >= 0.95 for v in per_pair])),
        }

    metrics = ["retention_direct"] + [
        f"{m}:{h}" for h in hubs for m in ("hub_ratio", "retention_hub")
    ]
    groups = {
        "all": lambda r: True,
        "stage_a": lambda r: r["donor"] in stage_a and r["recipient"] in stage_a,
    }
    summary = {g: {m: interval(m, keep) for m in metrics} for g, keep in groups.items()}
    pairs = []
    for r, p, b in zip(rows, point, boot):
        entry = {"donor": r["donor"], "recipient": r["recipient"], "n": r["n"]}
        entry["direct_acc"] = float(np.mean(r["direct"]))
        for m in p:
            lo, hi = np.percentile(b[m], [2.5, 97.5])
            entry[m] = {"value": p[m], "lo": float(lo), "hi": float(hi)}
        pairs.append(entry)
    out = {"config": cfg, "hubs": hubs, "reps": reps, "summary": summary, "pairs": pairs}
    path = Path(cfg["ci_out"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    path.with_name(path.stem + "_outcomes.json").write_text(json.dumps(rows))
    print()
    for g in groups:
        for m in metrics:
            v = summary[g][m]
            if v:
                print(f"  {g:<8} {m:<28} median {v['median']:.1%} [{v['lo']:.1%}, {v['hi']:.1%}] "
                      f"over {v['pairs']} pairs; min {v['min']:.1%}; "
                      f">=95%: {v['share_at_least_95']:.0%} of pairs")  # fmt: skip
    print(f"wrote {path}")
    return out


def run(cfg: dict) -> dict:
    """Everything in one process. Needs cached keys, E1's results and E4's for each hub."""
    s = setup(cfg)
    rows = [r for m in cfg["models"] for r in stage_test(cfg, m, s)]
    return finalize(cfg, s, rows)
