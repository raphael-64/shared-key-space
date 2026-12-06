"""E4: grow the hub from 3 models to 8, and fit the maps on fewer anchors.

One model is the hub (cfg["hub"]). Every other model joins on its own: its send and receive
layers are found against the hub alone (E2's stages 1 and 2), and its two maps are fitted
on the training facts it shares with the hub. Nothing about the models already in the hub
changes when a new one joins.

Reported for every ordered pair, routed through the hub:

  retention   hub-routed accuracy / the recipient's self-swap accuracy on the same swaps
  growth      median retention over the pairs among the first k models, k = 3..n
  anchors     the same with every map refitted on only N anchors (layers kept fixed)
  families    pairs within a model family against pairs across families

No direct pairwise maps are fitted here, so there is no hub ratio: that would need a layer
search for all n(n-1) pairs, which is the cost the hub exists to avoid.
"""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

from . import e2, procrustes
from .e1 import free, pair_data
from .models import REGISTRY


def choose_layers(cfg: dict, hub_info: dict, recvs: list[dict]) -> dict:
    """layers[model] = {send, recv}. The hub receives at its hub layer and sends from the
    layer E2 found for it (cfg["e2_out"])."""
    hub = cfg["hub"]
    lh = hub_info["hub_layer"]
    e2_layers = json.loads(Path(cfg["e2_out"]).read_text())["layers"]
    layers = {hub: {"send": e2_layers[hub][hub]["send"], "recv": lh}}
    recv_by_model = {r["model"]: r["recv_curves"].get(hub) for r in recvs}
    for m, send in hub_info["send_curves"].items():
        recv = recv_by_model.get(m)
        if recv:
            layers[m] = {"send": max(send, key=send.get), "recv": max(recv, key=recv.get)}
    return layers


def stage_test(cfg: dict, recipient: str, layers: dict, hub_layer: int) -> list[dict]:
    """Runs on `recipient`: every donor through the hub, at each anchor count."""
    ctx = e2.Ctx(cfg, recipient)
    hub = cfg["hub"]
    counts = [*cfg["anchor_counts"], None]  # None = every shared anchor

    def anchors(model: str, n: int | None) -> list[str]:
        ids = ctx.train(model, hub)
        random.Random(f"{cfg['seed']}|anchors|{model}").shuffle(ids)
        return ids[:n] if n else ids

    def to_hub(model: str, layer: int, n: int | None) -> procrustes.Map | None:
        if model == hub and layer == hub_layer:
            return None  # already in the hub space
        ids = anchors(model, n)
        return procrustes.fit(
            ctx.stores[model].get(ids, layer), ctx.stores[hub].get(ids, hub_layer), ctx.device
        )

    lb = layers[recipient]["recv"]
    recv_maps = {n: to_hub(recipient, lb, n) for n in counts}
    rows = []
    for donor in cfg["models"]:
        if donor == recipient or donor not in layers:
            continue
        A = ctx.stores[donor]
        data = pair_data(cfg, ctx.facts, A, ctx.B)
        if data is None:
            continue
        test = data[2]
        src = [s.id for s, _ in test]
        la = layers[donor]["send"]
        x = A.get(src, la)
        acc = {}
        for n in counts:
            send = to_hub(donor, la, n)
            z = send(x) if send else x
            if recv_maps[n]:
                z = recv_maps[n].inverse(z)
            acc["all" if n is None else str(n)] = ctx.accuracy(test, z, lb)
        rows.append({
            "donor": donor,
            "recipient": recipient,
            "donor_layer": la,
            "recipient_layer": lb,
            "n_test": len(test),
            "anchors_send": len(anchors(donor, None)),
            "anchors_recv": len(anchors(recipient, None)),
            "self_acc": ctx.accuracy(test, ctx.B.get(src, lb), lb),
            "hub_acc": acc,
        })  # fmt: skip
        r = rows[-1]
        print(f"{donor} -> {recipient}: via hub {acc['all']:.1%}, self {r['self_acc']:.1%}, "
              f"retention {acc['all'] / r['self_acc']:.1%} | n_test {len(test)}")  # fmt: skip
    free(ctx.lm)
    return rows


def finalize(cfg: dict, layers: dict, hub_info: dict, rows: list[dict], missing: list) -> dict:
    order = [m for m in cfg["models"] if m in layers]

    def retention(r, key="all"):
        return r["hub_acc"][key] / r["self_acc"] if r["self_acc"] else None

    def median(rs, key="all"):
        vals = [v for v in (retention(r, key) for r in rs) if v is not None]
        return statistics.median(vals) if vals else None

    growth = []
    for k in range(3, len(order) + 1):
        inside = set(order[:k])
        rs = [r for r in rows if r["donor"] in inside and r["recipient"] in inside]
        growth.append({"n_models": k, "added": order[k - 1], "pairs": len(rs), "median_retention": median(rs)})  # fmt: skip

    def family(m):
        return REGISTRY[m]["family"]

    same = [r for r in rows if family(r["donor"]) == family(r["recipient"])]
    cross = [r for r in rows if family(r["donor"]) != family(r["recipient"])]
    keys = [*(str(n) for n in cfg["anchor_counts"]), "all"]
    drop = growth[0]["median_retention"] - growth[-1]["median_retention"] if growth else None
    out = {
        "config": cfg,
        "hub": cfg["hub"],
        "hub_layer": hub_info["hub_layer"],
        "models": order,
        "missing_models": missing,
        "layers": layers,
        "growth": growth,
        "drop_points": None if drop is None else 100 * drop,
        "flat_from_3_to_n": drop is not None and 100 * drop <= cfg["max_drop_points"],
        "anchor_sweep": [{"anchors": k, "median_retention": median(rows, k)} for k in keys],
        "families": {
            "same_family": {"pairs": len(same), "median_retention": median(same)},
            "cross_family": {"pairs": len(cross), "median_retention": median(cross)},
        },
        "rows": rows,
    }
    path = Path(cfg["e4_out"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))

    def pct(x):
        return "n/a" if x is None else f"{x:.1%}"

    print()
    for g in growth:
        print(f"  {g['n_models']} models (+{g['added']}): median retention {pct(g['median_retention'])} over {g['pairs']} pairs")  # fmt: skip
    for a in out["anchor_sweep"]:
        print(f"  {a['anchors']:>5} anchors: median retention {pct(a['median_retention'])}")
    for name, f in out["families"].items():
        print(f"  {name}: {pct(f['median_retention'])} over {f['pairs']} pairs")
    if drop is not None:
        print(f"drop from 3 to {len(order)} models: {100 * drop:+.1f} points "
              f"(bar <= {cfg['max_drop_points']}) -> {'PASS' if out['flat_from_3_to_n'] else 'FAIL'}")  # fmt: skip
    if missing:
        print(f"missing models: {missing}")
    print(f"wrote {path}")
    return out


def run(cfg: dict) -> dict:
    """Everything in one process. Needs cached keys and E2's results for the hub."""
    hub = cfg["hub"]
    hub_info = e2.stage_hub(cfg, hub)
    hub_layers = {hub: hub_info["hub_layer"]}
    recvs = [e2.stage_recv(cfg, m, hub_layers) for m in cfg["models"] if m != hub]
    layers = choose_layers(cfg, hub_info, recvs)
    rows = [
        r for m in cfg["models"] if m in layers
        for r in stage_test(cfg, m, layers, hub_info["hub_layer"])
    ]  # fmt: skip
    return finalize(cfg, layers, hub_info, rows, [])
