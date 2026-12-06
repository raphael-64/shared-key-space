"""E2: route every pair through a hub. Gate 2.

The hub is one model's key space at one layer. Every other model M gets a closed-form map
M -> hub; a message A -> B is A's map followed by the transpose of B's map, so no map is
ever fitted between A and B, and anchors are only needed between each model and the hub.

Layers are chosen per model, never per pair, in three stages:

  1. hub      hub layer l_H = the hub model's best self-swap layer. Then each model's *send*
              layer: the layer whose keys, mapped into the hub, best steer the hub model.
              The hub model gets a send layer too (its own late keys mapped to l_H).
  2. recv     each model's *receive* layer: the layer where hub keys, mapped back through
              the transpose, best steer that model.
  3. test     every ordered pair through every hub, on the same test swaps as E1.

Two variants are reported:

  split  a send layer and a receive layer per model (two maps per model, still O(n))
  tied   one layer per model for both roles (one map per model)

hub ratio = hub-routed accuracy / direct accuracy, where direct is E1's per-pair rotation
at E1's per-pair layers, recomputed here on the identical swaps.
"""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

from tqdm import tqdm

from . import patch, procrustes
from .e1 import (
    free,
    keys_path,
    layer_candidates,
    make_swaps,
    pair_data,
    selected_facts,
    swap_accuracy,
)
from .facts import Fact
from .keys import KeyStore
from .models import LM, load_lm

VARIANTS = {"split": ("send", "recv"), "tied": ("tied", "tied")}


class _Stores(dict):
    """Cached keys per model, loaded on first use (eight models do not fit comfortably)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg

    def __missing__(self, model: str) -> KeyStore:
        self[model] = KeyStore(keys_path(self.cfg, model))
        return self[model]


class Ctx:
    """Facts, cached keys for every model, and one loaded recipient."""

    def __init__(self, cfg: dict, recipient: str):
        self.cfg = cfg
        patch.set_write(cfg.get("write", "last"))
        self.facts: dict[str, Fact] = {f.id: f for f in selected_facts(cfg)}
        self.stores = _Stores(cfg)
        self.lm: LM = load_lm(recipient)
        self.B = self.stores[recipient]
        self.device = "cuda" if self.lm.device == "cuda" else None

    def layers(self, model: str) -> list[int]:
        return layer_candidates(self.stores[model].keys.shape[1] - 1, self.cfg["e2_layer_grid"])

    def train(self, a: str, b: str) -> list[str]:
        """Training facts both models recall: the anchors for a map between them."""
        A, B = self.stores[a], self.stores[b]
        ids = sorted(A.recalled & B.recalled & self.facts.keys())
        return [i for i in ids if self.facts[i].split == "train"]

    def fit(self, a: str, la: int, b: str, lb: int) -> procrustes.Map:
        ids = self.train(a, b)
        return procrustes.fit(self.stores[a].get(ids, la), self.stores[b].get(ids, lb), self.device)

    def accuracy(self, swaps, vectors, layer: int) -> float:
        acc = swap_accuracy(self.lm, swaps, vectors, layer, self.B.target, self.cfg["batch_size"])
        return acc["first_token"]


def stage_hub(cfg: dict, hub: str) -> dict:
    """Runs on the hub model: its hub layer, and every other model's send-layer curve."""
    ctx = Ctx(cfg, hub)
    H = ctx.B
    own = [ctx.facts[i] for i in sorted(H.recalled & ctx.facts.keys())]
    own_val = [f for f in own if f.split == "val"]
    rng = random.Random(f"{cfg['seed']}|self|{hub}")
    swaps = make_swaps(own_val, own_val, H.target, rng, cfg["n_val"])
    src = [s.id for s, _ in swaps]
    self_curve = {
        layer: ctx.accuracy(swaps, H.get(src, layer), layer)
        for layer in tqdm(ctx.layers(hub), desc=f"hub layer {hub}")
    }
    hub_layer = max(self_curve, key=self_curve.get)

    send_curves = {}
    for m in cfg["models"]:
        if m == hub:
            continue
        data = pair_data(cfg, ctx.facts, ctx.stores[m], H)
        if data is None:  # too few shared facts: this model cannot join this hub
            continue
        val = data[1]
        src = [s.id for s, _ in val]
        send_curves[m] = {
            layer: ctx.accuracy(
                val, ctx.fit(m, layer, hub, hub_layer)(ctx.stores[m].get(src, layer)), hub_layer
            )
            for layer in tqdm(ctx.layers(m), desc=f"send {m} -> hub {hub}")
        }
    free(ctx.lm)
    print(f"hub {hub}: layer {hub_layer} (self-swap {self_curve[hub_layer]:.1%})")
    return {
        "hub": hub,
        "hub_layer": hub_layer,
        "self_curve": self_curve,
        "send_curves": send_curves,
    }


def stage_recv(cfg: dict, model: str, hub_layers: dict[str, int]) -> dict:
    """Runs on `model`: its receive-layer curve from every hub it is not, and then, at its
    best receive layer, how well each of the hub model's own layers sends to it.

    The hub model needs a send layer too (its late keys mapped into its hub layer), and that
    layer cannot be picked on the hub itself: there the identity map at the hub layer always
    wins. So it is picked by how well it steers the other models."""
    ctx = Ctx(cfg, model)
    recv_curves, hub_send_curves = {}, {}
    for hub, hub_layer in hub_layers.items():
        if hub == model:
            continue
        data = pair_data(cfg, ctx.facts, ctx.stores[hub], ctx.B)
        if data is None:
            continue
        val = data[1]
        hub_keys = ctx.stores[hub].get([s.id for s, _ in val], hub_layer)
        recv_curves[hub] = {
            layer: ctx.accuracy(val, ctx.fit(model, layer, hub, hub_layer).inverse(hub_keys), layer)
            for layer in tqdm(ctx.layers(model), desc=f"recv hub {hub} -> {model}")
        }
        recv_layer = max(recv_curves[hub], key=recv_curves[hub].get)
        back = ctx.fit(model, recv_layer, hub, hub_layer)
        src = [s.id for s, _ in val]
        hub_send_curves[hub] = {
            layer: ctx.accuracy(
                val,
                back.inverse(ctx.fit(hub, layer, hub, hub_layer)(ctx.stores[hub].get(src, layer))),
                recv_layer,
            )
            for layer in tqdm(ctx.layers(hub), desc=f"hub {hub} send layer -> {model}")
        }
    free(ctx.lm)
    return {"model": model, "recv_curves": recv_curves, "hub_send_curves": hub_send_curves}


def choose_layers(hubs: list[dict], recvs: list[dict]) -> dict:
    """layers[hub][model] = {send, recv, tied}. The hub model receives at its hub layer and,
    in the split variant, sends from the layer that best steers the other models on average."""
    recv_by_model = {r["model"]: r["recv_curves"] for r in recvs}
    layers = {}
    for h in hubs:
        hub, lh = h["hub"], h["hub_layer"]
        curves = [r["hub_send_curves"][hub] for r in recvs if hub in r["hub_send_curves"]]
        own_send = {layer: statistics.mean(c[layer] for c in curves) for layer in curves[0]}
        layers[hub] = {
            hub: {"send": max(own_send, key=own_send.get), "recv": lh, "tied": lh, "hub": lh}
        }
        for m, send in h["send_curves"].items():
            if m == hub:
                continue
            recv = recv_by_model[m].get(hub)
            if recv is None:
                continue
            both = {layer: send[layer] + recv[layer] for layer in send if layer in recv}
            layers[hub][m] = {
                "send": max(send, key=send.get),
                "recv": max(recv, key=recv.get),
                "tied": max(both, key=both.get),
            }
    return layers


def stage_test(cfg: dict, recipient: str, layers: dict, e1_pairs: list[dict]) -> list[dict]:
    """Runs on `recipient`: every donor through every hub, against the direct rotation."""
    ctx = Ctx(cfg, recipient)
    e1_layers = {
        (p["donor"], p["recipient"]): (p["donor_layer"], p["recipient_layer"]) for p in e1_pairs
    }
    rows = []
    for donor in cfg["models"]:
        if donor == recipient or (donor, recipient) not in e1_layers:
            continue
        A = ctx.stores[donor]
        _, _, test = pair_data(cfg, ctx.facts, A, ctx.B)
        src = [s.id for s, _ in test]
        la, lb = e1_layers[(donor, recipient)]
        direct = ctx.accuracy(test, ctx.fit(donor, la, recipient, lb)(A.get(src, la)), lb)
        for hub, per_model in layers.items():
            if donor not in per_model or recipient not in per_model:
                continue
            lh = per_model[hub]["hub"]
            for variant, (send_key, recv_key) in VARIANTS.items():
                la, lb = per_model[donor][send_key], per_model[recipient][recv_key]
                z = A.get(src, la)
                if not (donor == hub and la == lh):
                    z = ctx.fit(donor, la, hub, lh)(z)
                if recipient != hub:
                    z = ctx.fit(recipient, lb, hub, lh).inverse(z)
                acc = ctx.accuracy(test, z, lb)
                rows.append({
                    "hub": hub,
                    "donor": donor,
                    "recipient": recipient,
                    "variant": variant,
                    "donor_layer": la,
                    "recipient_layer": lb,
                    "third_model_hub": hub not in (donor, recipient),
                    "n_test": len(test),
                    "hub_acc": acc,
                    "direct_acc": direct,
                    "hub_ratio": acc / direct if direct else None,
                })  # fmt: skip
    free(ctx.lm)
    return rows


def finalize(
    cfg: dict, hubs: list[dict], recvs: list[dict], layers: dict, rows: list[dict]
) -> dict:
    def median(hub, variant, third_only):
        vals = [
            r["hub_ratio"]
            for r in rows
            if r["hub"] == hub
            and r["variant"] == variant
            and r["hub_ratio"] is not None
            and (r["third_model_hub"] or not third_only)
        ]
        return statistics.median(vals) if vals else None

    # Choose the hub on validation only: mean of every model's best send and receive accuracy.
    recv_by_model = {r["model"]: r["recv_curves"] for r in recvs}
    val_score = {}
    for h in hubs:
        best = [max(c.values()) for c in h["send_curves"].values()]
        best += [max(c[h["hub"]].values()) for c in recv_by_model.values() if h["hub"] in c]
        val_score[h["hub"]] = statistics.mean(best)
    chosen = max(val_score, key=val_score.get)

    summary = []
    for hub in layers:
        for variant in VARIANTS:
            summary.append({
                "hub": hub,
                "variant": variant,
                "val_score": val_score[hub],
                "median_hub_ratio": median(hub, variant, False),
                "median_hub_ratio_third_model_pairs": median(hub, variant, True),
            })  # fmt: skip
    bar = cfg["gate_2"]
    best = {s["variant"]: s["median_hub_ratio"] or 0 for s in summary if s["hub"] == chosen}
    out = {
        "config": cfg,
        "layers": layers,
        "summary": summary,
        "chosen_hub": chosen,
        "chosen_hub_median_ratio": best,
        "gate_2_pass": {v: best[v] >= bar for v in VARIANTS},
        "rows": rows,
        "curves": {"hubs": hubs, "recvs": recvs},
    }
    path = Path(cfg["e2_out"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))

    def pct(x):
        return "n/a" if x is None else f"{x:.1%}"

    print()
    for s in summary:
        print(
            f"hub {s['hub']:<14} {s['variant']:<5} median hub ratio {pct(s['median_hub_ratio'])}"
            f" (third-model pairs only: {pct(s['median_hub_ratio_third_model_pairs'])})"
        )
    for v in VARIANTS:
        print(f"gate 2 ({v}): hub {chosen} (chosen on validation) {pct(best[v])} vs bar {bar:.0%} -> "
              f"{'PASS' if out['gate_2_pass'][v] else 'FAIL'}")  # fmt: skip
    print(f"wrote {path}")
    return out


def e1_pairs(cfg: dict) -> list[dict]:
    return json.loads(Path(cfg["out"]).read_text())["pairs"]


def run(cfg: dict) -> dict:
    """Everything in one process. Needs E1's results (cfg['out']) and cached keys."""
    models = cfg["models"]
    hubs = [stage_hub(cfg, m) for m in models]
    hub_layers = {h["hub"]: h["hub_layer"] for h in hubs}
    recvs = [stage_recv(cfg, m, hub_layers) for m in models]
    layers = choose_layers(hubs, recvs)
    pairs = e1_pairs(cfg)
    rows = [r for m in models for r in stage_test(cfg, m, layers, pairs)]
    return finalize(cfg, hubs, recvs, layers, rows)
