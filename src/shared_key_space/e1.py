"""E1: direct pairwise rotations between every ordered pair of models. Gate 1.

A swap takes a source fact s and a base fact b of the same relation with a different answer.
The recipient B reads b's prompt; at the last subject token of layer l_B we overwrite its
residual with a key for s. The swap succeeds if B's first predicted token is s's answer.

  transfer   key comes from donor A at layer l_A, mapped into B by a Procrustes map
  self-swap  key is B's own key for s at l_B (the ceiling)
  retention  transfer / self-swap

(l_A, l_B) is chosen per pair on validation swaps; maps are fitted on training facts both
models recall; numbers are reported on test swaps.
"""

from __future__ import annotations

import gc
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

from . import facts as facts_mod
from . import patch, procrustes
from .facts import Fact
from .keys import KeyStore, extract
from .models import LM, load_lm

GREEDY_TOKENS = 8


def keys_path(cfg: dict, model: str) -> Path:
    return Path(cfg["keys_dir"]) / f"{model}.pt"


def selected_facts(cfg: dict) -> list[Fact]:
    facts = facts_mod.load(cfg["facts"])
    if cfg.get("max_facts") and cfg["max_facts"] < len(facts):
        facts = random.Random(cfg["seed"]).sample(facts, cfg["max_facts"])
    return facts


def ensure_keys(cfg: dict, facts: list[Fact], only: str | None = None) -> None:
    for name in cfg["models"]:
        path = keys_path(cfg, name)
        if path.exists() or (only and name != only):
            continue
        lm = load_lm(name)
        out = extract(lm, facts, cfg["batch_size"])
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, path)
        n = len(out["key_ids"])
        print(f"{name}: recalls {n}/{len(facts)} facts ({n / len(facts):.1%}) -> {path}")
        free(lm)


def free(lm: LM) -> None:
    del lm.model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def layer_candidates(n_layers: int, grid) -> list[int]:
    """Candidate layers in 1..n_layers-1 (patching the subject at the last block cannot
    reach the prediction position)."""
    last = max(1, n_layers - 1)
    if grid == "all" or grid >= last:
        return list(range(1, last + 1))
    return sorted({round(1 + i * (last - 1) / (grid - 1)) for i in range(grid)})


def make_swaps(
    sources: list[Fact], base_pool: list[Fact], target: dict[str, int], rng: random.Random, n: int
) -> list[tuple[Fact, Fact]]:
    """Pair each source with a random base fact of the same relation whose answer starts
    with a different token for the recipient."""
    by_relation = defaultdict(list)
    for f in base_pool:
        by_relation[f.relation].append(f)
    sources = sources[:]
    rng.shuffle(sources)
    swaps = []
    for s in sources:
        bases = [b for b in by_relation[s.relation] if target[b.id] != target[s.id]]
        if bases:
            swaps.append((s, rng.choice(bases)))
        if len(swaps) == n:
            break
    return swaps


def swap_accuracy(
    lm: LM,
    swaps: list[tuple[Fact, Fact]],
    vectors: torch.Tensor,
    layer: int,
    target: dict[str, int],
    batch_size: int,
    greedy: bool = False,
) -> dict:
    """Share of swaps where the recipient outputs the source's answer."""
    first = full = 0
    for i in range(0, len(swaps), batch_size):
        batch = swaps[i : i + batch_size]
        pred, texts = patch.run(
            lm,
            [b.prompt for _, b in batch],
            [b.subject_end for _, b in batch],
            layer,
            vectors[i : i + batch_size],
            GREEDY_TOKENS if greedy else 0,
            [b.subject_start for _, b in batch],
        )
        first += sum(int(p) == target[s.id] for p, (s, _) in zip(pred, batch))
        if greedy:
            full += sum(
                t.strip().lower().startswith(s.answer.lower()) for t, (s, _) in zip(texts, batch)
            )
    out = {"first_token": first / len(swaps)}
    if greedy:
        out["greedy"] = full / len(swaps)
    return out


def pair_data(cfg: dict, facts: dict[str, Fact], A: KeyStore, B: KeyStore):
    """Training anchors (fact ids both models recall) and the val/test swaps for donor A ->
    recipient B. Deterministic per (seed, A, B), so every experiment sees the same swaps."""
    rng = random.Random(f"{cfg['seed']}|{A.model}|{B.model}")
    shared = [facts[i] for i in sorted(A.recalled & B.recalled) if i in facts]
    b_recalled = [facts[i] for i in sorted(B.recalled) if i in facts]

    def of(split, pool):
        return [f for f in pool if f.split == split]

    train = [f.id for f in of("train", shared)]
    val = make_swaps(of("val", shared), of("val", b_recalled), B.target, rng, cfg["n_val"])
    test = make_swaps(of("test", shared), of("test", b_recalled), B.target, rng, cfg["n_test"])
    if len(train) < cfg["min_train"] or not val or not test:
        print(f"skip {A.model}->{B.model}: train={len(train)} val={len(val)} test={len(test)}")
        return None
    return train, val, test


def run_pair(cfg: dict, facts: dict[str, Fact], lm: LM, A: KeyStore, B: KeyStore) -> dict | None:
    """Donor A -> recipient B (lm is B, loaded)."""
    data = pair_data(cfg, facts, A, B)
    if data is None:
        return None
    train, val, test = data
    bs = cfg["batch_size"]

    val_src, test_src = [s.id for s, _ in val], [s.id for s, _ in test]
    cand_a = layer_candidates(A.keys.shape[1] - 1, cfg["layer_grid"])
    cand_b = layer_candidates(lm.n_layers, cfg["layer_grid"])
    svd_device = "cuda" if lm.device == "cuda" else None

    def fit(xs, ys):
        return procrustes.fit(xs, ys, svd_device)

    # Layer search on validation swaps.
    grid = {}
    cells = [(la, lb) for la in cand_a for lb in cand_b]
    for la, lb in tqdm(cells, desc=f"layers {A.model}->{B.model}"):
        m = fit(A.get(train, la), B.get(train, lb))
        acc = swap_accuracy(lm, val, m(A.get(val_src, la)), lb, B.target, bs)
        grid[(la, lb)] = acc["first_token"]
    la, lb = max(grid, key=grid.get)

    # Test numbers at the chosen layers.
    m = fit(A.get(train, la), B.get(train, lb))
    src_a, own_b = A.get(test_src, la), B.get(test_src, lb)

    def acc(vectors, greedy=False):
        return swap_accuracy(lm, test, vectors, lb, B.target, bs, greedy)

    transfer, self_swap = acc(m(src_a), greedy=True), acc(own_b, greedy=True)
    perm = torch.randperm(len(train), generator=torch.Generator().manual_seed(cfg["seed"]))
    shuffled = fit(A.get(train, la)[perm], B.get(train, lb))
    controls = {
        "random_rotation": acc(procrustes.random_like(m, cfg["seed"])(src_a))["first_token"],
        "shuffled_keys": acc(shuffled(src_a))["first_token"],
        "mean_key": acc(m.mu_out.expand(len(test), -1))["first_token"],
    }

    def ratio(key):
        return transfer[key] / self_swap[key] if self_swap[key] else None

    return {
        "donor": A.model,
        "recipient": B.model,
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "donor_layer": la,
        "recipient_layer": lb,
        "scale": m.scale,
        "transfer": transfer,
        "self_swap": self_swap,
        "retention": ratio("first_token"),
        "retention_greedy": ratio("greedy"),
        "controls": controls,
        "val_grid": [
            {"donor_layer": a, "recipient_layer": b, "acc": v} for (a, b), v in grid.items()
        ],
    }


def run_recipient(cfg: dict, recipient: str, donors: list[str]) -> list[dict]:
    """All donor -> recipient pairs for one recipient (loads the recipient once).
    Keys for every model involved must already be cached."""
    patch.set_write(cfg.get("write", "last"))
    facts = {f.id: f for f in selected_facts(cfg)}
    B = KeyStore(keys_path(cfg, recipient))
    lm = load_lm(recipient)
    pairs = []
    for donor in donors:
        result = run_pair(cfg, facts, lm, KeyStore(keys_path(cfg, donor)), B)
        if result:
            pairs.append(result)
            print(summary_line(result))
    free(lm)
    return pairs


def finalize(cfg: dict, pairs: list[dict]) -> dict:
    """Median retention, gate verdict, recall per model; writes the results JSON."""
    fact_ids = {f.id for f in selected_facts(cfg)}
    recall = {}
    for name in cfg["models"]:
        recall[name] = len(KeyStore(keys_path(cfg, name)).recalled & fact_ids) / len(fact_ids)
    retentions = [p["retention"] for p in pairs if p["retention"] is not None]
    median = statistics.median(retentions) if retentions else None
    gate = cfg["gate"]
    out = {
        "config": cfg,
        "recall": recall,
        "pairs": pairs,
        "median_retention": median,
        "gate_1_pass": median is not None and median >= gate["reference"] - gate["tolerance"],
    }
    path = Path(cfg["out"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"\nmedian retention {median if median is None else f'{median:.1%}'} "
          f"(gate 1: >= {gate['reference'] - gate['tolerance']:.0%}) -> "
          f"{'PASS' if out['gate_1_pass'] else 'FAIL'}; wrote {path}")  # fmt: skip
    return out


def run(cfg: dict) -> dict:
    """Everything in one process: extract, all ordered pairs, results."""
    ensure_keys(cfg, selected_facts(cfg))
    pairs = []
    for recipient in cfg["models"]:
        pairs += run_recipient(cfg, recipient, [m for m in cfg["models"] if m != recipient])
    return finalize(cfg, pairs)


def summary_line(p: dict) -> str:
    c = p["controls"]
    return (
        f"{p['donor']} -> {p['recipient']} @ L{p['donor_layer']}->L{p['recipient_layer']}: "
        f"transfer {p['transfer']['first_token']:.1%}, self {p['self_swap']['first_token']:.1%}, "
        f"retention {p['retention']:.1%} | controls: random {c['random_rotation']:.1%}, "
        f"shuffled {c['shuffled_keys']:.1%}, mean {c['mean_key']:.1%} | n_test {p['n_test']}"
    )
