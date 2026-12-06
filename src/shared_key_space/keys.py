"""Key extraction: the hidden state at the last subject token, at every layer.

One forward pass per fact gives both the keys and the model's own answer, so the same pass
decides which facts the model recalls (first predicted token == first token of the answer).
"""

from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm

from .facts import Fact
from .models import LM


def encode(lm: LM, prompts: list[str], subject_ends: list[int]):
    """Tokenize left-padded and locate the last subject token of each prompt.

    The position is found by tokenizing the prompt up to the end of the subject, which works
    for any tokenizer (no reliance on offset mappings). `ok[i]` is False when that prefix is
    not a token-level prefix of the full prompt, i.e. the subject's last token also swallows
    text after it; such prompts should be dropped.
    """
    bos = lm.bos
    prompts = [bos + p for p in prompts]
    subject_ends = [len(bos) + e for e in subject_ends]
    enc = lm.tok(prompts, return_tensors="pt", padding=True)
    T = enc.input_ids.shape[1]
    lengths = enc.attention_mask.sum(1).tolist()
    prefix_ids = lm.tok([p[:e] for p, e in zip(prompts, subject_ends)])["input_ids"]
    pos, ok = [], []
    for i, ids in enumerate(prefix_ids):
        start = T - lengths[i]
        ok.append(len(ids) > 0 and enc.input_ids[i, start : start + len(ids)].tolist() == ids)
        pos.append(start + len(ids) - 1)
    return enc.to(lm.device), torch.tensor(pos, device=lm.device), torch.tensor(ok)


def first_subject_token(lm: LM, prompts: list[str], subject_starts: list[int]) -> torch.Tensor:
    """Position of each subject's first token, in the same left-padded encoding `encode`
    produces, from the tokenizer's character offsets (needs a fast tokenizer). A token that
    straddles the subject's first character counts as part of the subject."""
    bos = lm.bos
    off = lm.tok([bos + p for p in prompts], return_tensors="pt", padding=True,
                 return_offsets_mapping=True)  # fmt: skip
    starts = torch.tensor([len(bos) + s for s in subject_starts])
    inside = off.attention_mask.bool() & (off.offset_mapping[..., 1] > starts[:, None])
    return inside.int().argmax(1).to(lm.device)


def answer_token(lm: LM, answer: str) -> int:
    """First non-whitespace token of the answer as it would follow the prompt."""
    ids = lm.tok(" " + answer, add_special_tokens=False)["input_ids"]
    for i in ids:
        if lm.tok.decode([i]).strip():
            return i
    return ids[0]


@torch.no_grad()
def extract(lm: LM, facts: list[Fact], batch_size: int = 64) -> dict:
    """Returns per-fact recall info for all facts, and keys [n_recalled, L+1, d] (float16)
    for the facts the model recalls."""
    pred, target, valid, keys = [], [], [], []
    for i in tqdm(range(0, len(facts), batch_size), desc=f"extract {lm.name}"):
        batch = facts[i : i + batch_size]
        enc, pos, ok = encode(lm, [f.prompt for f in batch], [f.subject_end for f in batch])
        out = lm.model(**enc, output_hidden_states=True)
        p = out.logits[:, -1].argmax(-1).cpu()
        t = torch.tensor([answer_token(lm, f.answer) for f in batch])
        rows = torch.arange(len(batch), device=lm.device)
        k = torch.stack([h[rows, pos] for h in out.hidden_states], dim=1)  # [B, L+1, d]
        recalled = ok & (p == t)
        keys.append(k[recalled.to(lm.device)].to(torch.float16).cpu())
        pred.append(p)
        target.append(t)
        valid.append(ok)
    pred, target, valid = torch.cat(pred), torch.cat(target), torch.cat(valid)
    recalled = valid & (pred == target)
    return {
        "model": lm.name,
        "fact_ids": [f.id for f in facts],
        "target": target,  # first answer token under this model's tokenizer
        "valid": valid,
        "recalled": recalled,
        "key_ids": [f.id for f, r in zip(facts, recalled.tolist()) if r],
        "keys": torch.cat(keys),
    }


class KeyStore:
    """Cached extraction for one model."""

    def __init__(self, path: str | Path):
        d = torch.load(path, weights_only=True)
        self.model: str = d["model"]
        self.keys: torch.Tensor = d["keys"]
        self.row = {fid: i for i, fid in enumerate(d["key_ids"])}
        self.target = dict(zip(d["fact_ids"], d["target"].tolist()))
        self.recalled = set(d["key_ids"])
        self.n_facts = len(d["fact_ids"])

    def get(self, fact_ids: list[str], layer: int) -> torch.Tensor:
        """Keys at `layer` (1-based block output; 0 = embeddings) as float32 [n, d]."""
        rows = torch.tensor([self.row[f] for f in fact_ids])
        return self.keys[rows, layer].float()
