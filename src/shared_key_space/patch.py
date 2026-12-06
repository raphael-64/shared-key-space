"""Write a key into a recipient's residual stream and read what it then says."""

from __future__ import annotations

from contextlib import contextmanager

import torch

from .keys import encode, first_subject_token
from .models import LM

# How a key is written into the recipient. "last": at the last subject token only.
# "repeat": the same key at every token of the base subject, so none of the base subject is
# left in the prompt (see ceiling.py for why). Set once per process from
# the config's `write` entry.
WRITE = "last"


def set_write(mode: str) -> None:
    global WRITE
    assert mode in ("last", "repeat"), mode
    WRITE = mode


@contextmanager
def patch_layer(lm: LM, layer: int, pos: torch.Tensor, vectors: torch.Tensor, seq_len: int):
    """Overwrite the output of block `layer` (1-based) at pos[i] with vectors[i]."""
    vectors = vectors.to(lm.device)
    rows = torch.arange(len(pos), device=lm.device)

    def hook(_module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] != seq_len:  # a cached generation step, not the prompt pass
            return None
        h[rows, pos] = vectors.to(h.dtype)
        return output

    handle = lm.layers[layer - 1].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def patch_positions(lm: LM, layer: int, rows, cols, vectors: torch.Tensor, seq_len: int):
    """Overwrite the output of block `layer` at every (rows[i], cols[i]) with vectors[i]:
    like patch_layer, but any number of positions per prompt."""

    def hook(_module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] != seq_len:
            return None
        h[rows, cols] = vectors.to(h.dtype)
        return output

    handle = lm.layers[layer - 1].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def run(
    lm: LM,
    prompts: list[str],
    subject_ends: list[int],
    layer: int | None = None,
    vectors: torch.Tensor | None = None,
    greedy_tokens: int = 0,
    subject_starts: list[int] | None = None,
) -> tuple[torch.Tensor, list[str] | None]:
    """Run prompts, optionally patching `vectors` in at the last subject token of `layer`
    (or at every subject token when WRITE is "repeat", which needs subject_starts).

    Returns the first predicted token ids and, if greedy_tokens > 0, the greedy continuations.
    """
    enc, pos, ok = encode(lm, prompts, subject_ends)
    assert bool(ok.all()), "prompt whose subject does not end on a token boundary"
    T = enc.input_ids.shape[1]

    @contextmanager
    def maybe_patch():
        if vectors is None:
            yield
        elif WRITE == "repeat":
            first = first_subject_token(lm, prompts, subject_starts)
            span = (pos - first + 1).clamp(min=1)
            rows = torch.repeat_interleave(torch.arange(len(pos), device=lm.device), span)
            offset = torch.cat([torch.arange(int(n), device=lm.device) for n in span])
            with patch_positions(
                lm, layer, rows, pos[rows] - offset, vectors.to(lm.device)[rows], T
            ):
                yield
        else:
            with patch_layer(lm, layer, pos, vectors, T):
                yield

    with maybe_patch():
        if greedy_tokens:
            gen = lm.model.generate(
                **enc,
                max_new_tokens=greedy_tokens,
                do_sample=False,
                pad_token_id=lm.tok.pad_token_id,
            )
            new = gen[:, T:]
            return new[:, 0].cpu(), lm.tok.batch_decode(new, skip_special_tokens=True)
        return lm.model(**enc).logits[:, -1].argmax(-1).cpu(), None
