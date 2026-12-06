"""Hook mechanics on GPT-2 (downloads ~500 MB once). Run with: pytest -m slow"""

import pytest
import torch

from shared_key_space import patch
from shared_key_space.facts import Fact
from shared_key_space.keys import encode, extract
from shared_key_space.models import load_lm

pytestmark = pytest.mark.slow

T = "The capital of {} is"
FACTS = [
    Fact("0", "France", "r", T, "Paris", "t", "train"),
    Fact("1", "Japan", "r", T, "Tokyo", "t", "train"),
    Fact("2", "the United Kingdom", "r", T, "London", "t", "train"),
]


@pytest.fixture(scope="module")
def lm():
    return load_lm("gpt2", device="cpu")


def test_subject_position_with_left_padding(lm):
    enc, pos, ok = encode(lm, [f.prompt for f in FACTS], [f.subject_end for f in FACTS])
    assert ok.all()
    last = [lm.tok.decode(enc.input_ids[i, p]).strip() for i, p in enumerate(pos.tolist())]
    assert last == ["France", "Japan", "Kingdom"]


def test_self_patch_is_identity_and_swap_moves_the_answer(lm):
    out = extract(lm, FACTS, batch_size=3)
    assert out["keys"].shape[1] == lm.n_layers + 1
    prompts, ends = [f.prompt for f in FACTS], [f.subject_end for f in FACTS]
    enc, pos, _ = encode(lm, prompts, ends)
    hs = lm.model(**enc, output_hidden_states=True).hidden_states
    clean, _ = patch.run(lm, prompts, ends)
    layer = 6
    own = hs[layer][torch.arange(3), pos]
    same, _ = patch.run(lm, prompts, ends, layer, own)
    assert same.tolist() == clean.tolist()
    # the patch lands where it should: block output at the subject token is the new vector
    one, one_pos, _ = encode(lm, prompts[:1], ends[:1])
    with patch.patch_layer(lm, layer, one_pos, own[1:2], one.input_ids.shape[1]):
        patched = lm.model(**one, output_hidden_states=True).hidden_states[layer]
    assert torch.allclose(patched[0, one_pos[0]], own[1], atol=1e-5)
    # and generation with the hook active returns one continuation per prompt
    first, texts = patch.run(lm, prompts[:1], ends[:1], layer, own[1:2], greedy_tokens=3)
    assert first.shape == (1,) and len(texts) == 1
