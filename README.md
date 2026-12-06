# Shared key space

A follow-up to Plato's Key (Hazy Research). Plato's Key showed that one rotation, fitted in
closed form, can move a fact's hidden state from one language model to another across model
families. This repo tests the system that suggests: every model maps into one shared space,
so a message from A to B never needs a map fitted for that pair.

Plato's Key already showed that chaining two pairwise maps (A to B to C) keeps a median 99%
of the direct map's accuracy over 47 chains, and asked whether all models could be aligned
in a single space. This repo fixes one hub, fits one map per model, and measures every
ordered pair through it.

On eight open models from five families, routing through a hub keeps a median **99.9%** of
the accuracy of a map fitted directly for each pair (95% interval 99.0–100.3%, over all 56
ordered pairs; mean 99.3%, worst pair 91.5%). Nothing is trained by gradient descent: maps
are fitted in closed form and layers are chosen on validation swaps. Eight models need 15
maps (two per model, except that the hub receives in its own space) where pairwise maps
need 56.

An animation of the idea is in [media/clip.html](media/clip.html) (open it in a browser).

## What is measured

A **key** is a model's hidden state at the last token of a subject ("The Eiffel Tower").
In a **swap**, the receiving model reads a prompt about one subject, and we overwrite its
state over that subject with a key for a different subject. The swap succeeds if the first
token the receiver produces is the answer for the new subject.

- **Direct:** the key comes from another model through a map fitted for that pair.
- **Hub:** the key goes through the sender's map into the hub model's space and out through
  the inverse of the receiver's map.
- **Own key:** the receiver's own key for the new subject. This is the ceiling.

Maps are orthogonal Procrustes rotations with one scale, fitted on facts both models recall.
Subjects are split into train (maps), validation (layer choice) and test (every number
below), so no subject crosses splits. Prompts carry three solved examples of the relation.

## Results

Models: Llama-3.2-3B, Llama-3.1-8B, Qwen3-0.6B, Qwen2.5-7B, Gemma-3-1B, Gemma-2-9B,
Mistral-7B, OLMo-2-7B (base models). All numbers are medians over ordered pairs on test
subjects.

| Question | Result | File |
| --- | --- | --- |
| Do direct maps work here? (replication) | 79.7% of swaps succeed against 83.9% for the receiver's own key; 96.6% of the ceiling kept (94.1–98.2%), 56 pairs | `results/e1/eight_models.json` |
| Does a hub lose anything against direct maps? | Llama-3.2-3B hub: 99.9% of direct accuracy (99.0–100.3%); mean 99.3%, worst pair 91.5%; the hub scores higher than direct on 22 of 56 pairs (see Limits) | `results/ci/eight_models.json` |
| Does the choice of hub matter? | Yes. Gemma-3-1B hub: 96.7% (95.6–98.2%) | `results/ci/eight_models.json` |
| Is one layer per model enough? | No. With one layer for sending and receiving the hub keeps 87.6% of direct; with a separate send and receive layer, 100.4% (three models) | `results/e2/three_models.json` |
| Does it hold as models are added? | Llama hub: 97.0% of the ceiling at 3 models, 95.2% at 8. Gemma hub: 97.1% to 90.7% | `results/e4/` |
| How many shared facts does a map need? | Llama hub, share of the ceiling kept: 71.3% with 500, 82.8% with 1,000, 90.9% with 2,500, 95.2% with all (4,000–7,800) | `results/e4/eight_models.json` |

Every model sends from a later layer than it receives at. With the Llama hub, send layers
are 17–26 and receive layers are 10–14.

### Where the key is written matters

The usual swap writes the key at the last subject token only. If the subject has several
tokens, the earlier ones stay in the prompt and still point at the old subject. Writing the
same key at every token of the subject changes nothing about the message and raises every
number:

| Direct maps, 56 pairs | Last token only | Every subject token |
| --- | --- | --- |
| Swaps that succeed | 57.2% | 79.7% |
| Receiver's own key | 64.9% | 83.9% |
| Controls (median; highest pair) | 5.4%; 11% | 15.1%; 26% |

Everything in the results table above uses the every-token write. The controls are a random
rotation, a map fitted on shuffled pairs, and the mean key; they rise too, because removing
the old subject helps any key, so compare against them and not against zero.

`results/ceiling/eight_models.json` has the diagnostic behind this: with a model's own
states, the last-token swap succeeds 64.5% of the time, and 89.4% when every subject token
is replaced (95.3% when both subjects have the same number of tokens).

## Limits

- Single facts with short answers, scored on the first token of the answer. Scoring the
  whole answer lowers swap success by about 1.5 points.
- Base models from 0.6B to 9B parameters. Nothing larger and no chat models were tried.
- Few-shot prompts. Without the solved examples, models often answer with filler words.
- A hub is one model at one layer. Which model matters, and we only compared two at scale.
- The two layer searches differ. Direct maps choose a send and a receive layer per pair from
  a grid of 14 layers per model; hub maps choose each model's layers from every layer. A
  full grid might raise the direct numbers, which would lower the hub's share of them. The
  hub scores higher than direct on 22 of 56 pairs, so the direct numbers are not an upper
  bound.
- Each model recalls 27–59% of the fact set; maps and swaps use only facts both models in a
  pair recall.
- This moves one subject's state. It is not a general channel for messages between models.

## Reproduce

Needs Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). Several models are gated on
Hugging Face: accept their licences and set `HF_TOKEN`.

```bash
uv sync
uv run sks build-facts --shots 3 --out data/facts_fs3.jsonl
```

Smoke test on three small ungated models (checks the code, not the science):

```bash
uv run sks e1 --config configs/smoke.yaml
uv run sks e2 --config configs/smoke.yaml
uv run sks e4 --config configs/smoke.yaml
uv run sks ci --config configs/smoke.yaml
```

The reported runs, in order. Each needs a GPU with about 40 GB for the larger models:

```bash
uv run sks e1 --config configs/three_models.yaml          # direct maps, three models
uv run sks e2 --config configs/three_models.yaml          # hub against direct; picks the hub
uv run sks e4 --config configs/eight_models.yaml          # grow the hub to eight models
uv run sks e4 --config configs/eight_models_gemma_hub.yaml
uv run sks e1 --config configs/eight_models.yaml          # direct maps for all 56 pairs
uv run sks ci --config configs/eight_models.yaml          # hub ratio with intervals
uv run sks e1 --config configs/eight_models_last_token.yaml
uv run sks ceiling --config configs/eight_models.yaml
```

`modal_app.py` runs the same commands on [Modal](https://modal.com) with one GPU per model
or pair; see its docstring. The results in `results/` were produced that way.

## Layout

```
src/shared_key_space/
  facts.py       fact set from CounterFact and Hernandez et al. (2024), split by subject
  keys.py        hidden states at the subject, and which facts a model recalls
  procrustes.py  the closed-form maps
  patch.py       writing a key into the receiver
  e1.py          direct maps for every pair, with a per-pair layer search
  e2.py          every pair through a hub; send and receive layers per model
  e4.py          growing the hub model by model; fewer anchors
  ci.py          hub against direct on the same swaps, bootstrap intervals
  ceiling.py     why a model's own key fails
configs/         one file per run
results/         the output of each reported run
```

Intervals are two-level bootstraps: pairs are resampled, and each pair's swaps are
resampled within it.

## Credit

The method, the swap test and the question of a shared space come from Plato's Key (Hazy
Research). The fact set is built from CounterFact (Meng et al., 2022) and the relations
dataset of Hernandez et al. (2024).
