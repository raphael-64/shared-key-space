import random

from shared_key_space.e1 import layer_candidates, make_swaps
from shared_key_space.facts import Fact, load, save, split_of


def fact(i, subject, answer, relation="r"):
    return Fact(
        str(i), subject, relation, "The capital of {} is", answer, "test", split_of(subject)
    )


def test_prompt_and_subject_end():
    f = fact(0, "France", "Paris")
    assert f.prompt == "The capital of France is"
    assert f.prompt[: f.subject_end] == "The capital of France"


def test_split_is_by_subject_and_roundtrips(tmp_path):
    assert split_of("France") == split_of("france")
    facts = [fact(i, f"S{i}", "x") for i in range(300)]
    assert {f.split for f in facts} == {"train", "val", "test"}
    save(facts, tmp_path / "f.jsonl")
    assert load(tmp_path / "f.jsonl") == facts


def test_swaps_share_relation_and_differ_in_answer():
    facts = [fact(i, f"S{i}", "a", "r1" if i % 2 else "r2") for i in range(40)]
    target = {f.id: int(f.id) % 3 for f in facts}
    swaps = make_swaps(facts, facts, target, random.Random(0), 25)
    assert len(swaps) == 25
    for s, b in swaps:
        assert s.relation == b.relation and target[s.id] != target[b.id]


def test_layer_candidates():
    assert layer_candidates(28, 8) == [1, 5, 8, 12, 16, 20, 23, 27]
    assert layer_candidates(6, "all") == [1, 2, 3, 4, 5]
    assert layer_candidates(4, 8) == [1, 2, 3]


def test_few_shot_context_never_shows_a_tested_answer():
    from shared_key_space.facts import with_shots

    answers = ["Paris", "Paris", "Rome", "Rome", "Rome", "Lima", "Oslo", "Bern"]
    facts = [fact(i, f"S{i}", answers[i % len(answers)]) for i in range(400)]
    out = with_shots(facts, 3)
    context = out[0].context
    assert context.count("\n") == 3 and all(f.context == context for f in out)
    shown = {line.rsplit(" ", 1)[1] for line in context.strip().split("\n")}
    assert len(shown) == 3 and not shown & {f.answer for f in out}
    f = out[0]
    assert f.prompt.endswith(f"The capital of {f.subject} is")
    assert f.prompt[: f.subject_end].endswith(f.subject)
