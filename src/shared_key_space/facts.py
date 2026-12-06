"""The fact set: subject-relation-answer triples with a prompt template.

Built from CounterFact's true facts and the factual relations of Hernandez et al. (2024).
Which facts a given model actually recalls is decided later,
at key-extraction time (see keys.py); this file only builds the candidate pool and the
subject-level train/val/test split.
"""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

HERNANDEZ_RAW = "https://raw.githubusercontent.com/evandez/relations/main/data/factual/{}.json"
HERNANDEZ_FACTUAL = [
    "city_in_country", "company_ceo", "company_hq", "country_capital_city", "country_currency",
    "country_language", "country_largest_city", "food_from_country", "landmark_in_country",
    "landmark_on_continent", "person_band_lead_singer", "person_father", "person_mother",
    "person_native_language", "person_occupation", "person_plays_instrument",
    "person_plays_position_in_sport", "person_plays_pro_sport", "person_university",
    "pokemon_evolutions", "presidents_birth_year", "presidents_election_year",
    "product_by_company", "star_constellation", "superhero_archnemesis", "superhero_person",
]  # fmt: skip


@dataclass(frozen=True)
class Fact:
    id: str
    subject: str
    relation: str
    template: str  # contains exactly one "{}" where the subject goes
    answer: str
    source: str
    split: str  # train | val | test, assigned by subject
    context: str = ""  # few-shot examples of the same relation, placed before the prompt

    @property
    def prompt(self) -> str:
        return self.context + self.template.replace("{}", self.subject)

    @property
    def subject_start(self) -> int:
        """Character index where the subject begins in the prompt."""
        return len(self.context) + self.template.index("{}")

    @property
    def subject_end(self) -> int:
        """Character index just past the subject in the prompt."""
        return len(self.context) + self.template.index("{}") + len(self.subject)


def split_of(subject: str) -> str:
    """Deterministic 60/15/25 split by subject, so no subject crosses splits."""
    bucket = int(hashlib.sha1(subject.lower().encode()).hexdigest(), 16) % 100
    return "train" if bucket < 60 else "val" if bucket < 75 else "test"


def _counterfact():
    from datasets import load_dataset

    for row in load_dataset("azhx/counterfact", split="train+test"):
        rr = row["requested_rewrite"]
        yield (
            rr["subject"],
            f"cf:{rr['relation_id']}",
            rr["prompt"],
            rr["target_true"]["str"],
            "counterfact",
        )


def _hernandez():
    for name in HERNANDEZ_FACTUAL:
        with urllib.request.urlopen(HERNANDEZ_RAW.format(name), timeout=30) as r:
            rel = json.load(r)
        template = rel["prompt_templates"][0]
        for s in rel["samples"]:
            yield s["subject"], f"hz:{name}", template, s["object"], "hernandez"


def with_shots(facts: list[Fact], shots: int) -> list[Fact]:
    """Give every fact the same few solved examples of its relation as context.

    Bare prompts make models answer with filler ("the", "a") far more often than they lack
    the fact; a few examples fix the format (as in Hernandez et al.). The examples are the
    training facts with the relation's rarest answers. They are removed from the set, and so
    is every fact that shares an answer with them, so no prompt ever shows the answer it is
    testing for, nor the answer of a fact it could be swapped with.
    """
    by_relation: dict[str, list[Fact]] = defaultdict(list)
    for f in facts:
        by_relation[f.relation].append(f)
    out: list[Fact] = []
    for relation in sorted(by_relation):
        group = by_relation[relation]
        freq = Counter(f.answer.lower() for f in group)
        demos, used = [], set()
        for f in sorted(group, key=lambda f: (freq[f.answer.lower()], f.id)):
            if f.split == "train" and f.answer.lower() not in used:
                demos.append(f)
                used.add(f.answer.lower())
            if len(demos) == shots:
                break
        context = "".join(f"{d.template.replace('{}', d.subject)} {d.answer}\n" for d in demos)
        out.extend(replace(f, context=context) for f in group if f.answer.lower() not in used)
    return out


def build(
    max_per_relation: int = 2000, min_per_relation: int = 50, seed: int = 0, shots: int = 0
) -> list[Fact]:
    by_relation: dict[str, list[Fact]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for subject, relation, template, answer, source in [*_counterfact(), *_hernandez()]:
        subject, answer = subject.strip(), answer.strip()
        key = (subject.lower(), relation)
        if not subject or not answer or template.count("{}") != 1 or key in seen:
            continue
        prompt = template.replace("{}", subject)
        if answer.lower() in prompt.lower():  # answer readable off the prompt
            continue
        seen.add(key)
        fid = hashlib.sha1(f"{relation}|{subject}".encode()).hexdigest()[:12]
        by_relation[relation].append(
            Fact(fid, subject, relation, template, answer, source, split_of(subject))
        )

    rng = random.Random(seed)
    facts: list[Fact] = []
    for relation in sorted(by_relation):
        group = by_relation[relation]
        if len(group) < min_per_relation:
            continue
        rng.shuffle(group)
        facts.extend(group[:max_per_relation])
    return with_shots(facts, shots) if shots else facts


def save(facts: list[Fact], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for fact in facts:
            f.write(json.dumps(asdict(fact), ensure_ascii=False) + "\n")


def load(path: str | Path) -> list[Fact]:
    with Path(path).open() as f:
        return [Fact(**json.loads(line)) for line in f]
