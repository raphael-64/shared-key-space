"""Command line entry point: sks {build-facts, extract, e1, e2, e4, ci, ceiling}."""

from __future__ import annotations

import argparse
from collections import Counter

import yaml

COMMANDS = {
    "extract": "cache keys and recall for the config's models",
    "e1": "direct pairwise rotations with a per-pair layer search",
    "e2": "route every pair through a hub; needs e1's results",
    "e4": "grow the hub model by model, sweep anchor counts; needs e2's results",
    "ci": "hub ratio for every pair with bootstrap intervals; needs e1's and e4's results",
    "ceiling": "why a model's own key fails: self-swaps at more than one position",
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sks")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build-facts", help="build the fact set from CounterFact + Hernandez et al.")
    p.add_argument("--out", default="data/facts.jsonl")
    p.add_argument("--max-per-relation", type=int, default=2000)
    p.add_argument("--shots", type=int, default=0, help="few-shot examples per prompt")

    for name, text in COMMANDS.items():
        p = sub.add_parser(name, help=text)
        p.add_argument("--config", required=True)
        if name == "extract":
            p.add_argument("--model", help="only this model")

    args = parser.parse_args(argv)

    if args.cmd == "build-facts":
        from . import facts

        built = facts.build(max_per_relation=args.max_per_relation, shots=args.shots)
        facts.save(built, args.out)
        splits = Counter(f.split for f in built)
        relations = len({f.relation for f in built})
        print(f"{len(built)} facts over {relations} relations {dict(splits)} -> {args.out}")
        return

    from . import e1

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.cmd == "extract":
        e1.ensure_keys(cfg, e1.selected_facts(cfg), only=args.model)
    elif args.cmd == "e1":
        e1.run(cfg)
    elif args.cmd == "e2":
        from . import e2

        e2.run(cfg)
    elif args.cmd == "e4":
        from . import e4

        e1.ensure_keys(cfg, e1.selected_facts(cfg))
        e4.run(cfg)
    elif args.cmd == "ci":
        from . import ci

        ci.run(cfg)
    elif args.cmd == "ceiling":
        from . import ceiling

        ceiling.run(cfg)


if __name__ == "__main__":
    main()
