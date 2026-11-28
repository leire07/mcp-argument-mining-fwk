from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from clinical_retrieval.config import Settings
from .dataset import adapt_csv
from .relation_pilot import run_gold_relation_pilot, run_oracle_relation_pilot
from .graph_pilot import run_graph_construction_pilot
from .attack_pilot import run_attack_all_pairs, run_attack_oracle
from .candidate_discovery import run_candidate_relation_pilot
from .claim_target_graph_pilot import run_claim_target_graph_pilot


def main():
    parser = argparse.ArgumentParser(description="Agentic argument-construction utilities")
    sub = parser.add_subparsers(dest="command", required=True)

    adapt = sub.add_parser("adapt-casimedicos", help="Adapt a local Hugging Face CasiMedicos-Arg CSV")
    adapt.add_argument("--source", type=Path, required=True)
    adapt.add_argument("--output", type=Path, required=True)
    adapt.add_argument("--max-cases", type=int, default=5)

    relations = sub.add_parser(
        "pilot-relations",
        help="Classify relations over gold CasiMedicos-Arg components and score against hidden gold relations",
    )
    relations.add_argument("--adapted-root", type=Path, required=True)
    relations.add_argument("--output", type=Path, required=True)
    relations.add_argument("--max-cases", type=int, default=5)
    relations.add_argument("--batch-size", type=int, default=25)

    oracle = sub.add_parser("oracle-pairs", help="Diagnose relation classification on gold relation endpoints only")
    oracle.add_argument("--adapted-root", type=Path, required=True)
    oracle.add_argument("--output", type=Path, required=True)
    oracle.add_argument("--max-cases", type=int, default=5)
    oracle.add_argument("--batch-size", type=int, default=25)

    graph = sub.add_parser("graph-pilot", help="Construct a global graph from gold components")
    graph.add_argument("--adapted-root", type=Path, required=True)
    graph.add_argument("--output", type=Path, required=True)
    graph.add_argument("--max-cases", type=int, default=5)
    graph.add_argument("--fewshot-source", type=Path, default=Path("data/external/abstrct/validation_en_all.csv"))

    attack = sub.add_parser("attack-oracle", help="Run the mechanism-guided AttackAgent oracle diagnostic")
    attack.add_argument("--adapted-root", type=Path, required=True)
    attack.add_argument("--output", type=Path, required=True)
    attack.add_argument("--max-cases", type=int, default=5)

    attack_all = sub.add_parser("attack-all-pairs", help="Run AttackAgent on all directed component pairs")
    attack_all.add_argument("--adapted-root", type=Path, required=True)
    attack_all.add_argument("--output", type=Path, required=True)
    attack_all.add_argument("--max-cases", type=int, default=5)

    candidates = sub.add_parser("candidate-pilot", help="Discover directed argumentative candidate pairs")
    candidates.add_argument("--adapted-root", type=Path, required=True)
    candidates.add_argument("--output", type=Path, required=True)
    candidates.add_argument("--max-cases", type=int, default=5)

    claim_graph = sub.add_parser("claim-target-graph", help="Run the target=Claim graph diagnostic")
    claim_graph.add_argument("--adapted-root", type=Path, required=True)
    claim_graph.add_argument("--output", type=Path, required=True)
    claim_graph.add_argument("--max-cases", type=int, default=5)

    args = parser.parse_args()
    if args.command == "adapt-casimedicos":
        manifest = adapt_csv(args.source, args.output, args.max_cases)
        print(f"Adapted {len(manifest)} cases to {args.output}")
        print(f"Relation endpoint mapping warnings: {sum(x['warnings'] for x in manifest)}")
    elif args.command == "pilot-relations":
        report = asyncio.run(
            run_gold_relation_pilot(
                adapted_root=args.adapted_root,
                output=args.output,
                settings=Settings.from_env(),
                max_cases=args.max_cases,
                batch_size=args.batch_size,
            )
        )
        print(json.dumps(report["aggregate_metrics"], indent=2))
        print(f"Full report: {args.output / 'report.json'}")
    elif args.command == "oracle-pairs":
        report = asyncio.run(
            run_oracle_relation_pilot(
                adapted_root=args.adapted_root,
                output=args.output,
                settings=Settings.from_env(),
                max_cases=args.max_cases,
                batch_size=args.batch_size,
            )
        )
        print(json.dumps(report["metrics"], indent=2))
        print(f"Full report: {args.output / 'report.md'}")
    elif args.command == "graph-pilot":
        report = asyncio.run(
            run_graph_construction_pilot(
                adapted_root=args.adapted_root,
                output=args.output,
                settings=Settings.from_env(),
                max_cases=args.max_cases,
            )
        )
        print(json.dumps(report["metrics"], indent=2))
        print(f"Full report: {args.output / 'report.md'}")
    elif args.command == "attack-oracle":
        metrics = asyncio.run(run_attack_oracle(
            adapted_root=args.adapted_root, output=args.output,
            settings=Settings.from_env(), max_cases=args.max_cases,
        ))
        print(json.dumps(metrics, indent=2))
        print(f"Full report: {args.output / 'report.md'}")
    elif args.command == "attack-all-pairs":
        metrics = asyncio.run(run_attack_all_pairs(
            adapted_root=args.adapted_root, output=args.output,
            settings=Settings.from_env(), max_cases=args.max_cases,
        ))
        print(json.dumps(metrics, indent=2))
        print(f"Full report: {args.output / 'report.md'}")
    elif args.command == "candidate-pilot":
        metrics = asyncio.run(run_candidate_relation_pilot(
            adapted_root=args.adapted_root, output=args.output,
            settings=Settings.from_env(), max_cases=args.max_cases,
        ))
        print(json.dumps(metrics, indent=2))
        print(f"Full report: {args.output / 'report.md'}")
    elif args.command == "claim-target-graph":
        metrics = asyncio.run(run_claim_target_graph_pilot(
            adapted_root=args.adapted_root, output=args.output,
            settings=Settings.from_env(), max_cases=args.max_cases,
        ))
        print(json.dumps(metrics, indent=2))
        print(f"Full report: {args.output / 'report.md'}")


if __name__ == "__main__":
    main()