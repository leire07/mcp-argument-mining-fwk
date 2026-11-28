"""Run and package one fully observable CasiMedicos end-to-end execution."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from package_run import package


ROOT = Path(__file__).resolve().parents[2]


def invoke(command: list[str], *, allow_partial: bool = False) -> None:
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode and not allow_partial:
        raise SystemExit(completed.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/selected_oamf_configuration.yaml"))
    parser.add_argument("--registry", type=Path, default=Path("configs/oamf_public_modules.yaml"))
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    parser.add_argument("--gold-dataset", type=Path, default=Path("data/external/casimedicos_arg/train_en_all.csv"))
    parser.add_argument("--timestamp", help="UTC run identifier; defaults to current YYYYmmddTHHMMSSZ")
    args = parser.parse_args()

    case_path = (ROOT / args.case).resolve() if not args.case.is_absolute() else args.case
    case = json.loads(case_path.read_text(encoding="utf-8-sig"))
    case_id = case["case_id"]
    timestamp = args.timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_root = (ROOT / args.output_root).resolve() if not args.output_root.is_absolute() else args.output_root
    run_dir = output_root / case_id / timestamp
    if run_dir.exists():
        raise SystemExit(f"Run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True)

    retrieval_parent = run_dir / "_retrieval"
    invoke([
        sys.executable, "-X", "utf8", "-m", "clinical_retrieval",
        "--case", str(case_path), "--output", str(retrieval_parent),
    ], allow_partial=True)
    retrieval_run = retrieval_parent / case_id
    evidence_path = retrieval_run / "evidence.json"
    if not evidence_path.exists():
        raise SystemExit(f"Retrieval did not produce evidence: {retrieval_run}")

    argument_run = run_dir / "_argument_mining"
    config_path = (ROOT / args.config).resolve() if not args.config.is_absolute() else args.config
    registry_path = (ROOT / args.registry).resolve() if not args.registry.is_absolute() else args.registry
    invoke([
        sys.executable, "-X", "utf8", "-m", "argument_mining", "run-frozen",
        "--evidence", str(evidence_path), "--config", str(config_path),
        "--registry", str(registry_path),
        "--experiment-id", f"casimedicos-{case_id}-e2e-{timestamp}",
        "--dataset-version", "HiTZ/casimedicos-arg:en",
        "--output", str(argument_run),
    ])

    gold_dataset = (ROOT / args.gold_dataset).resolve() if not args.gold_dataset.is_absolute() else args.gold_dataset
    summary = package(case_path, retrieval_run, argument_run, run_dir, gold_dataset)
    print(json.dumps({"run_dir": str(run_dir), "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
