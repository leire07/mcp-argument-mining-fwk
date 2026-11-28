"""Compare frozen baseline and English-Debate-augmented xAIF with GPT-5.

This isolated runner reuses existing artifacts and invokes only the existing
ClinicalDecisionAgent.  It does not rerun retrieval, argument mining, or the
Attack classifier.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FROZEN_CONFIG = (
    ROOT / "runs/decision_evaluation/validation55_frozen_gpt41mini_20260928/config.json"
)
DEFAULT_ATTACK_RUN = (
    ROOT
    / "runs/decision_evaluation/validation53_attack_english_debate_20261003T123559Z"
)
BRANCHES = ("XAIF_BASELINE", "XAIF_ATTACK_ENGLISH_DEBATE")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def run_one(case_id: str, branch: str, case_run: Path, output_root: Path) -> dict[str, Any]:
    output = output_root / "decision" / branch / case_id
    log = output_root / "logs" / branch / f"{case_id}.log"
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "clinical_decision",
        "--case-runs",
        str(case_run),
        "--output",
        str(output),
        "--model",
        "gpt-5",
        "--temperature",
        "0.0",
        "--run-id",
        f"gpt5-xaif-attack-comparison-{branch.lower()}-{case_id}",
        "--conditions",
        "CASE_XAIF",
    ]
    started = time.monotonic()
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = round(time.monotonic() - started, 3)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(completed.stdout, encoding="utf-8")
    ok = completed.returncode == 0 and (output / "predictions.csv").is_file()
    return {
        "case_id": case_id,
        "branch": branch,
        "status": "completed" if ok else "failed",
        "returncode": completed.returncode,
        "elapsed_seconds": elapsed,
        "log": str(log.resolve()),
    }


def read_prediction(path: Path, branch: str) -> dict[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1 or rows[0]["condition"] != "CASE_XAIF":
        raise ValueError(f"Unexpected prediction rows in {path}")
    row = rows[0]
    return {
        "case_id": row["case_id"],
        "branch": branch,
        "predicted_option": row["predicted_option"],
        "gold_option": row["gold_option"],
        "correct": row["correct"],
        "model": row["model"],
        "run_id": row["run_id"],
    }


def aggregate(output: Path, runs: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    for item in runs:
        if item["status"] == "completed":
            rows.append(
                read_prediction(
                    output / "decision" / item["branch"] / item["case_id"] / "predictions.csv",
                    item["branch"],
                )
            )
    fields = ["case_id", "branch", "predicted_option", "gold_option", "correct", "model", "run_id"]
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    by_case: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        by_case.setdefault(row["case_id"], {})[row["branch"]] = row
    paired = {case_id: value for case_id, value in by_case.items() if set(value) == set(BRANCHES)}

    metrics: dict[str, Any] = {}
    for branch in BRANCHES:
        branch_rows = [row for row in rows if row["branch"] == branch]
        correct = sum(row["correct"].lower() == "true" for row in branch_rows)
        metrics[branch] = {
            "correct": correct,
            "total": len(branch_rows),
            "accuracy": correct / len(branch_rows) if branch_rows else None,
        }

    corrections = [
        case_id
        for case_id, value in paired.items()
        if value[BRANCHES[0]]["correct"].lower() == "false"
        and value[BRANCHES[1]]["correct"].lower() == "true"
    ]
    regressions = [
        case_id
        for case_id, value in paired.items()
        if value[BRANCHES[0]]["correct"].lower() == "true"
        and value[BRANCHES[1]]["correct"].lower() == "false"
    ]
    changed = [
        case_id
        for case_id, value in paired.items()
        if value[BRANCHES[0]]["predicted_option"] != value[BRANCHES[1]]["predicted_option"]
    ]
    failed = [item for item in runs if item["status"] != "completed"]
    return {
        "status": "completed" if len(paired) == 53 else "partial",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": "gpt-5",
        "temperature": 0.0,
        "paired_cases": len(paired),
        "metrics": metrics,
        "attack_effect": {
            "corrections": len(corrections),
            "correction_case_ids": corrections,
            "regressions": len(regressions),
            "regression_case_ids": regressions,
            "prediction_changes": len(changed),
            "prediction_change_case_ids": changed,
        },
        "failed_runs": failed,
        "retrieval_rerun": False,
        "argument_mining_rerun": False,
        "attack_model_rerun": False,
        "gold_used_by_decision_agent": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-config", type=Path, default=DEFAULT_FROZEN_CONFIG)
    parser.add_argument("--attack-run", type=Path, default=DEFAULT_ATTACK_RUN)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True)

    frozen = read_json(args.frozen_config)
    baseline_locations = frozen["pipeline_run_locations"]
    attack_staging = args.attack_run / "staged_case_runs"
    if len(baseline_locations) != 53:
        raise ValueError(f"Expected 53 frozen cases, found {len(baseline_locations)}")

    cases: list[dict[str, str]] = []
    for case_id, relative in baseline_locations.items():
        baseline = (ROOT / relative).resolve()
        attack = (attack_staging / case_id).resolve()
        for run_dir in (baseline, attack):
            for name in ("00_input.json", "08_graph.predicted.xaif.json", "gold_answer.private.json"):
                if not (run_dir / name).is_file():
                    raise FileNotFoundError(run_dir / name)
        cases.append({"case_id": case_id, "baseline": str(baseline), "attack": str(attack)})

    write_json(
        args.output / "config.json",
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": "gpt-5",
            "temperature": 0.0,
            "condition": "CASE_XAIF",
            "branches": list(BRANCHES),
            "cases": 53,
            "frozen_config": str(args.frozen_config.resolve()),
            "attack_artifacts": str(args.attack_run.resolve()),
            "retrieval_rerun": False,
            "argument_mining_rerun": False,
            "attack_model_rerun": False,
            "gold_used_by_decision_agent": False,
        },
    )

    runs: list[dict[str, Any]] = []
    for position, case in enumerate(cases, start=1):
        case_id = case["case_id"]
        for branch, key in ((BRANCHES[0], "baseline"), (BRANCHES[1], "attack")):
            print(f"{position:02d}/53 {case_id} {branch}", flush=True)
            runs.append(run_one(case_id, branch, Path(case[key]), args.output))
    summary = aggregate(args.output, runs)
    summary["runs"] = runs
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
