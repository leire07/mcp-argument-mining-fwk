"""Consolidate the frozen 55-case validation experiment without new inference."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


CONDITIONS = ["CASE_ONLY", "CASE_EVIDENCE", "CASE_PROPOSITIONS", "CASE_XAIF"]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def as_bool(value: str) -> bool:
    return value.casefold() == "true"


def classify_error(message: str) -> str:
    status = re.search(r"(?:status|error)[^0-9]*(4\d\d|5\d\d)", message, re.I)
    if status:
        return f"external_http_{status.group(1)}"
    if "sin valorar fragmentos" in message.casefold():
        return "agent_no_evidence_assessment"
    if "excedió el presupuesto" in message.casefold():
        return "agent_budget_exceeded"
    return "other_retrieval_error"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True)

    full_manifest_path = Path("data/external/casimedicos_arg/validation_all_eligible_v1/selection_manifest.json")
    pilot_manifest_path = Path("data/external/casimedicos_arg/validation_seed42_n20_v3/selection_manifest.json")
    full = read_json(full_manifest_path)
    pilot = read_json(pilot_manifest_path)
    selected = full["selected"]
    selected_ids = [item["case_id"] for item in selected]
    reused_ids = [item["case_id"] for item in pilot["selected"]]
    if len(selected_ids) != 55 or len(set(selected_ids)) != 55:
        raise ValueError("Expected exactly 55 unique eligible validation cases")
    if not set(reused_ids).issubset(selected_ids) or len(reused_ids) != 20:
        raise ValueError("Pilot cases do not match the frozen 55-case selection")
    full_hashes = {item["case_id"]: item["case_sha256"] for item in selected}
    pilot_hashes = {item["case_id"]: item["case_sha256"] for item in pilot["selected"]}
    if any(full_hashes[case_id] != pilot_hashes[case_id] for case_id in reused_ids):
        raise ValueError("A reused pilot case differs from the 55-case input")

    run_dirs: dict[str, Path] = {}
    failed_ids: list[str] = []
    for case_id in selected_ids:
        timestamp = "validation20_seed42_20260928" if case_id in reused_ids else "validation55_frozen_20260928"
        run_dir = Path("runs") / case_id / timestamp
        if (run_dir / "run_summary.json").exists():
            run_dirs[case_id] = run_dir
        else:
            failed_ids.append(case_id)
    if failed_ids != ["254_89", "337_31"]:
        raise ValueError(f"Unexpected failed cases: {failed_ids}")

    prediction_rows = []
    prediction_rows.extend(read_csv(Path("runs/decision_evaluation/validation20_seed42_gpt41mini_20260928/predictions.csv")))
    prediction_rows.extend(read_csv(Path("runs/decision_evaluation/validation20_seed42_gpt41mini_propositions_20260928/predictions.csv")))
    for path in sorted(Path("runs/decision_evaluation/validation55_new33_raw_20260928").glob("*/predictions.csv")):
        prediction_rows.extend(read_csv(path))
    keyed: dict[tuple[str, str], dict[str, str]] = {}
    for row in prediction_rows:
        key = (row["case_id"], row["condition"])
        if key in keyed:
            raise ValueError(f"Duplicate prediction: {key}")
        if row["model"] != "gpt-4.1-mini":
            raise ValueError(f"Unexpected model for {key}: {row['model']}")
        keyed[key] = row
    completed_ids = [case_id for case_id in selected_ids if case_id in run_dirs]
    expected_keys = {(case_id, condition) for case_id in completed_ids for condition in CONDITIONS}
    if set(keyed) != expected_keys:
        raise ValueError(f"Prediction key mismatch: missing={expected_keys - set(keyed)}, extra={set(keyed) - expected_keys}")

    wide_rows: list[dict[str, Any]] = []
    for case_id in completed_ids:
        items = {condition: keyed[(case_id, condition)] for condition in CONDITIONS}
        golds = {item["gold_option"] for item in items.values()}
        if len(golds) != 1:
            raise ValueError(f"Gold mismatch across conditions for {case_id}: {golds}")
        wide_rows.append({
            "case_id": case_id,
            "gold_option": next(iter(golds)),
            "case_only_prediction": items["CASE_ONLY"]["predicted_option"],
            "case_evidence_prediction": items["CASE_EVIDENCE"]["predicted_option"],
            "case_propositions_prediction": items["CASE_PROPOSITIONS"]["predicted_option"],
            "case_xaif_prediction": items["CASE_XAIF"]["predicted_option"],
            "case_only_correct": as_bool(items["CASE_ONLY"]["correct"]),
            "case_evidence_correct": as_bool(items["CASE_EVIDENCE"]["correct"]),
            "case_propositions_correct": as_bool(items["CASE_PROPOSITIONS"]["correct"]),
            "case_xaif_correct": as_bool(items["CASE_XAIF"]["correct"]),
            "prediction_origin": "reused_pilot" if case_id in reused_ids else "executed_validation55",
            "run_dir": run_dirs[case_id].as_posix(),
        })
    fields = list(wide_rows[0])
    with (args.output / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(wide_rows)

    field_by_condition = {
        "CASE_ONLY": "case_only_correct", "CASE_EVIDENCE": "case_evidence_correct",
        "CASE_PROPOSITIONS": "case_propositions_correct", "CASE_XAIF": "case_xaif_correct",
    }
    prediction_by_condition = {
        "CASE_ONLY": "case_only_prediction", "CASE_EVIDENCE": "case_evidence_prediction",
        "CASE_PROPOSITIONS": "case_propositions_prediction", "CASE_XAIF": "case_xaif_prediction",
    }
    metrics = {}
    for condition in CONDITIONS:
        correct = sum(bool(row[field_by_condition[condition]]) for row in wide_rows)
        metrics[condition] = {
            "n": len(wide_rows), "correct": correct, "incorrect": len(wide_rows) - correct,
            "accuracy": correct / len(wide_rows),
        }
    differences = {
        "EVIDENCE_minus_CASE_ONLY": 100 * (metrics["CASE_EVIDENCE"]["accuracy"] - metrics["CASE_ONLY"]["accuracy"]),
        "PROPOSITIONS_minus_EVIDENCE": 100 * (metrics["CASE_PROPOSITIONS"]["accuracy"] - metrics["CASE_EVIDENCE"]["accuracy"]),
        "XAIF_minus_PROPOSITIONS": 100 * (metrics["CASE_XAIF"]["accuracy"] - metrics["CASE_PROPOSITIONS"]["accuracy"]),
        "XAIF_minus_CASE_ONLY": 100 * (metrics["CASE_XAIF"]["accuracy"] - metrics["CASE_ONLY"]["accuracy"]),
    }
    transitions = {}
    consecutive = list(zip(CONDITIONS, CONDITIONS[1:]))
    for left, right in consecutive:
        left_field, right_field = field_by_condition[left], field_by_condition[right]
        fixes = [row["case_id"] for row in wide_rows if not row[left_field] and row[right_field]]
        regressions = [row["case_id"] for row in wide_rows if row[left_field] and not row[right_field]]
        transitions[f"{left}_incorrect_to_{right}_correct"] = {"count": len(fixes), "case_ids": fixes}
        transitions[f"{left}_correct_to_{right}_incorrect"] = {"count": len(regressions), "case_ids": regressions}
    changed_any = [
        row["case_id"] for row in wide_rows
        if len({row[prediction_by_condition[condition]] for condition in CONDITIONS}) > 1
    ]
    pair_changes = {}
    for left, right in consecutive:
        ids = [
            row["case_id"] for row in wide_rows
            if row[prediction_by_condition[left]] != row[prediction_by_condition[right]]
        ]
        pair_changes[f"{left}_to_{right}"] = {"count": len(ids), "case_ids": ids}
    all_same = [row["case_id"] for row in wide_rows if row["case_id"] not in set(changed_any)]

    partial_errors = []
    pipeline_checks = []
    for case_id, run_dir in run_dirs.items():
        run_summary = read_json(run_dir / "run_summary.json")
        pipeline_checks.append(run_summary["checks"])
        for error in run_summary.get("errors", []):
            message = error.get("message", str(error))
            partial_errors.append({
                "case_id": case_id, "stage": "retrieval", "condition": None,
                "agent": error.get("agent"), "error_type": classify_error(message),
                "error": message, "run_dir": run_dir.as_posix(), "fatal": False,
            })
    fatal_errors = [
        {
            "case_id": "254_89", "stage": "packaging_after_empty_argument_mining", "condition": None,
            "error_type": "missing_argument_mining_module_runs", "fatal": True,
            "error": "Retrieval returned zero EvidenceRecords; frozen argument mining produced empty outputs without segmentation/module_runs.json, so packaging failed.",
            "run_dir": "runs/254_89/validation55_frozen_20260928",
        },
        {
            "case_id": "337_31", "stage": "argument_mining_output_finalization", "condition": None,
            "error_type": "execution_interrupted_missing_module_runs", "fatal": True,
            "error": "Execution was interrupted before required segmentation/propositionalisation module_runs.json files and packaged run_summary.json were written; no retry was performed.",
            "run_dir": "runs/337_31/validation55_frozen_20260928",
        },
    ]
    error_document = {
        "fatal_errors": fatal_errors,
        "partial_pipeline_errors": partial_errors,
        "partial_error_counts_by_type": dict(Counter(item["error_type"] for item in partial_errors)),
        "decision_agent_errors": [],
    }
    (args.output / "errors.json").write_text(json.dumps(error_document, ensure_ascii=False, indent=2), encoding="utf-8")

    audits = []
    audits.extend(read_json(Path("runs/decision_evaluation/validation20_seed42_gpt41mini_20260928/run_manifest.json"))["prompt_audits"])
    audits.extend(read_json(Path("runs/decision_evaluation/validation20_seed42_gpt41mini_propositions_20260928/run_manifest.json"))["prompt_audits"])
    for path in sorted(Path("runs/decision_evaluation/validation55_new33_raw_20260928").glob("*/run_manifest.json")):
        audits.extend(read_json(path)["prompt_audits"])
    if len(audits) != 4 * len(completed_ids) or not all(item["passed"] for item in audits):
        raise ValueError("Prompt audit coverage or status is invalid")
    if not all(not checks["gold_answer_exposed_to_pipeline"] for checks in pipeline_checks):
        raise ValueError("A completed pipeline run exposed gold")

    summary = {
        "dataset": {
            "name": "HiTZ/casimedicos-arg", "configuration": "en", "split": "validation",
            "validation_cases": 63, "eligible_cases": 55, "completed_cases": len(completed_ids),
            "failed_cases": len(failed_ids), "excluded_null_text": full["pre_sampling_exclusions"],
            "test_used": False,
        },
        "metrics": metrics,
        "accuracy_differences_percentage_points": differences,
        "transitions": transitions,
        "agreement": {
            "all_conditions_same": {"count": len(all_same), "case_ids": all_same},
            "any_prediction_changed": {"count": len(changed_any), "case_ids": changed_any},
            "consecutive_changes": pair_changes,
        },
        "execution": {
            "reused_cases": len(reused_ids), "reused_case_ids": reused_ids,
            "newly_executed_complete_cases": len(completed_ids) - len(reused_ids),
            "newly_executed_case_ids": [case_id for case_id in completed_ids if case_id not in reused_ids],
            "failed_case_ids": failed_ids, "replacement_cases": [],
        },
        "errors": {
            "fatal_count": len(fatal_errors), "partial_pipeline_error_count": len(partial_errors),
            "partial_error_case_count": len({item["case_id"] for item in partial_errors}),
            "partial_error_counts_by_type": error_document["partial_error_counts_by_type"],
            "decision_agent_error_count": 0,
        },
        "gold_isolation": {
            "gold_answer_exposed_to_pipeline": False,
            "gold_answer_exposed_to_decision_agent": False,
            "gold_loaded_only_after_prediction": True,
            "prompt_audits_passed": len(audits),
        },
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    exemplar = read_json(run_dirs[completed_ids[0]] / "run_summary.json")
    config = {
        "status": "frozen", "dataset_manifest": full_manifest_path.as_posix(),
        "eligibility_rule": "validation row text is not null", "selection_seed": 42,
        "model": "gpt-4.1-mini", "temperature": 0.0, "structured_output": True,
        "conditions": CONDITIONS, "decision_agent": "clinical_decision.agent.ClinicalDecisionAgent",
        "evaluator": "clinical_decision.evaluation.evaluate_predictions",
        "retrieval": exemplar["configuration"]["retrieval"],
        "argument_mining": exemplar["configuration"]["argument_mining"],
        "candidate_generation": exemplar["configuration"]["candidate_generation"],
        "pilot_predictions": [
            "runs/decision_evaluation/validation20_seed42_gpt41mini_20260928/predictions.csv",
            "runs/decision_evaluation/validation20_seed42_gpt41mini_propositions_20260928/predictions.csv",
        ],
        "new_prediction_root": "runs/decision_evaluation/validation55_new33_raw_20260928",
        "pipeline_run_locations": {case_id: run_dirs[case_id].as_posix() for case_id in completed_ids},
        "gold_answer_exposed_to_pipeline": False,
        "gold_answer_exposed_to_decision_agent": False,
        "test_used": False,
    }
    (args.output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = """# Frozen CasiMedicos-Arg validation evaluation

This experiment evaluates the frozen pipeline on every CasiMedicos-Arg `en/validation` row with non-null `text`. The four conditions are `CASE_ONLY`, `CASE_EVIDENCE`, `CASE_PROPOSITIONS`, and `CASE_XAIF`. The 20-case pilot predictions are reused; only previously unprocessed cases were sent through the pipeline and DecisionAgent. Failed cases are retained in `errors.json` and are never replaced.

Gold answers are stored separately from model inputs and are opened only after predictions have been written. TEST is not read. EvidenceRecords, propositions, and xAIF remain under `runs/<case_id>/` and are referenced by `config.json`.

Reproduce selection with:

```powershell
.\\.venv\\Scripts\\python.exe -X utf8 experiments\\casimedicos_decision_validation\\prepare_validation.py --output data\\external\\casimedicos_arg\\validation_all_eligible_v1 --seed 42 --n 55
```

The frozen pipeline uses `experiments/casimedicos_decision_validation/run_e2e_batch.py`; decision inference uses `run_decision_batch.py`. Consolidate already-generated results with:

```powershell
.\\.venv\\Scripts\\python.exe -X utf8 experiments\\casimedicos_decision_validation\\aggregate_validation55.py --output runs\\decision_evaluation\\validation55_frozen_gpt41mini_20260928
```
"""
    (args.output / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
