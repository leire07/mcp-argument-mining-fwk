from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from .models import ConditionSummary, DecisionPrediction, EvaluationRow


def read_gold_after_prediction(path: Path, expected_case_id: str) -> str:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if value.get("case_id") != expected_case_id:
        raise ValueError(f"Gold case mismatch: expected {expected_case_id}, got {value.get('case_id')}")
    return str(value["correct_answer"])


def evaluate_predictions(predictions: list[DecisionPrediction], gold_files: dict[str, Path]) -> tuple[list[EvaluationRow], list[ConditionSummary]]:
    if not predictions:
        raise ValueError("No predictions to evaluate")
    rows = []
    for prediction in predictions:
        gold = read_gold_after_prediction(gold_files[prediction.case_id], prediction.case_id)
        rows.append(EvaluationRow(
            case_id=prediction.case_id, condition=prediction.condition,
            predicted_option=prediction.predicted_option, gold_option=gold,
            correct=prediction.predicted_option == gold, model=prediction.model, run_id=prediction.run_id,
        ))
    grouped: dict[str, list[EvaluationRow]] = defaultdict(list)
    for row in rows:
        grouped[row.condition.value].append(row)
    summaries = []
    for condition in sorted(grouped):
        items = grouped[condition]
        correct = sum(item.correct for item in items)
        summaries.append(ConditionSummary(
            condition=condition, n=len(items), correct=correct, incorrect=len(items) - correct,
            accuracy=correct / len(items),
        ))
    return rows, summaries


def write_evaluation(output: Path, rows: list[EvaluationRow], summaries: list[ConditionSummary]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fields = ["case_id", "condition", "predicted_option", "gold_option", "correct", "model", "run_id"]
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.model_dump(mode="json"))
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["condition", "n", "correct", "incorrect", "accuracy"])
        writer.writeheader()
        for summary in summaries:
            writer.writerow(summary.model_dump(mode="json"))
    (output / "evaluation.json").write_text(json.dumps({
        "predictions": [row.model_dump(mode="json") for row in rows],
        "summary": [item.model_dump(mode="json") for item in summaries],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
