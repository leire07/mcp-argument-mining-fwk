"""Fuse existing RelationAgent and English Debate predictions on shared oracle pairs."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
BASELINE_PATH = (
    REPO_ROOT
    / "outputs"
    / "agentic_argument_construction"
    / "oracle_relation_pilot_after_5"
    / "predictions.json"
)
ATTACK_PATH = (
    REPO_ROOT
    / "experiments"
    / "raruidol_ari_attack_oracle"
    / "english_debate"
    / "predictions.json"
)
LABELS = ("none", "support", "attack")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def pair_key(row: dict) -> tuple[str, str, str, str, str]:
    return (
        row["case_id"],
        row["source_component_id"],
        row["target_component_id"],
        row.get("source_text", row.get("source")),
        row.get("target_text", row.get("target")),
    )


def metrics(rows: list[dict], prediction_field: str) -> dict:
    result: dict = {}
    for label in LABELS:
        tp = sum(row["gold"] == label and row[prediction_field] == label for row in rows)
        fp = sum(row["gold"] != label and row[prediction_field] == label for row in rows)
        fn = sum(row["gold"] == label and row[prediction_field] != label for row in rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "gold": sum(row["gold"] == label for row in rows),
            "predicted": sum(row[prediction_field] == label for row in rows),
        }
    matrix = [
        [
            sum(row["gold"] == gold and row[prediction_field] == predicted for row in rows)
            for predicted in LABELS
        ]
        for gold in LABELS
    ]
    return {
        "per_class": result,
        "macro_f1_support_attack": (result["support"]["f1"] + result["attack"]["f1"]) / 2,
        "accuracy": sum(row["gold"] == row[prediction_field] for row in rows) / len(rows),
        "confusion_matrix": {
            "rows_gold": LABELS,
            "columns_predicted": LABELS,
            "values": matrix,
        },
    }


def main() -> None:
    baseline = read_json(BASELINE_PATH)
    attack = read_json(ATTACK_PATH)
    if len(baseline) != 12 or len(attack) != 12:
        raise ValueError("Expected the fixed 12-pair oracle sample")
    attack_by_key = {pair_key(row): row for row in attack}
    if len(attack_by_key) != 12 or set(map(pair_key, baseline)) != set(attack_by_key):
        raise ValueError("Baseline and attack detector do not cover identical directed pairs")

    combined: list[dict] = []
    for baseline_row in baseline:
        attack_row = attack_by_key[pair_key(baseline_row)]
        gold = baseline_row["gold_label"].lower()
        if attack_row["gold"].lower() != gold:
            raise ValueError("Gold mismatch between frozen prediction files")
        baseline_prediction = baseline_row["predicted_label"].lower()
        attack_prediction = attack_row["prediction"].lower()
        apply_attack = baseline_prediction == "none" and attack_prediction == "attack"
        combined.append(
            {
                "case_id": baseline_row["case_id"],
                "source_component_id": baseline_row["source_component_id"],
                "target_component_id": baseline_row["target_component_id"],
                "source_text": baseline_row["source_text"],
                "target_text": baseline_row["target_text"],
                "gold": gold,
                "baseline_prediction": baseline_prediction,
                "attack_detector_prediction": attack_prediction,
                "attack_detector_probabilities": attack_row["probabilities"],
                "attack_override_applied": apply_attack,
                "combined_prediction": "attack" if apply_attack else baseline_prediction,
                "gold_used_by_fusion": False,
            }
        )

    baseline_metrics = metrics(combined, "baseline_prediction")
    combined_metrics = metrics(combined, "combined_prediction")
    corrected = [
        row["case_id"]
        for row in combined
        if row["baseline_prediction"] != row["gold"]
        and row["combined_prediction"] == row["gold"]
    ]
    regressed = [
        row["case_id"]
        for row in combined
        if row["baseline_prediction"] == row["gold"]
        and row["combined_prediction"] != row["gold"]
    ]
    output = {
        "protocol": {
            "scope": "oracle relation classification on 12 shared directed pairs",
            "baseline": "existing RelationAgent predictions",
            "attack_detector": "raruidol/ArgumentMining-EN-ARI-Debate",
            "attack_detector_revision": "56f9c3dd394fac5168f56ba21c531aa6f4011a06",
            "fusion_rule": "replace baseline NONE with ATTACK only when detector predicts ATTACK",
            "support_can_be_overridden": False,
            "gold_used_by_fusion": False,
            "models_rerun": False,
            "test_used": False,
            "main_pipeline_modified": False,
            "aamas_final_modified": False,
        },
        "baseline_metrics": baseline_metrics,
        "combined_metrics": combined_metrics,
        "corrected_count": len(corrected),
        "corrected_case_ids": corrected,
        "regression_count": len(regressed),
        "regressed_case_ids": regressed,
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    write_json(ROOT / "predictions.json", combined)
    write_json(ROOT / "results.json", output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
