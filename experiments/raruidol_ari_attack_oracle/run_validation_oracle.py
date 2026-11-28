"""Evaluate frozen English Debate ARI on the prepared CasiMedicos validation set."""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter
from pathlib import Path

import psutil
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from run_experiment import class_metrics, write_json


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
DEFAULT_INPUT = (
    REPO_ROOT
    / "experiments"
    / "casimedicos_relation_classifier"
    / "data_seed42_clean"
    / "validation.jsonl"
)
MODEL_ID = "raruidol/ArgumentMining-EN-ARI-Debate"
MODEL_REVISION = "56f9c3dd394fac5168f56ba21c531aa6f4011a06"
LABELS = {0: "NONE", 1: "SUPPORT", 2: "ATTACK"}
EXPECTED_DISTRIBUTION = {"NONE": 371, "SUPPORT": 273, "ATTACK": 98}


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=ROOT / "validation_oracle")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    distribution = dict(Counter(row["label"] for row in rows))
    if len(rows) != 742 or distribution != EXPECTED_DISTRIBUTION:
        raise ValueError(f"Unexpected frozen validation data: n={len(rows)}, {distribution}")
    if any(row["label"] not in LABELS.values() for row in rows):
        raise ValueError("Validation contains an unsupported label")

    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        "purpose": "Frozen English Debate ARI evaluation on CasiMedicos validation",
        "scope": "oracle relation classification; no candidate generation",
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "input": str(args.input.resolve()),
        "input_examples": len(rows),
        "input_distribution": EXPECTED_DISTRIBUTION,
        "endpoint_id_note": (
            "official positive relations provide source/target text but no reconstructed "
            "component IDs; missing IDs are preserved as null"
        ),
        "none_origin": "existing seed=42 within-case sample; unchanged",
        "input_contract": "tokenizer(source_text, target_text)",
        "direction": "source_text -> target_text",
        "label_mapping": LABELS,
        "max_length": 512,
        "batch_size": args.batch_size,
        "decision_rule": "argmax",
        "training_or_tuning": False,
        "validation_modified": False,
        "test_used": False,
        "main_pipeline_modified": False,
        "aamas_final_modified": False,
    }
    write_json(args.output / "config.json", config)

    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True
    )
    model.eval()
    load_seconds = time.perf_counter() - started

    predictions: list[dict] = []
    inference_started = time.perf_counter()
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset : offset + args.batch_size]
        encoded = tokenizer(
            [row["source_text"] for row in batch],
            [row["target_text"] for row in batch],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1)

        for item, row_probabilities in zip(batch, probabilities):
            predicted_id = int(row_probabilities.argmax().item())
            predictions.append(
                {
                    "example_id": item["example_id"],
                    "case_id": item["case_id"],
                    "source_component_id": item.get("source_component_id"),
                    "target_component_id": item.get("target_component_id"),
                    "source_text": item["source_text"],
                    "target_text": item["target_text"],
                    "origin": item["origin"],
                    "direction": "source_text -> target_text",
                    "gold": item["label"],
                    "prediction": LABELS[predicted_id],
                    "probabilities": {
                        LABELS[index]: float(value)
                        for index, value in enumerate(row_probabilities.tolist())
                    },
                    "gold_passed_to_model": False,
                }
            )
        if len(predictions) % 80 == 0 or len(predictions) == len(rows):
            print(f"predicted={len(predictions)}/{len(rows)}", flush=True)

    inference_seconds = time.perf_counter() - inference_started
    total_seconds = time.perf_counter() - started
    gold = [row["gold"] for row in predictions]
    predicted = [row["prediction"] for row in predictions]
    labels = ["NONE", "SUPPORT", "ATTACK"]
    per_class = {label: class_metrics(gold, predicted, label) for label in labels}
    matrix = [
        [sum(g == row and p == col for g, p in zip(gold, predicted)) for col in labels]
        for row in labels
    ]
    metrics = {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "examples": len(rows),
        "cases": len({row["case_id"] for row in rows}),
        "per_class": per_class,
        "macro_f1_three_classes": sum(per_class[label]["f1"] for label in labels) / 3,
        "macro_f1_support_attack": (
            per_class["SUPPORT"]["f1"] + per_class["ATTACK"]["f1"]
        ) / 2,
        "accuracy": sum(g == p for g, p in zip(gold, predicted)) / len(gold),
        "confusion_matrix": {
            "rows_gold": labels,
            "columns_predicted": labels,
            "values": matrix,
        },
        "prediction_distribution": dict(Counter(predicted)),
        "attack_gold": 98,
        "attack_correct": sum(g == "ATTACK" and p == "ATTACK" for g, p in zip(gold, predicted)),
        "attack_to_support": sum(g == "ATTACK" and p == "SUPPORT" for g, p in zip(gold, predicted)),
        "attack_to_none": sum(g == "ATTACK" and p == "NONE" for g, p in zip(gold, predicted)),
        "load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "total_seconds": total_seconds,
        "process_rss_gb_at_end": psutil.Process().memory_info().rss / (1024**3),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "test_used": False,
        "main_pipeline_modified": False,
        "aamas_final_modified": False,
    }
    write_json(args.output / "predictions.json", predictions)
    write_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
