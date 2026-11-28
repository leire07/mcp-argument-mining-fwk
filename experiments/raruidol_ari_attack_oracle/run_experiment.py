"""Run the official raruidol MultiLD ARI classifier on fixed oracle pairs.

This experiment is deliberately isolated from the main pipeline.  It evaluates
relation classification only: the source and target endpoints are the 12 gold
pairs already used by the earlier oracle experiments.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import psutil
import torch
from huggingface_hub import model_info
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
DEFAULT_INPUT = (
    REPO_ROOT
    / "outputs"
    / "agentic_argument_construction"
    / "oracle_relation_pilot_after_5"
    / "predictions.json"
)
DEFAULT_MODEL_ID = "raruidol/ArgumentMining-MultiLD-ARI"
MODEL_LABELS = {
    "raruidol/ArgumentMining-MultiLD-ARI": {0: "NONE", 1: "SUPPORT", 2: "ATTACK"},
    "raruidol/ArgumentMining-EN-ARI-Debate": {0: "NONE", 1: "SUPPORT", 2: "ATTACK"},
    "raruidol/ArgumentMining-EN-ARI-AIF-RoBERTa_L": {
        0: "NONE",
        1: "SUPPORT",
        2: "ATTACK",
        3: "REPHRASE",
    },
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def class_metrics(gold: list[str], predicted: list[str], label: str) -> dict:
    tp = sum(g == label and p == label for g, p in zip(gold, predicted))
    fp = sum(g != label and p == label for g, p in zip(gold, predicted))
    fn = sum(g == label and p != label for g, p in zip(gold, predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "gold": sum(g == label for g in gold),
        "predicted": sum(p == label for p in predicted),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--model", choices=sorted(MODEL_LABELS), default=DEFAULT_MODEL_ID)
    args = parser.parse_args()
    model_id = args.model
    labels = MODEL_LABELS[model_id]

    pairs = read_json(args.input)
    distribution = {
        label: sum(item["gold_label"].upper() == label for item in pairs)
        for label in ("SUPPORT", "ATTACK")
    }
    if len(pairs) != 12 or distribution != {"SUPPORT": 9, "ATTACK": 3}:
        raise ValueError(f"Unexpected fixed oracle set: n={len(pairs)}, labels={distribution}")

    args.output.mkdir(parents=True, exist_ok=True)
    official_commit = (
        subprocess.check_output(
            ["git", "-C", str(ROOT / "official_reference"), "rev-parse", "HEAD"],
            text=True,
        )
        .strip()
    )
    hf_info = model_info(model_id)

    config = {
        "purpose": "Attack detection on the 12 fixed CasiMedicos oracle pairs",
        "scope": "relation classification only; gold endpoints; no candidate generation",
        "model": model_id,
        "model_revision": hf_info.sha,
        "official_repository": "https://github.com/raruidol/RobustArgumentMining-LREC-COLING-2024",
        "official_repository_commit": official_commit,
        "label_mapping": labels,
        "input_contract": "tokenizer(source_text, target_text)",
        "direction": "source_text -> target_text",
        "max_length": 512,
        "batch_size": args.batch_size,
        "device": "cpu",
        "oracle_input": str(args.input.resolve()),
        "oracle_distribution": distribution,
        "test_split_used": False,
        "main_pipeline_modified": False,
        "aamas_final_modified": False,
    }
    write_json(args.output / "config.json", config)

    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=hf_info.sha)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=hf_info.sha
    )
    if model.config.num_labels != len(labels):
        raise ValueError(
            f"Unexpected number of labels for {model_id}: "
            f"model={model.config.num_labels}, configured={len(labels)}"
        )
    model.eval()
    load_seconds = time.perf_counter() - started

    predictions: list[dict] = []
    inference_started = time.perf_counter()
    for offset in range(0, len(pairs), args.batch_size):
        batch = pairs[offset : offset + args.batch_size]
        encoded = tokenizer(
            [item["source_text"] for item in batch],
            [item["target_text"] for item in batch],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1)

        for item, row_logits, row_probabilities, token_ids in zip(
            batch, logits, probabilities, encoded["input_ids"]
        ):
            predicted_id = int(row_probabilities.argmax().item())
            predictions.append(
                {
                    "pair_index": len(predictions) + 1,
                    "case_id": item["case_id"],
                    "source_component_id": item["source_component_id"],
                    "target_component_id": item["target_component_id"],
                    "source_text": item["source_text"],
                    "target_text": item["target_text"],
                    "direction": "source_text -> target_text",
                    "gold": item["gold_label"].upper(),
                    "prediction": labels[predicted_id],
                    "predicted_label_id": predicted_id,
                    "logits": [float(value) for value in row_logits.tolist()],
                    "probabilities": {
                        labels[index]: float(value)
                        for index, value in enumerate(row_probabilities.tolist())
                    },
                    "encoded_tokens": int((token_ids != tokenizer.pad_token_id).sum().item()),
                    "gold_passed_to_model": False,
                }
            )
    inference_seconds = time.perf_counter() - inference_started
    total_seconds = time.perf_counter() - started

    gold = [row["gold"] for row in predictions]
    predicted = [row["prediction"] for row in predictions]
    per_class = {
        label: class_metrics(gold, predicted, label)
        for label in ("NONE", "SUPPORT", "ATTACK")
    }
    matrix_labels = list(labels.values())
    confusion = [
        [sum(g == row and p == col for g, p in zip(gold, predicted)) for col in matrix_labels]
        for row in matrix_labels
    ]
    metrics = {
        "model": model_id,
        "model_revision": hf_info.sha,
        "input_pairs": len(pairs),
        "per_class": per_class,
        "macro_f1_support_attack": (
            per_class["SUPPORT"]["f1"] + per_class["ATTACK"]["f1"]
        )
        / 2,
        "accuracy": sum(g == p for g, p in zip(gold, predicted)) / len(gold),
        "confusion_matrix": {
            "rows_gold": matrix_labels,
            "columns_predicted": matrix_labels,
            "values": confusion,
        },
        "prediction_distribution": {
            label: predicted.count(label) for label in matrix_labels
        },
        "attack_gold": 3,
        "attack_detected": per_class["ATTACK"]["true_positive"],
        "load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "total_seconds": total_seconds,
        "process_rss_gb_at_end": psutil.Process().memory_info().rss / (1024**3),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "test_split_used": False,
        "main_pipeline_modified": False,
        "aamas_final_modified": False,
    }
    write_json(args.output / "predictions.json", predictions)
    write_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
