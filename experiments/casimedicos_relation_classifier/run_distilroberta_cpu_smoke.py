"""Run the final CPU go/no-go relation-classification smoke test.

The first three optimizer updates are the preflight and, if the runtime gate
passes, also count as the first three updates of the single training epoch.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np
import psutil
import sklearn
import torch
import transformers
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    RobertaForSequenceClassification,
    get_linear_schedule_with_warmup,
)


LABELS = ["NONE", "SUPPORT", "ATTACK"]
ID_TO_LABEL = dict(enumerate(LABELS))
LABEL_TO_ID = {label: index for index, label in ID_TO_LABEL.items()}


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RelationDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        encoded = self.tokenizer(
            record["source_text"],
            record["target_text"],
            truncation=True,
            max_length=self.max_length,
        )
        encoded["labels"] = int(record["label_id"])
        return encoded


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    write_json(args.output / "config.json", config)
    script_started = time.perf_counter()

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    threads = max(1, min(8, psutil.cpu_count(logical=True) or 1))
    torch.set_num_threads(threads)

    if torch.cuda.is_available():
        raise RuntimeError("This experiment is explicitly CPU-only")
    if bool(config["mixed_precision"]):
        raise ValueError("Mixed precision must remain disabled for this CPU smoke test")
    if bool(config["gradient_checkpointing"]):
        raise ValueError("Gradient checkpointing must remain disabled for this CPU smoke test")

    train_records = read_jsonl(args.train)
    validation_records = read_jsonl(args.validation)
    train_distribution = {
        label: sum(item["label"] == label for item in train_records) for label in LABELS
    }
    validation_distribution = {
        label: sum(item["label"] == label for item in validation_records) for label in LABELS
    }
    if train_distribution != {"NONE": 60, "SUPPORT": 60, "ATTACK": 60}:
        raise ValueError(f"Unexpected smoke TRAIN distribution: {train_distribution}")
    if validation_distribution != {"NONE": 371, "SUPPORT": 273, "ATTACK": 98}:
        raise ValueError(f"Unexpected VALIDATION distribution: {validation_distribution}")

    process = psutil.Process(os.getpid())
    initial_rss = process.memory_info().rss
    peak_rss = initial_rss
    runtime = {
        "status": "initializing",
        "device": "cpu",
        "model": config["model_name"],
        "seed": seed,
        "threads": threads,
        "train_examples": len(train_records),
        "train_distribution": train_distribution,
        "validation_examples": len(validation_records),
        "validation_distribution": validation_distribution,
        "train_sha256": sha256(args.train),
        "validation_sha256": sha256(args.validation),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "hardware": {
            "logical_cpu_count": psutil.cpu_count(logical=True),
            "threads_used": threads,
            "total_ram_gb": round(psutil.virtual_memory().total / 2**30, 3),
            "available_ram_gb_at_start": round(psutil.virtual_memory().available / 2**30, 3),
        },
        "test_used": False,
    }
    write_json(args.output / "runtime.json", runtime)

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True)
    model = RobertaForSequenceClassification.from_pretrained(
        config["model_name"],
        num_labels=int(config["num_labels"]),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    peak_rss = max(peak_rss, process.memory_info().rss)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_dataset = RelationDataset(train_records, tokenizer, int(config["max_length"]))
    validation_dataset = RelationDataset(
        validation_records, tokenizer, int(config["max_length"])
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["train_batch_size"]),
        shuffle=True,
        generator=generator,
        collate_fn=collator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(config["eval_batch_size"]),
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )
    total_train_batches = len(train_loader)
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=total_train_batches
    )

    preflight_count = int(config["preflight_train_batches"])
    train_batch_seconds: list[float] = []
    training_started = time.perf_counter()
    runtime["status"] = "preflight_training"
    write_json(args.output / "runtime.json", runtime)
    model.train()
    for batch_index, batch in enumerate(train_loader, start=1):
        batch_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        output = model(**batch)
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        batch_seconds = time.perf_counter() - batch_started
        peak_rss = max(peak_rss, process.memory_info().rss)

        if batch_index <= preflight_count:
            train_batch_seconds.append(batch_seconds)
            print(
                f"preflight_train_batch={batch_index} seconds={batch_seconds:.3f} "
                f"rss_gb={process.memory_info().rss / 2**30:.3f}",
                flush=True,
            )

        if batch_index == preflight_count:
            eval_batch_seconds: list[float] = []
            model.eval()
            with torch.inference_mode():
                for eval_index, eval_batch in enumerate(validation_loader, start=1):
                    eval_started = time.perf_counter()
                    model(**eval_batch)
                    eval_batch_seconds.append(time.perf_counter() - eval_started)
                    peak_rss = max(peak_rss, process.memory_info().rss)
                    print(
                        f"preflight_eval_batch={eval_index} "
                        f"seconds={eval_batch_seconds[-1]:.3f}",
                        flush=True,
                    )
                    if eval_index >= int(config["preflight_eval_batches"]):
                        break
            model.train()

            seconds_per_train_batch = statistics.mean(train_batch_seconds)
            seconds_per_eval_batch = statistics.mean(eval_batch_seconds)
            estimated_training_seconds = seconds_per_train_batch * total_train_batches
            estimated_evaluation_seconds = seconds_per_eval_batch * len(validation_loader)
            estimated_total_seconds = estimated_training_seconds + estimated_evaluation_seconds
            threshold = float(config["maximum_estimated_total_seconds"])
            preflight = {
                "train_batch_seconds": train_batch_seconds,
                "seconds_per_train_batch_mean": seconds_per_train_batch,
                "evaluation_batch_seconds": eval_batch_seconds,
                "seconds_per_evaluation_batch_mean": seconds_per_eval_batch,
                "train_batches": total_train_batches,
                "validation_batches": len(validation_loader),
                "estimated_training_seconds": estimated_training_seconds,
                "estimated_evaluation_seconds": estimated_evaluation_seconds,
                "estimated_total_seconds": estimated_total_seconds,
                "threshold_seconds": threshold,
                "continue": estimated_total_seconds <= threshold,
                "process_initial_rss_gb": round(initial_rss / 2**30, 3),
                "process_peak_rss_gb": round(peak_rss / 2**30, 3),
                "process_peak_rss_delta_gb": round((peak_rss - initial_rss) / 2**30, 3),
                "system_available_ram_gb": round(psutil.virtual_memory().available / 2**30, 3),
            }
            write_json(args.output / "preflight.json", preflight)
            print(json.dumps(preflight, indent=2), flush=True)
            if not preflight["continue"]:
                runtime.update(
                    {
                        "status": "aborted_by_runtime_gate",
                        "preflight": preflight,
                        "optimizer_steps_completed": batch_index,
                        "validation_evaluated": False,
                        "checkpoint_written": False,
                        "total_wall_seconds": time.perf_counter() - script_started,
                    }
                )
                write_json(args.output / "runtime.json", runtime)
                return
            runtime.update({"status": "training", "preflight": preflight})
            write_json(args.output / "runtime.json", runtime)

    training_seconds = time.perf_counter() - training_started

    evaluation_started = time.perf_counter()
    all_logits: list[np.ndarray] = []
    all_gold: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for batch in validation_loader:
            labels = batch["labels"].detach().cpu().numpy()
            logits = model(**batch).logits.detach().cpu().numpy()
            all_gold.append(labels)
            all_logits.append(logits)
            peak_rss = max(peak_rss, process.memory_info().rss)
    evaluation_seconds = time.perf_counter() - evaluation_started
    gold = np.concatenate(all_gold)
    predicted = np.argmax(np.concatenate(all_logits), axis=1)

    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=[0, 1, 2], zero_division=0
    )
    matrix = confusion_matrix(gold, predicted, labels=[0, 1, 2])
    metrics = {
        "per_class": {
            LABELS[index]: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index in range(3)
        },
        "macro_f1_support_attack": float(np.mean(f1[1:])),
        "macro_f1_three_classes": float(np.mean(f1)),
        "confusion_matrix": {
            "label_order": LABELS,
            "rows_are_gold_columns_are_predicted": matrix.tolist(),
        },
        "attack_details": {
            "gold_attack": int(matrix[2].sum()),
            "attack_correct": int(matrix[2, 2]),
            "attack_to_support": int(matrix[2, 1]),
            "attack_to_none": int(matrix[2, 0]),
        },
        "training_seconds": training_seconds,
        "evaluation_seconds": evaluation_seconds,
        "total_wall_seconds": time.perf_counter() - script_started,
        "process_peak_rss_gb": round(peak_rss / 2**30, 3),
        "test_used": False,
        "paper_result": False,
    }
    write_json(args.output / "metrics.json", metrics)
    with (args.output / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gold\\predicted", *LABELS])
        for label, row in zip(LABELS, matrix.tolist()):
            writer.writerow([label, *row])
    runtime.update(
        {
            "status": "completed",
            "training_seconds": training_seconds,
            "evaluation_seconds": evaluation_seconds,
            "total_wall_seconds": metrics["total_wall_seconds"],
            "process_peak_rss_gb": metrics["process_peak_rss_gb"],
            "optimizer_steps_completed": total_train_batches,
            "validation_evaluated": True,
            "checkpoint_written": False,
        }
    )
    write_json(args.output / "runtime.json", runtime)


if __name__ == "__main__":
    main()
