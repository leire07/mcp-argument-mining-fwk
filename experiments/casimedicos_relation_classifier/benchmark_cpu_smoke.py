"""Time a few RoBERTa-base CPU updates before committing to the smoke run."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import psutil
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding, RobertaForSequenceClassification

from train_roberta import RelationDataset, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=3)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    train = read_jsonl(args.train)
    validation = read_jsonl(args.validation)
    torch.set_num_threads(max(1, min(8, psutil.cpu_count(logical=True) or 1)))
    torch.manual_seed(int(config["seed"]))

    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True)
    model = RobertaForSequenceClassification.from_pretrained(
        config["model_name"], num_labels=3
    )
    model_load_seconds = time.perf_counter() - load_started
    dataset = RelationDataset(train, tokenizer, int(config["max_length"]))
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    loader = DataLoader(
        dataset,
        batch_size=int(config["cpu_per_device_train_batch_size"]),
        shuffle=False,
        collate_fn=collator,
    )
    optimizer = AdamW(model.parameters(), lr=float(config["learning_rate"]))

    durations: list[float] = []
    model.train()
    for step, batch in enumerate(loader, start=1):
        if step > args.batches:
            break
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        output = model(**batch)
        output.loss.backward()
        optimizer.step()
        durations.append(time.perf_counter() - started)
        print(f"preflight_batch={step} seconds={durations[-1]:.3f}", flush=True)

    representative = durations[1:] if len(durations) > 1 else durations
    seconds_per_train_batch = statistics.mean(representative)
    train_batches = math.ceil(len(train) / int(config["cpu_per_device_train_batch_size"]))
    eval_batches = math.ceil(len(validation) / int(config["cpu_eval_batch_size"]))
    # Evaluation has no backward/optimizer. A conservative half-update estimate is
    # sufficient for the go/no-go check and is recorded as an estimate.
    estimated_training_seconds = seconds_per_train_batch * train_batches
    estimated_evaluation_seconds = seconds_per_train_batch * 0.5 * eval_batches
    report = {
        "status": "preflight_completed",
        "model_load_seconds": model_load_seconds,
        "measured_batch_seconds": durations,
        "representative_seconds_per_train_batch": seconds_per_train_batch,
        "train_examples": len(train),
        "train_batches": train_batches,
        "validation_examples": len(validation),
        "validation_batches": eval_batches,
        "estimated_training_seconds": estimated_training_seconds,
        "estimated_evaluation_seconds": estimated_evaluation_seconds,
        "estimated_total_compute_seconds": estimated_training_seconds + estimated_evaluation_seconds,
        "available_ram_gb_after_preflight": round(psutil.virtual_memory().available / 2**30, 3),
        "threshold_seconds": 2700,
        "continue_recommended": estimated_training_seconds + estimated_evaluation_seconds <= 2700,
        "test_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
