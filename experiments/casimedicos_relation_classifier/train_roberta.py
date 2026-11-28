"""Single supervised RoBERTa-large run for CasiMedicos-Arg relations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import accelerate
import numpy as np
import psutil
import sklearn
import torch
import transformers
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    RobertaForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed,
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
        item = self.records[index]
        encoded = self.tokenizer(
            item["source_text"],
            item["target_text"],
            truncation=True,
            max_length=self.max_length,
        )
        encoded["labels"] = int(item["label_id"])
        return encoded


def class_metrics(gold: np.ndarray, predicted: np.ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=[0, 1, 2], zero_division=0
    )
    per_class = {
        ID_TO_LABEL[index]: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index in range(3)
    }
    matrix = confusion_matrix(gold, predicted, labels=[0, 1, 2])
    return {
        "per_class": per_class,
        "macro_f1_three_classes": float(np.mean(f1)),
        "macro_f1_support_attack": float(np.mean(f1[1:])),
        "accuracy": float(accuracy_score(gold, predicted)),
        "confusion_matrix": {
            "label_order": LABELS,
            "rows_are_gold_columns_are_predicted": matrix.tolist(),
        },
        "prediction_distribution": {
            ID_TO_LABEL[index]: int((predicted == index).sum()) for index in range(3)
        },
        "attack_details": {
            "gold_attack": int(matrix[2].sum()),
            "attack_correct": int(matrix[2, 2]),
            "attack_to_support": int(matrix[2, 1]),
            "attack_to_none": int(matrix[2, 0]),
        },
        "support_details": {
            "gold_support": int(matrix[1].sum()),
            "support_correct": int(matrix[1, 1]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)
    torch.set_num_threads(max(1, min(8, psutil.cpu_count(logical=True) or 1)))

    cuda = torch.cuda.is_available()
    train_batch = (config["cuda_per_device_train_batch_size"] if cuda
                   else config["cpu_per_device_train_batch_size"])
    accumulation = (config["cuda_gradient_accumulation_steps"] if cuda
                    else config["cpu_gradient_accumulation_steps"])
    eval_batch = config["cuda_eval_batch_size"] if cuda else config["cpu_eval_batch_size"]
    fp16 = bool(cuda and config["mixed_precision_on_cuda"] == "fp16")
    gradient_checkpointing = bool(not cuda and config["gradient_checkpointing_on_cpu"])

    train_records = read_jsonl(args.train)
    validation_records = read_jsonl(args.validation)
    runtime = {
        "status": "initializing",
        "started_at_epoch_seconds": time.time(),
        "device": "cuda" if cuda else "cpu",
        "cuda_device": torch.cuda.get_device_name(0) if cuda else None,
        "cuda_available": cuda,
        "mixed_precision": "fp16" if fp16 else "none",
        "per_device_train_batch_size": train_batch,
        "gradient_accumulation_steps": accumulation,
        "effective_train_batch_size": train_batch * accumulation,
        "per_device_eval_batch_size": eval_batch,
        "gradient_checkpointing": gradient_checkpointing,
        "train_examples": len(train_records),
        "validation_examples": len(validation_records),
        "train_sha256": sha256(args.train),
        "validation_sha256": sha256(args.validation),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "accelerate": accelerate.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "hardware_at_start": {
            "logical_cpu_count": psutil.cpu_count(logical=True),
            "total_ram_gb": round(psutil.virtual_memory().total / 2**30, 3),
            "available_ram_gb": round(psutil.virtual_memory().available / 2**30, 3),
        },
    }
    (args.output / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")

    try:
        tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True)
        model = RobertaForSequenceClassification.from_pretrained(
            config["model_name"],
            num_labels=config["num_labels"],
            id2label=ID_TO_LABEL,
            label2id=LABEL_TO_ID,
        )
        if gradient_checkpointing:
            model.gradient_checkpointing_enable()
        train_dataset = RelationDataset(train_records, tokenizer, config["max_length"])
        validation_dataset = RelationDataset(validation_records, tokenizer, config["max_length"])
        collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8 if cuda else None)

        training_args = TrainingArguments(
            output_dir=str(args.output / "trainer_state"),
            overwrite_output_dir=False,
            do_train=True,
            do_eval=False,
            eval_strategy="no",
            save_strategy="no",
            learning_rate=config["learning_rate"],
            num_train_epochs=config["epochs"],
            per_device_train_batch_size=train_batch,
            per_device_eval_batch_size=eval_batch,
            gradient_accumulation_steps=accumulation,
            weight_decay=config["weight_decay"],
            lr_scheduler_type=config["lr_scheduler_type"],
            warmup_ratio=config["warmup_ratio"],
            max_grad_norm=config["max_grad_norm"],
            optim=config["optimizer"],
            fp16=fp16,
            bf16=False,
            gradient_checkpointing=gradient_checkpointing,
            use_cpu=not cuda,
            seed=seed,
            data_seed=config["data_seed"],
            full_determinism=True,
            logging_strategy="steps",
            logging_steps=10,
            logging_first_step=True,
            report_to=[],
            dataloader_num_workers=0,
            dataloader_pin_memory=cuda,
            remove_unused_columns=False,
            save_safetensors=True,
            skip_memory_metrics=False,
            disable_tqdm=False,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=collator,
        )
        runtime["status"] = "training"
        runtime["model_loaded_at_epoch_seconds"] = time.time()
        (args.output / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")

        training_started = time.perf_counter()
        train_result = trainer.train()
        training_seconds = time.perf_counter() - training_started
        checkpoint = args.output / "checkpoint-final"
        trainer.save_model(str(checkpoint))
        tokenizer.save_pretrained(str(checkpoint))

        inference_started = time.perf_counter()
        prediction_output = trainer.predict(validation_dataset)
        inference_seconds = time.perf_counter() - inference_started
        predicted = np.argmax(prediction_output.predictions, axis=1)
        gold = np.asarray([int(item["label_id"]) for item in validation_records])
        metrics = class_metrics(gold, predicted)
        metrics.update({
            "training_seconds": training_seconds,
            "inference_seconds": inference_seconds,
            "trainer_train_metrics": train_result.metrics,
            "trainer_prediction_metrics": prediction_output.metrics,
            "single_run": True,
            "validation_evaluations": 1,
            "test_used": False,
        })
        (args.output / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (args.output / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["gold\\predicted", *LABELS])
            for label, row in zip(LABELS, metrics["confusion_matrix"]["rows_are_gold_columns_are_predicted"]):
                writer.writerow([label, *row])
        with (args.output / "validation_predictions.jsonl").open("w", encoding="utf-8") as handle:
            for item, prediction in zip(validation_records, predicted.tolist()):
                handle.write(json.dumps({
                    "example_id": item["example_id"],
                    "case_id": item["case_id"],
                    "source_text": item["source_text"],
                    "target_text": item["target_text"],
                    "gold_label": item["label"],
                    "predicted_label": ID_TO_LABEL[prediction],
                }, ensure_ascii=False) + "\n")
        runtime.update({
            "status": "completed",
            "training_seconds": training_seconds,
            "inference_seconds": inference_seconds,
            "completed_at_epoch_seconds": time.time(),
            "checkpoint": str(checkpoint),
        })
    except BaseException as exc:
        runtime.update({
            "status": "failed",
            "failure_class": type(exc).__name__,
            "failure_message": str(exc),
            "failed_at_epoch_seconds": time.time(),
        })
        raise
    finally:
        (args.output / "runtime.json").write_text(
            json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
