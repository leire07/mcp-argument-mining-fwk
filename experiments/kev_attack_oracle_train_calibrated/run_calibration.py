"""Calibrate Kev's ATTACK threshold using CasiMedicos TRAIN only.

This is an isolated follow-up to ``experiments/kev_attack_oracle``.  It keeps
the checkpoint, prompt, fixed primer, and oracle pairs unchanged.  Only the
binary decision threshold is learned, exclusively from a deterministic,
case-disjoint sample of TRAIN relations.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import psutil
import torch


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
BASE_EXPERIMENT = REPO_ROOT / "experiments/kev_attack_oracle"
OFFICIAL = BASE_EXPERIMENT / "official_reference"
sys.path.insert(0, str(OFFICIAL))
sys.path.insert(0, str(BASE_EXPERIMENT))

from kev.api import SystemOneRequest, to_record  # noqa: E402
from kev.checkpoint import Checkpoint, LoadOptions  # noqa: E402
from kev.model import SERVE_MAX_BRANCH, SERVE_MAX_STATE  # noqa: E402
from run_experiment import MODEL, QUESTION, exact_state, validate_primer  # noqa: E402


SEED = 42
PER_CLASS = 30


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def select_calibration(rows: list[dict], excluded_cases: set[str]) -> list[dict]:
    """Select balanced relations deterministically, with one row per case."""
    rng = random.Random(SEED)
    pools: dict[str, list[dict]] = {"ATTACK": [], "NO_ATTACK": []}
    for row in rows:
        label = row["label"].upper()
        if row["case_id"] in excluded_cases or label not in {"ATTACK", "SUPPORT"}:
            continue
        pools["ATTACK" if label == "ATTACK" else "NO_ATTACK"].append(row)
    for pool in pools.values():
        pool.sort(key=lambda row: (row["case_id"], row["example_id"]))
        rng.shuffle(pool)

    selected: list[dict] = []
    used_cases = set(excluded_cases)
    # Alternate classes so neither gets first choice of all available cases.
    indices = {label: 0 for label in pools}
    while any(sum(row["gold"] == label for row in selected) < PER_CLASS for label in pools):
        progress = False
        for label in ("ATTACK", "NO_ATTACK"):
            if sum(row["gold"] == label for row in selected) >= PER_CLASS:
                continue
            pool = pools[label]
            while indices[label] < len(pool):
                row = pool[indices[label]]
                indices[label] += 1
                if row["case_id"] in used_cases:
                    continue
                selected.append(
                    {
                        "example_id": row["example_id"],
                        "case_id": row["case_id"],
                        "source": row["source_text"],
                        "target": row["target_text"],
                        "gold": label,
                        "original_label": row["label"].upper(),
                    }
                )
                used_cases.add(row["case_id"])
                progress = True
                break
        if not progress:
            raise ValueError("Not enough distinct TRAIN cases for balanced calibration")
    return selected


def class_metrics(rows: list[dict], threshold: float) -> dict:
    predictions = ["ATTACK" if row["p_attack_yes"] >= threshold else "NO_ATTACK" for row in rows]
    gold = [row["gold"] for row in rows]
    values = {}
    for label in ("ATTACK", "NO_ATTACK"):
        tp = sum(g == label and p == label for g, p in zip(gold, predictions))
        fp = sum(g != label and p == label for g, p in zip(gold, predictions))
        fn = sum(g == label and p != label for g, p in zip(gold, predictions))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        values[label.lower()] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(g == label for g in gold),
        }
    tp = sum(g == "ATTACK" and p == "ATTACK" for g, p in zip(gold, predictions))
    fn = sum(g == "ATTACK" and p == "NO_ATTACK" for g, p in zip(gold, predictions))
    fp = sum(g == "NO_ATTACK" and p == "ATTACK" for g, p in zip(gold, predictions))
    tn = sum(g == "NO_ATTACK" and p == "NO_ATTACK" for g, p in zip(gold, predictions))
    values["macro_f1"] = (values["attack"]["f1"] + values["no_attack"]["f1"]) / 2
    values["balanced_accuracy"] = (values["attack"]["recall"] + values["no_attack"]["recall"]) / 2
    values["accuracy"] = (tp + tn) / len(rows)
    values["confusion_matrix"] = {
        "rows": ["ATTACK", "NO_ATTACK"],
        "columns": ["ATTACK", "NO_ATTACK"],
        "values": [[tp, fn], [fp, tn]],
    }
    return values


def choose_threshold(rows: list[dict]) -> tuple[float, dict, list[dict]]:
    scores = sorted({row["p_attack_yes"] for row in rows})
    candidates = [0.0]
    candidates.extend((left + right) / 2 for left, right in zip(scores, scores[1:]))
    candidates.append(1.0)
    evaluations = []
    for threshold in candidates:
        metrics = class_metrics(rows, threshold)
        evaluations.append({"threshold": threshold, **metrics})
    # Predeclared order: macro-F1, balanced accuracy, proximity to the default
    # 0.5 threshold, then the higher threshold (more conservative on FP).
    best = max(
        evaluations,
        key=lambda item: (
            item["macro_f1"],
            item["balanced_accuracy"],
            -abs(item["threshold"] - 0.5),
            item["threshold"],
        ),
    )
    return best["threshold"], best, evaluations


def rank_auc(rows: list[dict]) -> float:
    positives = [row["p_attack_yes"] for row in rows if row["gold"] == "ATTACK"]
    negatives = [row["p_attack_yes"] for row in rows if row["gold"] == "NO_ATTACK"]
    wins = sum(p > n for p in positives for n in negatives)
    ties = sum(p == n for p in positives for n in negatives)
    return (wins + 0.5 * ties) / (len(positives) * len(negatives))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        type=Path,
        default=REPO_ROOT / "experiments/casimedicos_relation_classifier/data_seed42_clean/train.jsonl",
    )
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    primer = read_json(BASE_EXPERIMENT / "few_shot_examples.json")
    validate_primer(primer, args.train)
    primer_cases = {row["case_id"] for row in primer}
    calibration = select_calibration(read_jsonl(args.train), primer_cases)
    if len({row["case_id"] for row in calibration}) != 2 * PER_CLASS:
        raise AssertionError("Calibration cases are not unique")
    if {row["case_id"] for row in calibration} & primer_cases:
        raise AssertionError("Calibration overlaps primer cases")
    write_json(args.output / "calibration_sample.json", calibration)

    started = time.perf_counter()
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    checkpoint = Checkpoint(MODEL)
    tokenizer, model = checkpoint.load(
        "cpu",
        LoadOptions(dtype=torch.float32, merge=True, attn="eager", temperature=None, backend="torch"),
    )
    peak_rss = max(peak_rss, process.memory_info().rss)

    scored = []
    for index, item in enumerate(calibration, start=1):
        state = exact_state(primer, item["source"], item["target"])
        request = SystemOneRequest(state=state, model="kev-latest", questions={"attack": QUESTION})
        record, _ = to_record(request)
        encoded = model.encode(
            tokenizer,
            record,
            max_state=SERVE_MAX_STATE,
            max_branch=SERVE_MAX_BRANCH,
            strict=True,
        )
        inference_started = time.perf_counter()
        p_no, p_yes = [float(value) for value in model.probs(encoded)[0].tolist()]
        seconds = time.perf_counter() - inference_started
        peak_rss = max(peak_rss, process.memory_info().rss)
        scored.append(
            {
                **item,
                "p_attack_yes": p_yes,
                "p_no_attack": p_no,
                "state_tokens": encoded["seg"].count(0),
                "inference_seconds": seconds,
            }
        )
        print(
            f"{index:02d}/{len(calibration)} case={item['case_id']} gold={item['gold']} "
            f"p_attack={p_yes:.6f} seconds={seconds:.3f}",
            flush=True,
        )

    threshold, calibration_metrics, threshold_curve = choose_threshold(scored)
    write_json(args.output / "calibration_scores.json", scored)
    write_json(args.output / "threshold_search.json", threshold_curve)

    oracle_original = read_json(BASE_EXPERIMENT / "predictions.json")
    oracle = [
        {
            **row,
            "original_prediction": row["prediction"],
            "prediction": "ATTACK" if row["p_attack_yes"] >= threshold else "NO_ATTACK",
            "calibrated_threshold": threshold,
        }
        for row in oracle_original
    ]
    oracle_metrics = class_metrics(oracle, threshold)
    default_metrics = class_metrics(oracle, 0.5)
    write_json(args.output / "oracle_predictions_calibrated.json", oracle)

    manifest = {
        "purpose": "TRAIN-only threshold calibration for the fixed Kev oracle experiment",
        "model": MODEL,
        "seed": SEED,
        "calibration_per_class": PER_CLASS,
        "calibration_labels": {"ATTACK": "TRAIN Attack", "NO_ATTACK": "TRAIN Support"},
        "sampling": "one relation per case; balanced; deterministic shuffle; primer cases excluded",
        "prompt_and_primer_changed": False,
        "checkpoint_changed": False,
        "oracle_inference_repeated": False,
        "oracle_probabilities_source": str(BASE_EXPERIMENT / "predictions.json"),
        "threshold_objective": "maximum binary macro-F1 on TRAIN calibration sample",
        "threshold_tie_breaks": [
            "maximum balanced accuracy",
            "closest to 0.5",
            "higher threshold",
        ],
        "selected_threshold": threshold,
        "test_used": False,
        "validation_used_for_calibration": False,
        "main_pipeline_modified": False,
    }
    results = {
        "manifest": manifest,
        "calibration": {
            "distribution": {"ATTACK": PER_CLASS, "NO_ATTACK": PER_CLASS},
            "metrics_at_selected_threshold": calibration_metrics,
            "rank_auc": rank_auc(scored),
        },
        "oracle": {
            "distribution": {"ATTACK": 3, "NO_ATTACK": 9},
            "metrics_at_default_threshold": default_metrics,
            "metrics_at_train_calibrated_threshold": oracle_metrics,
            "rank_auc": rank_auc(oracle),
        },
        "runtime": {
            "total_seconds": time.perf_counter() - started,
            "calibration_inference_seconds": sum(row["inference_seconds"] for row in scored),
            "peak_process_rss_gb": peak_rss / 2**30,
        },
        "methodological_note": (
            "The 12 oracle scores had been inspected before this follow-up, so their calibrated "
            "results are exploratory. The threshold itself is derived exclusively from TRAIN."
        ),
    }
    write_json(args.output / "config.json", manifest)
    write_json(args.output / "results.json", results)
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
