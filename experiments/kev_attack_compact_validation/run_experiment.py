"""Select a compact Kev interface on TRAIN and evaluate once on VALIDATION.

Protocol
--------
* Model and six-example primer are inherited unchanged from kev_attack_oracle.
* Selection compares compact ``noul`` and compact ``choice`` on TRAIN only.
* A disjoint TRAIN partition calibrates the winning variant's threshold.
* The frozen variant and threshold are evaluated once on intact VALIDATION.
* Splits are group-disjoint by case; TEST and the 12 oracle pairs are unused.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
BASE = REPO_ROOT / "experiments/kev_attack_oracle"
OFFICIAL = BASE / "official_reference"
sys.path.insert(0, str(OFFICIAL))

from kev.api import SystemOneRequest, to_record  # noqa: E402
from kev.checkpoint import Checkpoint, LoadOptions  # noqa: E402
from kev.model import MAX_BRANCH, MAX_STATE  # noqa: E402


MODEL = "jaredpalmer/kev-0.8b"
SEED = 42
BATCH_SIZE = 4
VARIANTS = ("compact_noul", "compact_choice")
SELECTION_COUNTS = {"ATTACK": 20, "SUPPORT": 10, "NONE": 10}
CALIBRATION_COUNTS = {"ATTACK": 30, "SUPPORT": 15, "NONE": 15}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def binary_gold(label: str) -> str:
    return "ATTACK" if label.upper() == "ATTACK" else "NO_ATTACK"


def select_partition(
    rows: list[dict], counts: dict[str, int], excluded_cases: set[str], seed: int
) -> list[dict]:
    """Select exact label counts, one example per case, without case overlap."""
    rng = random.Random(seed)
    pools: dict[str, list[dict]] = {label: [] for label in counts}
    for row in rows:
        label = row["label"].upper()
        if label in pools and row["case_id"] not in excluded_cases:
            pools[label].append(row)
    for label, pool in pools.items():
        pool.sort(key=lambda row: (row["case_id"], row["example_id"]))
        rng.shuffle(pool)

    chosen = []
    used = set(excluded_cases)
    for label in ("ATTACK", "SUPPORT", "NONE"):
        for row in pools[label]:
            if row["case_id"] in used:
                continue
            chosen.append({**row, "binary_gold": binary_gold(label)})
            used.add(row["case_id"])
            if sum(item["label"].upper() == label for item in chosen) == counts[label]:
                break
        actual = sum(item["label"].upper() == label for item in chosen)
        if actual != counts[label]:
            raise ValueError(f"Needed {counts[label]} {label} examples, selected {actual}")
    rng.shuffle(chosen)
    return chosen


def instructions(primer: list[dict]) -> str:
    examples = []
    for item in primer:
        examples.append(
            f"SOURCE: {item['source']}\nTARGET: {item['target']}\nLABEL: {item['gold']}"
        )
    return (
        "Classify the directed relation SOURCE -> TARGET. "
        "ATTACK means SOURCE gives a reason to reject, weaken, question, limit, refute, "
        "or undercut TARGET. NO_ATTACK includes support, no relation, mere difference, "
        "or thematic similarity. Use these fixed TRAIN examples:\n\n"
        + "\n\n".join(examples)
    )


def request_for(variant: str, primer: list[dict], row: dict) -> SystemOneRequest:
    state = {"SOURCE": row["source_text"], "TARGET": row["target_text"]}
    common = instructions(primer)
    if variant == "compact_noul":
        question = {
            "type": "noul",
            "instructions": common + "\n\nDoes SOURCE attack TARGET?",
            "criteria": {
                "false": "NO_ATTACK: SOURCE does not argumentatively attack TARGET.",
                "true": "ATTACK: SOURCE argumentatively attacks TARGET.",
            },
        }
    elif variant == "compact_choice":
        question = {
            "type": "choice",
            "instructions": common + "\n\nChoose the relation of SOURCE to TARGET.",
            # Fixed and predeclared option order; never changed using evaluation data.
            "criteria": {
                "ATTACK": "SOURCE argumentatively attacks TARGET.",
                "NO_ATTACK": "SOURCE does not argumentatively attack TARGET.",
            },
        }
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return SystemOneRequest(state=state, model="kev-latest", questions={"attack": question})


def encode_request(model, tokenizer, request: SystemOneRequest):
    record, meta = to_record(request)
    encoded = model.encode(
        tokenizer,
        record,
        max_state=MAX_STATE,
        max_branch=MAX_BRANCH,
        strict=True,
    )
    state_tokens = encoded["seg"].count(0)
    return encoded, meta, state_tokens, len(encoded["ids"])


def load_cache(path: Path) -> dict[tuple[str, str, str], dict]:
    if not path.exists():
        return {}
    rows = read_jsonl(path)
    return {(row["phase"], row["variant"], row["example_id"]): row for row in rows}


def score_rows(
    *, model, tokenizer, primer: list[dict], phase: str, variant: str,
    rows: list[dict], cache_path: Path, process: psutil.Process,
) -> tuple[list[dict], int]:
    cache = load_cache(cache_path)
    pending = [row for row in rows if (phase, variant, row["example_id"]) not in cache]
    peak_rss = process.memory_info().rss
    total = len(rows)
    completed = total - len(pending)
    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start : start + BATCH_SIZE]
        encoded_batch = []
        metadata = []
        token_counts = []
        for row in batch:
            encoded, meta, state_tokens, total_tokens = encode_request(
                model, tokenizer, request_for(variant, primer, row)
            )
            encoded_batch.append(encoded)
            metadata.append(meta)
            token_counts.append((state_tokens, total_tokens))
        started = time.perf_counter()
        with torch.inference_mode():
            logits = model.forward_batch(encoded_batch)
            probabilities = [F.softmax(item[0], -1).cpu().tolist() for item in logits]
        seconds = time.perf_counter() - started
        output = []
        for row, probs, meta, counts in zip(batch, probabilities, metadata, token_counts):
            keys = meta[0]["keys"]
            distribution = dict(zip(keys, [float(value) for value in probs]))
            p_attack = distribution["true"] if variant == "compact_noul" else distribution["ATTACK"]
            output.append(
                {
                    "phase": phase,
                    "variant": variant,
                    "example_id": row["example_id"],
                    "case_id": row["case_id"],
                    "original_label": row["label"].upper(),
                    "gold": binary_gold(row["label"]),
                    "source_text": row["source_text"],
                    "target_text": row["target_text"],
                    "p_attack": p_attack,
                    "probabilities": distribution,
                    "state_tokens": counts[0],
                    "total_tokens": counts[1],
                    "batch_inference_seconds": seconds,
                    "batch_size": len(batch),
                }
            )
        append_jsonl(cache_path, output)
        for item in output:
            cache[(phase, variant, item["example_id"])] = item
        completed += len(batch)
        peak_rss = max(peak_rss, process.memory_info().rss)
        print(
            f"phase={phase} variant={variant} {completed}/{total} "
            f"batch_seconds={seconds:.2f} peak_gib={peak_rss / 2**30:.2f}",
            flush=True,
        )
    return [cache[(phase, variant, row["example_id"])] for row in rows], peak_rss


def metrics_at(rows: list[dict], threshold: float) -> dict:
    predictions = ["ATTACK" if row["p_attack"] >= threshold else "NO_ATTACK" for row in rows]
    gold = [row["gold"] for row in rows]
    result = {}
    for label in ("ATTACK", "NO_ATTACK"):
        tp = sum(g == label and p == label for g, p in zip(gold, predictions))
        fp = sum(g != label and p == label for g, p in zip(gold, predictions))
        fn = sum(g == label and p != label for g, p in zip(gold, predictions))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[label.lower()] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support": sum(g == label for g in gold),
        }
    tp = sum(g == "ATTACK" and p == "ATTACK" for g, p in zip(gold, predictions))
    fn = sum(g == "ATTACK" and p == "NO_ATTACK" for g, p in zip(gold, predictions))
    fp = sum(g == "NO_ATTACK" and p == "ATTACK" for g, p in zip(gold, predictions))
    tn = sum(g == "NO_ATTACK" and p == "NO_ATTACK" for g, p in zip(gold, predictions))
    result["threshold"] = threshold
    result["macro_f1"] = (result["attack"]["f1"] + result["no_attack"]["f1"]) / 2
    result["balanced_accuracy"] = (result["attack"]["recall"] + result["no_attack"]["recall"]) / 2
    result["accuracy"] = (tp + tn) / len(rows)
    result["confusion_matrix"] = {
        "rows": ["ATTACK", "NO_ATTACK"],
        "columns": ["ATTACK", "NO_ATTACK"],
        "values": [[tp, fn], [fp, tn]],
    }
    return result


def auc(rows: list[dict]) -> float:
    positives = [row["p_attack"] for row in rows if row["gold"] == "ATTACK"]
    negatives = [row["p_attack"] for row in rows if row["gold"] == "NO_ATTACK"]
    wins = sum(p > n for p in positives for n in negatives)
    ties = sum(p == n for p in positives for n in negatives)
    return (wins + 0.5 * ties) / (len(positives) * len(negatives))


def choose_threshold(rows: list[dict]) -> tuple[float, dict]:
    scores = sorted({row["p_attack"] for row in rows})
    candidates = [0.0, *((a + b) / 2 for a, b in zip(scores, scores[1:])), 1.0]
    evaluated = [metrics_at(rows, threshold) for threshold in candidates]
    best = max(
        evaluated,
        key=lambda item: (
            item["macro_f1"], item["balanced_accuracy"],
            -abs(item["threshold"] - 0.5), item["threshold"],
        ),
    )
    return best["threshold"], best


def distribution(rows: list[dict]) -> dict[str, int]:
    return dict(Counter(row["label"].upper() for row in rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train", type=Path,
        default=REPO_ROOT / "experiments/casimedicos_relation_classifier/data_seed42_clean/train.jsonl",
    )
    parser.add_argument(
        "--validation", type=Path,
        default=REPO_ROOT / "experiments/casimedicos_relation_classifier/data_seed42_clean/validation.jsonl",
    )
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    train = read_jsonl(args.train)
    validation = read_jsonl(args.validation)
    primer = read_json(BASE / "few_shot_examples.json")
    primer_cases = {row["case_id"] for row in primer}
    train_cases = {row["case_id"] for row in train}
    validation_cases = {row["case_id"] for row in validation}
    if train_cases & validation_cases:
        raise ValueError("TRAIN and VALIDATION case IDs overlap")

    selection = select_partition(train, SELECTION_COUNTS, primer_cases, SEED)
    used = primer_cases | {row["case_id"] for row in selection}
    calibration = select_partition(train, CALIBRATION_COUNTS, used, SEED + 1)
    if {row["case_id"] for row in selection} & {row["case_id"] for row in calibration}:
        raise AssertionError("Selection and calibration cases overlap")
    write_json(args.output / "selection_sample.json", selection)
    write_json(args.output / "calibration_sample.json", calibration)

    config = {
        "model": MODEL,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "variants": list(VARIANTS),
        "selection_counts": SELECTION_COUNTS,
        "calibration_counts": CALIBRATION_COUNTS,
        "negative_definition": "TRAIN/VALIDATION SUPPORT and NONE map to binary NO_ATTACK",
        "selection_rule": "maximum macro-F1 after TRAIN-selection-only threshold; tie by AUC then name",
        "calibration_rule": "maximum macro-F1 on disjoint TRAIN calibration partition",
        "threshold_tie_breaks": ["balanced accuracy", "closest to 0.5", "higher threshold"],
        "choice_option_order": ["ATTACK", "NO_ATTACK"],
        "case_disjoint": True,
        "validation_used_once_after_freeze": True,
        "oracle_used": False,
        "test_used": False,
        "pipeline_modified": False,
    }
    write_json(args.output / "config.json", config)

    process = psutil.Process()
    started = time.perf_counter()
    checkpoint = Checkpoint(MODEL)
    tokenizer, model = checkpoint.load(
        "cpu",
        LoadOptions(dtype=torch.float32, merge=True, attn="eager", temperature=None, backend="torch"),
    )
    peak_rss = process.memory_info().rss

    # Preflight both request types under the checkpoint's training-time limits.
    preflight = {}
    for variant in VARIANTS:
        encoded, _, state_tokens, total_tokens = encode_request(
            model, tokenizer, request_for(variant, primer, selection[0])
        )
        preflight[variant] = {
            "state_tokens": state_tokens,
            "total_tokens": total_tokens,
            "max_state": MAX_STATE,
            "max_branch_row": MAX_BRANCH,
            "fits_training_context": state_tokens <= MAX_STATE and total_tokens <= MAX_BRANCH,
        }
    if not all(item["fits_training_context"] for item in preflight.values()):
        raise ValueError(f"Compact preflight failed: {preflight}")
    write_json(args.output / "preflight.json", preflight)

    cache_path = args.output / "scores.jsonl"
    selection_results = {}
    for variant in VARIANTS:
        rows, observed_peak = score_rows(
            model=model, tokenizer=tokenizer, primer=primer, phase="selection",
            variant=variant, rows=selection, cache_path=cache_path, process=process,
        )
        peak_rss = max(peak_rss, observed_peak)
        threshold, metric = choose_threshold(rows)
        selection_results[variant] = {
            "threshold": threshold,
            "metrics": metric,
            "auc": auc(rows),
        }
    winner = max(
        VARIANTS,
        key=lambda variant: (
            selection_results[variant]["metrics"]["macro_f1"],
            selection_results[variant]["auc"],
            variant,
        ),
    )
    write_json(
        args.output / "selection_results.json",
        {"winner": winner, "variants": selection_results},
    )
    print(f"FROZEN WINNER: {winner}", flush=True)

    calibration_rows, observed_peak = score_rows(
        model=model, tokenizer=tokenizer, primer=primer, phase="calibration",
        variant=winner, rows=calibration, cache_path=cache_path, process=process,
    )
    peak_rss = max(peak_rss, observed_peak)
    frozen_threshold, calibration_metrics = choose_threshold(calibration_rows)
    frozen = {
        "variant": winner,
        "threshold": frozen_threshold,
        "selection": selection_results[winner],
        "calibration_metrics": calibration_metrics,
        "calibration_auc": auc(calibration_rows),
    }
    write_json(args.output / "frozen_configuration.json", frozen)
    print(f"FROZEN THRESHOLD: {frozen_threshold:.9f}", flush=True)

    # This is the sole VALIDATION pass, after all decisions are frozen.
    validation_rows, observed_peak = score_rows(
        model=model, tokenizer=tokenizer, primer=primer, phase="validation",
        variant=winner, rows=validation, cache_path=cache_path, process=process,
    )
    peak_rss = max(peak_rss, observed_peak)
    validation_predictions = [
        {
            **row,
            "prediction": "ATTACK" if row["p_attack"] >= frozen_threshold else "NO_ATTACK",
            "threshold": frozen_threshold,
        }
        for row in validation_rows
    ]
    write_json(args.output / "validation_predictions.json", validation_predictions)
    validation_metrics = metrics_at(validation_rows, frozen_threshold)
    results = {
        "model": MODEL,
        "preflight": preflight,
        "samples": {
            "selection": distribution(selection),
            "calibration": distribution(calibration),
            "validation": distribution(validation),
            "selection_cases": len({row["case_id"] for row in selection}),
            "calibration_cases": len({row["case_id"] for row in calibration}),
            "validation_cases": len(validation_cases),
        },
        "selection": {"winner": winner, "variants": selection_results},
        "frozen_configuration": frozen,
        "validation": {"metrics": validation_metrics, "auc": auc(validation_rows)},
        "runtime": {
            "total_seconds": time.perf_counter() - started,
            "peak_process_rss_gb": peak_rss / 2**30,
            "device": "cpu",
            "dtype": "float32",
        },
        "integrity": {
            "train_validation_case_overlap": len(train_cases & validation_cases),
            "primer_selection_case_overlap": len(primer_cases & {r["case_id"] for r in selection}),
            "primer_calibration_case_overlap": len(primer_cases & {r["case_id"] for r in calibration}),
            "selection_calibration_case_overlap": len(
                {r["case_id"] for r in selection} & {r["case_id"] for r in calibration}
            ),
            "validation_rows_unchanged": len(validation) == 742,
            "oracle_used": False,
            "test_used": False,
        },
    }
    write_json(args.output / "results.json", results)
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
