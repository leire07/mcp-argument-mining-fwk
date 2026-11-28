"""Evaluate official Kev-0.8B on the 12 fixed CasiMedicos oracle pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import psutil
import torch


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
OFFICIAL = ROOT / "official_reference"
sys.path.insert(0, str(OFFICIAL))

from kev.api import SystemOneRequest, to_record  # noqa: E402
from kev.checkpoint import Checkpoint, LoadOptions  # noqa: E402
from kev.model import SERVE_MAX_BRANCH, SERVE_MAX_STATE  # noqa: E402


MODEL = "jaredpalmer/kev-0.8b"
LABELS = ("ATTACK", "NO_ATTACK")
QUESTION = {
    "type": "noul",
    "instructions": (
        "Does SOURCE argumentatively attack TARGET? Decide only from the directed pair "
        "and the definition and fixed examples in STATE."
    ),
    "criteria": {
        "false": "NO — SOURCE does not argumentatively attack TARGET.",
        "true": "YES — SOURCE argumentatively attacks TARGET.",
    },
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def exact_state(primer: list[dict], source: str, target: str) -> str:
    examples = []
    for index, item in enumerate(primer, start=1):
        examples.append(
            f"Example {index}\nSOURCE: {item['source']}\nTARGET: {item['target']}\n"
            f"ANSWER: {item['gold']}"
        )
    return (
        "TASK:\nDetermine whether SOURCE argumentatively attacks TARGET.\n\n"
        "DEFINITION:\n"
        "ATTACK(SOURCE, TARGET) exists when SOURCE provides an argumentative reason to "
        "reject, weaken, question, or reduce the acceptability of TARGET.\n"
        "An ATTACK may include factual contradiction or conflict; evidence that refutes "
        "TARGET; an exception that limits or invalidates TARGET; a negative consequence "
        "that is a reason against TARGET; a relevant incompatibility; or an undercut where "
        "SOURCE questions a premise, evidence, or inference used to sustain TARGET.\n"
        "NO_ATTACK includes support; absence of a relation; two merely different statements; "
        "statements about different alternatives without conflict; thematic similarity; and "
        "lack of entailment.\n"
        "Do not treat a pair as ATTACK merely because SOURCE and TARGET differ or mention "
        "different outcomes.\n\n"
        "DIRECTION:\nSOURCE -> TARGET\n\nEXAMPLES:\n\n"
        + "\n\n".join(examples)
        + f"\n\nINSTANCE:\nSOURCE: {source}\nTARGET: {target}"
    )


def validate_primer(primer: list[dict], train_path: Path) -> None:
    if [item["gold"] for item in primer] != ["ATTACK"] * 3 + ["NO_ATTACK"] * 3:
        raise ValueError("Primer must contain three ATTACK followed by three NO_ATTACK examples")
    train = {item["example_id"]: item for item in read_jsonl(train_path)}
    for selected in primer:
        original = train.get(selected["example_id"])
        if original is None:
            raise ValueError(f"Primer example absent from TRAIN: {selected['example_id']}")
        expected = "ATTACK" if selected["gold"] == "ATTACK" else "SUPPORT"
        if (
            original["case_id"] != selected["case_id"]
            or original["source_text"] != selected["source"]
            or original["target_text"] != selected["target"]
            or original["label"] != expected
        ):
            raise ValueError(f"Primer example does not match TRAIN: {selected['example_id']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--oracle",
        type=Path,
        default=REPO_ROOT
        / "outputs/agentic_argument_construction/oracle_relation_pilot_after_5/predictions.json",
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=REPO_ROOT
        / "experiments/casimedicos_relation_classifier/data_seed42_clean/train.jsonl",
    )
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()

    started = time.perf_counter()
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    primer = read_json(ROOT / "few_shot_examples.json")
    validate_primer(primer, args.train)
    oracle = read_json(args.oracle)
    if len(oracle) != 12:
        raise ValueError(f"Expected 12 oracle pairs, found {len(oracle)}")
    distribution = {
        label: sum(item["gold_label"].upper() == label for item in oracle)
        for label in ("SUPPORT", "ATTACK")
    }
    if distribution != {"SUPPORT": 9, "ATTACK": 3}:
        raise ValueError(f"Unexpected oracle distribution: {distribution}")
    primer_cases = {item["case_id"] for item in primer}
    oracle_cases = {item["case_id"] for item in oracle}
    if primer_cases & oracle_cases:
        raise ValueError("A primer case overlaps an evaluated oracle case")

    checkpoint = Checkpoint(MODEL)
    options = LoadOptions(
        dtype=torch.float32,
        merge=True,
        attn="eager",
        temperature=None,
        backend="torch",
    )
    tokenizer, model = checkpoint.load("cpu", options)
    peak_rss = max(peak_rss, process.memory_info().rss)

    predictions = []
    exact_inputs = []
    for index, item in enumerate(oracle, start=1):
        state = exact_state(primer, item["source_text"], item["target_text"])
        request = SystemOneRequest(
            state=state,
            model="kev-latest",
            questions={"attack": QUESTION},
        )
        record, _ = to_record(request)
        encoded = model.encode(
            tokenizer,
            record,
            max_state=SERVE_MAX_STATE,
            max_branch=SERVE_MAX_BRANCH,
            strict=True,
        )
        inference_started = time.perf_counter()
        probabilities = model.probs(encoded)[0].tolist()
        inference_seconds = time.perf_counter() - inference_started
        peak_rss = max(peak_rss, process.memory_info().rss)
        p_no, p_yes = float(probabilities[0]), float(probabilities[1])
        prediction = "ATTACK" if p_yes > p_no else "NO_ATTACK"
        gold = "ATTACK" if item["gold_label"].lower() == "attack" else "NO_ATTACK"
        prediction_row = {
            "pair_index": index,
            "case_id": item["case_id"],
            "source_component_id": item["source_component_id"],
            "target_component_id": item["target_component_id"],
            "source": item["source_text"],
            "target": item["target_text"],
            "gold": gold,
            "prediction": prediction,
            "p_attack_yes": p_yes,
            "p_no_attack": p_no,
            "encoded_tokens": len(encoded["ids"]),
            "state_tokens": encoded["seg"].count(0),
            "inference_seconds": inference_seconds,
        }
        predictions.append(prediction_row)
        exact_inputs.append(
            {
                "pair_index": index,
                "case_id": item["case_id"],
                "state": state,
                "question": QUESTION,
                "gold_label_present_in_input": False,
                "sha256": hashlib.sha256(
                    json.dumps(
                        {"state": state, "question": QUESTION},
                        ensure_ascii=False,
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest(),
            }
        )
        print(
            f"{index:02d}/12 case={item['case_id']} prediction={prediction} "
            f"p_yes={p_yes:.6f} seconds={inference_seconds:.3f}",
            flush=True,
        )

    tp = sum(row["gold"] == "ATTACK" and row["prediction"] == "ATTACK" for row in predictions)
    fp = sum(row["gold"] == "NO_ATTACK" and row["prediction"] == "ATTACK" for row in predictions)
    fn = sum(row["gold"] == "ATTACK" and row["prediction"] == "NO_ATTACK" for row in predictions)
    tn = sum(row["gold"] == "NO_ATTACK" and row["prediction"] == "NO_ATTACK" for row in predictions)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    metrics = {
        "model": MODEL,
        "official_repository_commit": "557598fced1dada75dfbf36ed144dce309ac6ceb",
        "checkpoint_snapshot": Path(checkpoint.path).name,
        "base_model": checkpoint.meta.base,
        "base_revision": checkpoint.meta.base_revision,
        "device": "cpu",
        "dtype": model.dtype,
        "temperature": model.head.temperature,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "attack": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "gold": 3,
            "detected": tp,
        },
        "confusion_matrix": {
            "rows": ["ATTACK", "NO_ATTACK"],
            "columns": ["ATTACK", "NO_ATTACK"],
            "values": [[tp, fn], [fp, tn]],
        },
        "total_seconds": time.perf_counter() - started,
        "inference_seconds": sum(row["inference_seconds"] for row in predictions),
        "peak_process_rss_gb": peak_rss / 2**30,
        "primer_examples": 6,
        "oracle_pairs": 12,
        "test_used": False,
        "full_validation_executed": False,
        "pipeline_modified": False,
    }
    write_json(args.output / "exact_inputs.json", exact_inputs)
    write_json(args.output / "predictions.json", predictions)
    write_json(args.output / "metrics.json", metrics)
    write_json(
        args.output / "model_manifest.json",
        {
            key: metrics[key]
            for key in (
                "model",
                "official_repository_commit",
                "checkpoint_snapshot",
                "base_model",
                "base_revision",
                "device",
                "dtype",
                "temperature",
                "python",
                "torch",
            )
        },
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
