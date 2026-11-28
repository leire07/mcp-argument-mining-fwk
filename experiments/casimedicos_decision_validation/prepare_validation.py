"""Freeze a seed-42 sample from official CasiMedicos-Arg validation.

The selection is made before any retrieval or inference. Selected cases are
never replaced based on downstream success. Test is neither downloaded nor read.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset


EXPECTED_COLUMNS = ["id", "text", "labels", "relations"]


def join_tokens(tokens: list[Any]) -> str:
    return " ".join(str(token) for token in tokens).strip()


def parse_cell(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def option_number(text: str) -> str | None:
    match = re.match(r"^\s*(\d+)\s*-", text)
    return match.group(1) if match else None


def parse_case(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    tokenised_text = parse_cell(row["text"])
    if not tokenised_text:
        raise ValueError(f"Case {row['id']} has no text")
    paragraphs = [join_tokens(tokens) for tokens in tokenised_text]
    clinical_header = next(
        index for index, value in enumerate(paragraphs)
        if value.upper().replace(" ", "") == "CLINICALCASE:"
    )
    first_option = next(index for index, value in enumerate(paragraphs) if option_number(value) == "1")
    gold_index = next(
        index for index, tokens in enumerate(tokenised_text)
        if len(tokens) >= 3 and [str(x).upper() for x in tokens[:2]] == ["CORRECT", "ANSWER:"]
    )
    raw_options = paragraphs[first_option:gold_index]
    options = [value for value in raw_options if option_number(value) and not re.search(r"\bnan\b", value, re.I)]
    if len(options) < 2:
        raise ValueError(f"Case {row['id']} has fewer than two parsed options")
    gold_tokens = tokenised_text[gold_index]
    gold = str(gold_tokens[2]).strip()
    question = paragraphs[first_option - 1]
    clinical_case = "\n".join(paragraphs[clinical_header + 1:first_option - 1])
    # Some official rows combine the vignette and question in the single
    # paragraph immediately before option 1. Preserve that paragraph as both
    # fields so the strict ClinicalCase contract remains non-empty.
    if not clinical_case:
        clinical_case = question
    case = {
        "case_id": str(row["id"]),
        "clinical_case": clinical_case,
        "question": question,
        "options": options,
    }
    if not case["clinical_case"] or not case["question"]:
        raise ValueError(f"Case {row['id']} has an empty case or question")
    if gold not in {option_number(value) for value in options}:
        raise ValueError(f"Gold option {gold!r} is not present for case {row['id']}")
    gold_record = {
        "case_id": str(row["id"]), "correct_answer": gold,
        "source": "HiTZ/casimedicos-arg/en/validation",
        "usage": "evaluation_only_after_prediction", "exposed_to_pipeline": False,
    }
    return case, gold_record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True)

    validation = load_dataset("HiTZ/casimedicos-arg", "en", split="validation")
    if validation.column_names != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected columns: {validation.column_names}")
    if len(validation) != 63:
        raise ValueError(f"Expected 63 validation rows, got {len(validation)}")

    csv_path = args.output / "validation_en_all.csv"
    validation.to_csv(csv_path, index=False)
    # Null rows cannot form a ClinicalCase and are excluded before random
    # sampling. This is a data-availability criterion, not a pipeline outcome.
    missing_text = [
        {"validation_row_index": index, "case_id": str(validation[index]["id"]), "reason": "null_text"}
        for index in range(len(validation)) if not validation[index]["text"]
    ]
    eligible_indices = [index for index in range(len(validation)) if validation[index]["text"]]
    selected_indices = random.Random(args.seed).sample(eligible_indices, args.n)
    manifest_rows = []
    for selection_order, row_index in enumerate(selected_indices, start=1):
        row = validation[row_index]
        case, gold = parse_case(row)
        case_path = args.output / "cases" / f"{case['case_id']}.json"
        gold_path = args.output / "gold" / f"{case['case_id']}.json"
        case_path.parent.mkdir(parents=True, exist_ok=True)
        gold_path.parent.mkdir(parents=True, exist_ok=True)
        case_path.write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")
        gold_path.write_text(json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest_rows.append({
            "selection_order": selection_order, "validation_row_index": row_index,
            "case_id": case["case_id"], "case_file": case_path.as_posix(),
            "case_sha256": hashlib.sha256(case_path.read_bytes()).hexdigest(),
            "combined_vignette_question": case["clinical_case"] == case["question"],
        })
    manifest = {
        "dataset": "HiTZ/casimedicos-arg", "configuration": "en", "split": "validation",
        "requested_split": "validation", "test_rows_read_by_experiment": False,
        "validation_size": len(validation), "eligible_non_null_rows": len(eligible_indices),
        "pre_sampling_exclusions": missing_text, "seed": args.seed,
        "sample_size": args.n,
        "selection_algorithm": "random.Random(seed).sample(validation indices with non-null text, n)",
        "selected": manifest_rows,
    }
    (args.output / "selection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
