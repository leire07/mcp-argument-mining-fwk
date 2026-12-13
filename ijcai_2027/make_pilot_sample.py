from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from .common import (
        APPLICABILITY_COLUMN,
        AUTONOMY_COLUMN,
        CONTEXT_REASON_COLUMN,
        DEFAULT_CONFIG,
        item_id,
        load_cases,
        load_config,
        prediction_rows,
        sha256_bytes,
        stance_column,
        write_csv,
        write_json,
    )
except ImportError:
    from common import (
        APPLICABILITY_COLUMN,
        AUTONOMY_COLUMN,
        CONTEXT_REASON_COLUMN,
        DEFAULT_CONFIG,
        item_id,
        load_cases,
        load_config,
        prediction_rows,
        sha256_bytes,
        stance_column,
        write_csv,
        write_json,
    )


AUTONOMY_HEADERS = [
    "annotation_row",
    "item_id",
    "proposition_text",
    AUTONOMY_COLUMN,
    CONTEXT_REASON_COLUMN,
    "annotation_comment",
]

RELATION_HEADERS = [
    "annotation_row",
    "item_id",
    "annotation_scope",
    "case_id",
    "clinical_case",
    "question",
    *[f"option{i}_text" for i in range(1, 6)],
    "proposition_text",
    "source_passage_marked",
    APPLICABILITY_COLUMN,
    *[stance_column(i) for i in range(1, 6)],
    "annotation_comment",
]


def _claim_predictions(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    claims: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["case_id"], row["claim_id"])
        current = claims.setdefault(key, {
            "case_id": row["case_id"],
            "claim_id": row["claim_id"],
            "applicability": row["applicability"],
            "model": row["model"],
            "call_id": row["call_id"],
            "options": {},
        })
        if current["applicability"] != row["applicability"]:
            raise ValueError(f"Inconsistent applicability for {key}")
        option_number = int(row["option_number"])
        if option_number in current["options"]:
            raise ValueError(f"Duplicate option prediction for {key}/{option_number}")
        current["options"][option_number] = {
            "stance": row["stance"],
            "justification": row["justification"],
        }
    return claims


def _stratum(prediction: dict[str, Any]) -> str:
    stances = {value["stance"] for value in prediction["options"].values()}
    if "ATTACK" in stances:
        return "any_attack"
    if "SUPPORT" in stances:
        return "support_only"
    return "other"


def _select_case(
    candidates: list[dict[str, Any]],
    count: int,
    negative_cues: list[str],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    for candidate in candidates:
        candidate["stratum"] = _stratum(candidate["prediction"])
        searchable = f"{candidate['proposition']['text']} {candidate['proposition']['source_passage']}".casefold()
        candidate["negative_cue"] = next(
            (cue for cue in negative_cues if cue.casefold() in searchable), ""
        )
        candidate["selection_reason"] = ""

    pools = {
        name: [item for item in candidates if item["stratum"] == name]
        for name in ("any_attack", "support_only", "other")
    }
    for pool in pools.values():
        rng.shuffle(pool)

    selected: list[dict[str, Any]] = []
    for item in pools["any_attack"][:2]:
        item["selection_reason"] = "hasta_2_con_attack"
        selected.append(item)
    for item in pools["support_only"][:2]:
        item["selection_reason"] = "hasta_2_solo_support"
        selected.append(item)

    selected_ids = {item["proposition"]["proposition_id"] for item in selected}
    remaining = [
        item for item in candidates
        if item["proposition"]["proposition_id"] not in selected_ids
    ]
    negative = [item for item in remaining if item["negative_cue"]]
    ordinary = [item for item in remaining if not item["negative_cue"]]
    rng.shuffle(negative)
    rng.shuffle(ordinary)
    for item in negative + ordinary:
        if len(selected) >= count:
            break
        item["selection_reason"] = (
            "relleno_prioridad_indicio_negacion" if item["negative_cue"] else "relleno_aleatorio"
        )
        selected.append(item)

    if len(selected) != count:
        raise ValueError(f"Could only select {len(selected)} of {count} requested claims")
    for order, item in enumerate(selected, 1):
        item["selection_order"] = order
    audit = []
    selected_lookup = {item["proposition"]["proposition_id"]: item for item in selected}
    for item in candidates:
        prop_id = item["proposition"]["proposition_id"]
        audit.append({
            "case_id": item["case"].case_id,
            "claim_id": prop_id,
            "stratum": item["stratum"],
            "negative_cue": item["negative_cue"],
            "selected": prop_id in selected_lookup,
            "selection_order": selected_lookup.get(prop_id, {}).get("selection_order"),
            "selection_reason": selected_lookup.get(prop_id, {}).get("selection_reason", ""),
        })
    return selected, audit


def _autonomy_row(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "item_id": item["item_id"],
        "proposition_text": item["proposition"]["text"],
        AUTONOMY_COLUMN: "",
        CONTEXT_REASON_COLUMN: "",
        "annotation_comment": "",
    }


def _relation_row(item: dict[str, Any]) -> dict[str, Any]:
    case = item["case"]
    external = item["item_type"] == "external"
    row: dict[str, Any] = {
        "item_id": item["item_id"],
        "annotation_scope": "FILL_B_C" if external else "NO_B_C_CLINICAL",
        "case_id": case.case_id,
        "clinical_case": case.clinical_case if external else "",
        "question": case.question if external else "",
        "proposition_text": item["proposition"]["text"],
        "source_passage_marked": item["proposition"]["marked_source_passage"] if external else "",
        APPLICABILITY_COLUMN: "",
        "annotation_comment": "",
    }
    for option_number in range(1, 6):
        row[f"option{option_number}_text"] = (
            case.options[option_number - 1]
            if external and option_number <= len(case.options) else ""
        )
        row[stance_column(option_number)] = ""
    return row


def _key_row(item: dict[str, Any]) -> dict[str, Any]:
    case = item["case"]
    prediction = item.get("prediction")
    row: dict[str, Any] = {
        "item_id": item["item_id"],
        "item_type": item["item_type"],
        "case_id": case.case_id,
        "proposition_id": item["proposition"]["proposition_id"],
        "proposition_text": item["proposition"]["text"],
        "source_passage_marked": item["proposition"]["marked_source_passage"],
        "selection_stratum": item.get("stratum", "clinical_all"),
        "selection_reason": item.get("selection_reason", "all_clinical_propositions"),
        "negative_cue": item.get("negative_cue", ""),
        "pred_applicability": prediction["applicability"] if prediction else "",
        "model": prediction["model"] if prediction else "",
        "call_id": prediction["call_id"] if prediction else "",
    }
    for option_number in range(1, 6):
        option = prediction["options"].get(option_number) if prediction else None
        row[f"pred_stance_opt{option_number}"] = option["stance"] if option else ""
        row[f"pred_justification_opt{option_number}"] = option["justification"] if option else ""
    return row


def _number_and_write(path: Path, headers: list[str], rows: list[dict[str, Any]]) -> None:
    numbered = [{**row, "annotation_row": index} for index, row in enumerate(rows, 1)]
    write_csv(path, headers, numbered)


def make_sample(
    predictions_path: Path,
    output: Path,
    config_path: Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config = load_config(config_path)
    cases = load_cases(config_path)
    rows = prediction_rows(predictions_path)
    if len(rows) != config["expected"]["pairs"]:
        raise ValueError(
            f"Expected {config['expected']['pairs']} pair predictions, observed {len(rows)}"
        )
    predictions = _claim_predictions(rows)
    if len(predictions) != config["expected"]["external"]:
        raise ValueError("Predictions do not cover the 200 external claims")

    rng = random.Random(config["seed"])
    selected_external: list[dict[str, Any]] = []
    selection_audit: list[dict[str, Any]] = []
    for case in cases:
        candidates = []
        for proposition in case.external:
            key = (case.case_id, proposition["proposition_id"])
            prediction = predictions.get(key)
            if prediction is None or len(prediction["options"]) != len(case.options):
                raise ValueError(f"Missing complete prediction for {key}")
            candidates.append({
                "case": case,
                "proposition": proposition,
                "prediction": prediction,
                "item_type": "external",
                "item_id": item_id(case.case_id, proposition["proposition_id"], "external_evidence"),
            })
        selected, audit = _select_case(
            candidates,
            config["sample_external_per_case"],
            config["negative_cues"],
            rng,
        )
        selected_external.extend(selected)
        selection_audit.extend(audit)

    clinical = [
        {
            "case": case,
            "proposition": proposition,
            "prediction": None,
            "item_type": "clinical",
            "item_id": item_id(case.case_id, proposition["proposition_id"], "clinical_case"),
        }
        for case in cases for proposition in case.clinical
    ]
    all_items = selected_external + clinical
    if len(selected_external) != config["expected"]["sampled_external"]:
        raise ValueError("External sample size mismatch")
    if len(all_items) != config["expected"]["annotation_rows"]:
        raise ValueError("Annotation item count mismatch")

    output.mkdir(parents=True, exist_ok=True)
    autonomy_items = list(all_items)
    relation_items = list(all_items)
    random.Random(config["seed"] + 1001).shuffle(autonomy_items)
    random.Random(config["seed"] + 2002).shuffle(relation_items)
    _number_and_write(
        output / "annotation_autonomy_blind.csv",
        AUTONOMY_HEADERS,
        [_autonomy_row(item) for item in autonomy_items],
    )
    _number_and_write(
        output / "annotation_blind.csv",
        RELATION_HEADERS,
        [_relation_row(item) for item in relation_items],
    )

    key_headers = [
        "item_id", "item_type", "case_id", "proposition_id", "proposition_text",
        "source_passage_marked", "selection_stratum", "selection_reason", "negative_cue",
        "pred_applicability", "model", "call_id",
        *[name for i in range(1, 6) for name in (
            f"pred_stance_opt{i}", f"pred_justification_opt{i}"
        )],
    ]
    write_csv(output / "sample_key.csv", key_headers, [_key_row(item) for item in all_items])

    reannotation = random.Random(config["seed"] + 3003).sample(
        selected_external, config["reannotation_external"]
    )
    re_autonomy = list(reannotation)
    re_relations = list(reannotation)
    random.Random(config["seed"] + 4004).shuffle(re_autonomy)
    random.Random(config["seed"] + 5005).shuffle(re_relations)
    _number_and_write(
        output / "annotation_reannotation_autonomy_blind.csv",
        AUTONOMY_HEADERS,
        [_autonomy_row(item) for item in re_autonomy],
    )
    _number_and_write(
        output / "annotation_reannotation_blind.csv",
        RELATION_HEADERS,
        [_relation_row(item) for item in re_relations],
    )

    write_json(output / "selection_audit.json", {
        "seed": config["seed"],
        "negative_cues": config["negative_cues"],
        "candidates": selection_audit,
    })
    manifest = {
        "header": "diagnóstico dirigido",
        "seed": config["seed"],
        "predictions_path": str(predictions_path),
        "predictions_sha256": sha256_bytes(predictions_path.read_bytes()),
        "external_selected": len(selected_external),
        "clinical_included": len(clinical),
        "annotation_rows": len(all_items),
        "reannotation_rows": len(reannotation),
        "reannotation_item_ids": [item["item_id"] for item in reannotation],
        "files": {
            "autonomy": "annotation_autonomy_blind.csv",
            "relations": "annotation_blind.csv",
            "key": "sample_key.csv",
            "reannotation_autonomy": "annotation_reannotation_autonomy_blind.csv",
            "reannotation_relations": "annotation_reannotation_blind.csv",
        },
    }
    write_json(output / "sample_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the blind E-B pilot annotation sample")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    result = make_sample(args.predictions, args.output, args.config)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
