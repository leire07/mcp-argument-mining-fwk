"""Build deterministic CasiMedicos-Arg relation-classification splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from analyze_dataset import extract_components, normalize, parse_cell


LABEL_TO_ID = {"NONE": 0, "SUPPORT": 1, "ATTACK": 2}
GOLD_LABELS = {"support": "SUPPORT", "attack": "ATTACK"}


def endpoint_candidates(text: str, components: list[dict]) -> set[str]:
    """Conservatively identify BIO components that may denote a gold endpoint."""
    wanted = normalize(text)
    exact = {item["component_id"] for item in components if item["normalized_text"] == wanted}
    if exact:
        return exact
    contained = {
        item["component_id"] for item in components
        if min(len(wanted), len(item["normalized_text"])) >= 4
        and (wanted in item["normalized_text"] or item["normalized_text"] in wanted)
    }
    scores = [(SequenceMatcher(None, wanted, item["normalized_text"]).ratio(), item)
              for item in components]
    if not scores:
        return contained
    best_score = max(score for score, _ in scores)
    best = {item["component_id"] for score, item in scores if abs(score - best_score) < 1e-12}
    return contained | best


def stable_example_id(split: str, case_id: str, source: str, target: str, label: str, serial: int) -> str:
    value = "\n".join((split, case_id, normalize(source), normalize(target), label, str(serial)))
    return "rel_" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def read_cases(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["id", "text", "labels", "relations"]:
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        return list(reader)


def build_split(
    path: Path,
    split: str,
    seed: int,
    none_ratio: float = 1.0,
    excluded_official_relations: dict[tuple[str, str, str, str], str] | None = None,
    forbidden_none_pairs: set[tuple[str, str]] | None = None,
) -> tuple[list[dict], dict]:
    excluded_official_relations = excluded_official_relations or {}
    forbidden_none_pairs = forbidden_none_pairs or set()
    positives: list[dict] = []
    none_pool: dict[tuple[str, str, str], dict] = {}
    case_ids: list[str] = []
    excluded_component_pairs = 0
    excluded_text_pairs = 0
    excluded_forbidden_none_pairs = 0
    removed_official_relations: list[dict] = []
    empty_cases = 0

    for row in read_cases(path):
        case_id = str(row["id"])
        case_ids.append(case_id)
        sentences = parse_cell(row["text"])
        labels = parse_cell(row["labels"])
        relations = parse_cell(row["relations"])
        if not sentences or not labels:
            empty_cases += 1
        components, problems = extract_components(case_id, sentences, labels)
        if problems and any(item["reason"] != "orphan_inside_tag" for item in problems):
            raise ValueError(f"BIO integrity problem in {case_id}: {problems[:3]}")

        positive_text_pairs: set[tuple[str, str]] = set()
        blocked_component_pairs: set[tuple[str, str]] = set()
        for relation_index, triple in enumerate(relations):
            if not isinstance(triple, (list, tuple)) or len(triple) != 3:
                raise ValueError(f"Invalid relation triple in {case_id}: {triple!r}")
            source_text, target_text, raw_label = map(str, triple)
            raw_key = normalize(raw_label).replace("_", "-").replace(" ", "-")
            label = GOLD_LABELS.get(raw_key)
            if label is None:
                if raw_key == "partial-attack":
                    continue
                raise ValueError(f"Unsupported relation label in {case_id}: {raw_label!r}")
            positive_text_pairs.add((normalize(source_text), normalize(target_text)))
            relation_record = {
                "example_id": stable_example_id(split, case_id, source_text, target_text,
                                                label, relation_index),
                "case_id": case_id,
                "source_text": source_text.strip(),
                "target_text": target_text.strip(),
                "label": label,
                "label_id": LABEL_TO_ID[label],
                "origin": "official_relation",
                "relation_index": relation_index,
            }
            relation_key = (case_id, normalize(source_text), normalize(target_text), label)
            if relation_key in excluded_official_relations:
                removed_official_relations.append({
                    **relation_record,
                    "removal_reason": excluded_official_relations[relation_key],
                })
            else:
                positives.append(relation_record)
            source_ids = endpoint_candidates(source_text, components)
            target_ids = endpoint_candidates(target_text, components)
            blocked_component_pairs.update((source_id, target_id)
                                           for source_id in source_ids for target_id in target_ids)

        claims = [item for item in components if item["component_type"] == "claim"]
        for source in components:
            for target in claims:
                if source["component_id"] == target["component_id"]:
                    continue
                component_pair = (source["component_id"], target["component_id"])
                text_pair = (source["normalized_text"], target["normalized_text"])
                if component_pair in blocked_component_pairs:
                    excluded_component_pairs += 1
                    continue
                if text_pair in positive_text_pairs:
                    excluded_text_pairs += 1
                    continue
                if text_pair in forbidden_none_pairs:
                    excluded_forbidden_none_pairs += 1
                    continue
                key = (case_id, *text_pair)
                none_pool.setdefault(key, {
                    "case_id": case_id,
                    "source_text": source["text"],
                    "target_text": target["text"],
                    "label": "NONE",
                    "label_id": LABEL_TO_ID["NONE"],
                    "origin": "sampled_unrelated_bio_pair",
                    "source_component_id": source["component_id"],
                    "target_component_id": target["component_id"],
                })

    ordered_none = [none_pool[key] for key in sorted(none_pool)]
    none_limit = min(len(ordered_none), round(len(positives) * none_ratio))
    selected_indices = sorted(random.Random(seed).sample(range(len(ordered_none)), none_limit))
    selected_none = []
    for serial, index in enumerate(selected_indices):
        item = ordered_none[index]
        item["example_id"] = stable_example_id(
            split, item["case_id"], item["source_text"], item["target_text"], "NONE", serial
        )
        selected_none.append(item)

    examples = positives + selected_none
    random.Random(seed).shuffle(examples)
    counts = Counter(item["label"] for item in examples)
    return examples, {
        "source_file": str(path),
        "cases": len(case_ids),
        "unique_case_ids": len(set(case_ids)),
        "case_ids": sorted(set(case_ids)),
        "empty_cases": empty_cases,
        "positive_examples": len(positives),
        "none_candidate_pool": len(ordered_none),
        "none_sample_limit": none_limit,
        "none_ratio_to_positives": none_ratio,
        "seed": seed,
        "distribution": {label: counts[label] for label in ("NONE", "SUPPORT", "ATTACK")},
        "positive_component_pairs_blocked": excluded_component_pairs,
        "positive_text_pairs_blocked": excluded_text_pairs,
        "validation_overlap_none_candidates_blocked": excluded_forbidden_none_pairs,
        "removed_official_relations": removed_official_relations,
    }


def contradictory_pairs(examples: list[dict]) -> list[dict]:
    labels_by_pair: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for item in examples:
        key = (item["case_id"], normalize(item["source_text"]), normalize(item["target_text"]))
        labels_by_pair[key].add(item["label"])
    return [
        {"case_id": key[0], "source": key[1], "target": key[2], "labels": sorted(labels)}
        for key, labels in labels_by_pair.items() if len(labels) > 1
    ]


def pair_keys(examples: list[dict]) -> set[tuple[str, str]]:
    return {(normalize(item["source_text"]), normalize(item["target_text"])) for item in examples}


def overlap_details(train: list[dict], validation: list[dict]) -> list[dict]:
    train_by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    validation_by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for collection, index in ((train, train_by_pair), (validation, validation_by_pair)):
        for item in collection:
            key = (normalize(item["source_text"]), normalize(item["target_text"]))
            index[key].append({
                "case_id": item["case_id"], "label": item["label"], "origin": item["origin"],
            })
    return [
        {"source": key[0], "target": key[1],
         "train": train_by_pair[key], "validation": validation_by_pair[key]}
        for key in sorted(set(train_by_pair) & set(validation_by_pair))
    ]


def write_jsonl(path: Path, examples: list[dict]) -> None:
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in examples),
                    encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    initial_train, initial_train_stats = build_split(args.train, "train", args.seed)
    validation, validation_stats = build_split(args.validation, "validation", args.seed)

    initial_contradictions = contradictory_pairs(initial_train)
    initial_overlap_records = overlap_details(initial_train, validation)
    exclusions: dict[tuple[str, str, str, str], str] = {}
    for contradiction in initial_contradictions:
        pair = (contradiction["source"], contradiction["target"])
        for item in initial_train:
            if (item["case_id"] == contradiction["case_id"]
                    and (normalize(item["source_text"]), normalize(item["target_text"])) == pair
                    and item["origin"] == "official_relation"):
                exclusions[(item["case_id"], *pair, item["label"])] = (
                    "same directed TRAIN pair has contradictory SUPPORT and ATTACK annotations"
                )
    for overlap in initial_overlap_records:
        if not any(item["origin"] == "official_relation" for item in overlap["validation"]):
            continue
        pair = (overlap["source"], overlap["target"])
        for item in initial_train:
            if ((normalize(item["source_text"]), normalize(item["target_text"])) == pair
                    and item["origin"] == "official_relation"):
                exclusions[(item["case_id"], *pair, item["label"])] = (
                    "exact positive input also occurs in official VALIDATION; removed from TRAIN"
                )

    validation_pairs = pair_keys(validation)
    train, train_stats = build_split(
        args.train,
        "train",
        args.seed,
        excluded_official_relations=exclusions,
        forbidden_none_pairs=validation_pairs,
    )
    train_cases = set(train_stats["case_ids"])
    validation_cases = set(validation_stats["case_ids"])
    case_overlap = sorted(train_cases & validation_cases)
    example_overlap = sorted(pair_keys(train) & pair_keys(validation))
    example_overlap_records = overlap_details(train, validation)
    train_contradictions = contradictory_pairs(train)
    validation_contradictions = contradictory_pairs(validation)
    positive_none_overlap = {
        split: sum(1 for item in contradictions if "NONE" in item["labels"])
        for split, contradictions in (("train", train_contradictions),
                                      ("validation", validation_contradictions))
    }
    sanity = {
        "case_overlap_count": len(case_overlap),
        "case_overlap": case_overlap,
        "directed_text_pair_overlap_count": len(example_overlap),
        "directed_text_pair_overlap_samples": example_overlap[:20],
        "directed_text_pair_overlap_details": example_overlap_records,
        "train_contradictory_pairs": train_contradictions,
        "validation_contradictory_pairs": validation_contradictions,
        "positive_none_overlap": positive_none_overlap,
        "direction_preserved": True,
        "validation_rules_derived_from_train_only": True,
        "test_used": False,
    }
    none_key = lambda item: (item["case_id"], normalize(item["source_text"]),
                             normalize(item["target_text"]))
    initial_none = {none_key(item): item for item in initial_train if item["label"] == "NONE"}
    final_none = {none_key(item): item for item in train if item["label"] == "NONE"}
    removed_none = [
        {**item, "removal_reason": (
            "exact input overlaps VALIDATION" if
            (normalize(item["source_text"]), normalize(item["target_text"])) in validation_pairs
            else "removed by deterministic NONE resampling after TRAIN positive cleaning"
        )}
        for key, item in initial_none.items() if key not in final_none
    ]
    added_none = [
        {**item, "addition_reason": "selected by deterministic NONE resampling with seed=42"}
        for key, item in final_none.items() if key not in initial_none
    ]
    cleaning = {
        "policy": {
            "seed": args.seed,
            "validation_modified": False,
            "contradictory_train_pair": "remove both official annotations from TRAIN",
            "positive_train_validation_overlap": "remove official relation from TRAIN only",
            "none_train_validation_overlap": "forbid from TRAIN NONE pool and resample TRAIN NONE",
        },
        "initial_train_statistics": initial_train_stats,
        "removed_official_relations": train_stats["removed_official_relations"],
        "initial_train_validation_overlap": initial_overlap_records,
        "removed_none_examples": removed_none,
        "replacement_none_examples": added_none,
        "validation_example_count_before": len(validation),
        "validation_example_count_after": len(validation),
        "validation_unchanged": True,
    }
    if case_overlap or example_overlap or train_contradictions or validation_contradictions:
        (args.output / "sanity_failure.json").write_text(
            json.dumps({"train_before_cleaning": initial_train_stats, "train": train_stats,
                        "validation": validation_stats, "cleaning": cleaning,
                        "sanity_checks": sanity}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        raise ValueError("Dataset sanity check failed; see sanity_failure.json")

    write_jsonl(args.output / "train.jsonl", train)
    write_jsonl(args.output / "validation.jsonl", validation)
    stats = {"train": train_stats, "validation": validation_stats, "sanity_checks": sanity}
    (args.output / "dataset_statistics.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output / "cleaning_manifest.json").write_text(
        json.dumps(cleaning, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
