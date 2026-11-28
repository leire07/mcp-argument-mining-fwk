"""Read-only audit of CasiMedicos-Arg components and relation endpoints."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path


SUPPORTED_LABELS = {"support": "SUPPORT", "attack": "ATTACK"}


def parse_cell(value: str):
    value = value.strip()
    if not value:
        return []
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def extract_components(case_id: str, sentences: list, labels: list) -> tuple[list[dict], list[dict]]:
    problems: list[dict] = []
    components: list[dict] = []
    if len(sentences) != len(labels):
        return components, [{"case_id": case_id, "reason": "sentence_count_mismatch"}]
    serial = 0
    for sentence_index, (tokens, tags) in enumerate(zip(sentences, labels)):
        if len(tokens) != len(tags):
            problems.append({
                "case_id": case_id,
                "sentence_index": sentence_index,
                "reason": "token_label_count_mismatch",
                "tokens": len(tokens),
                "labels": len(tags),
            })
            continue
        index = 0
        while index < len(tags):
            tag = str(tags[index])
            if tag.startswith("I-") and (index == 0 or str(tags[index - 1]) not in {tag, f"B-{tag[2:]}"}):
                problems.append({
                    "case_id": case_id,
                    "sentence_index": sentence_index,
                    "token_index": index,
                    "reason": "orphan_inside_tag",
                    "tag": tag,
                })
            if not tag.startswith("B-") or tag[2:].casefold() not in {"claim", "premise"}:
                index += 1
                continue
            raw_type = tag[2:]
            component_type = raw_type.casefold()
            end = index + 1
            while end < len(tags) and str(tags[end]) == f"I-{raw_type}":
                end += 1
            serial += 1
            text = " ".join(str(token) for token in tokens[index:end])
            components.append({
                "component_id": f"gold_{case_id}_{serial:03d}",
                "component_type": component_type,
                "text": text,
                "normalized_text": normalize(text),
            })
            index = end
    return components, problems


def resolve_endpoint(text: str, components: list[dict]) -> dict:
    wanted = normalize(text)
    exact = [item for item in components if item["normalized_text"] == wanted]
    if len(exact) == 1:
        return {"status": "exact_unique", "component_type": exact[0]["component_type"],
                "component_id": exact[0]["component_id"], "score": 1.0}
    if len(exact) > 1:
        types = sorted({item["component_type"] for item in exact})
        return {
            "status": "exact_multiple_same_type" if len(types) == 1 else "exact_multiple_mixed_type",
            "component_type": types[0] if len(types) == 1 else None,
            "component_id": None,
            "candidate_ids": [item["component_id"] for item in exact],
            "score": 1.0,
        }
    scored = sorted(
        ((SequenceMatcher(None, wanted, item["normalized_text"]).ratio(), item) for item in components),
        key=lambda pair: pair[0],
        reverse=True,
    )
    if not scored or scored[0][0] < 0.90:
        return {"status": "unmapped", "component_type": None, "component_id": None,
                "score": scored[0][0] if scored else 0.0}
    best_score = scored[0][0]
    best = [item for score, item in scored if abs(score - best_score) < 1e-12]
    types = sorted({item["component_type"] for item in best})
    return {
        "status": "fuzzy_unique" if len(best) == 1 else
                  ("fuzzy_multiple_same_type" if len(types) == 1 else "fuzzy_multiple_mixed_type"),
        "component_type": types[0] if len(types) == 1 else None,
        "component_id": best[0]["component_id"] if len(best) == 1 else None,
        "candidate_ids": [item["component_id"] for item in best],
        "score": best_score,
    }


def analyze(path: Path) -> dict:
    cases = 0
    ids: list[str] = []
    component_counts: Counter = Counter()
    relation_counts: Counter = Counter()
    endpoint_statuses: Counter = Counter()
    relation_mapping: Counter = Counter()
    unresolved_patterns: Counter = Counter()
    distributions: dict[str, Counter] = {"SUPPORT": Counter(), "ATTACK": Counter()}
    integrity_problems: list[dict] = []
    mapping_problem_samples: list[dict] = []
    unresolved_mapping_samples: list[dict] = []
    empty_case_ids: list[str] = []

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if columns != ["id", "text", "labels", "relations"]:
            raise ValueError(f"Unexpected columns: {columns}")
        for row_index, row in enumerate(reader, start=2):
            cases += 1
            case_id = str(row["id"])
            ids.append(case_id)
            try:
                sentences = parse_cell(row["text"])
                labels = parse_cell(row["labels"])
                relations = parse_cell(row["relations"])
            except (SyntaxError, ValueError) as exc:
                integrity_problems.append({"case_id": case_id, "row": row_index,
                                           "reason": "cell_parse_error", "message": str(exc)})
                continue
            if not sentences or not labels:
                empty_case_ids.append(case_id)
                integrity_problems.append({"case_id": case_id, "row": row_index,
                                           "reason": "empty_text_or_labels"})
            components, problems = extract_components(case_id, sentences, labels)
            integrity_problems.extend(problems)
            component_counts.update(item["component_type"] for item in components)
            for relation_index, triple in enumerate(relations):
                if not isinstance(triple, (list, tuple)) or len(triple) != 3:
                    relation_counts["INVALID_TRIPLE"] += 1
                    mapping_problem_samples.append({"case_id": case_id, "relation_index": relation_index,
                                                    "reason": "invalid_triple", "value": triple})
                    continue
                source_text, target_text, raw_label = triple
                normalized_label = normalize(raw_label).replace("_", "-").replace(" ", "-")
                label = SUPPORTED_LABELS.get(normalized_label)
                if label is None:
                    relation_counts[normalized_label.upper() or "EMPTY_LABEL"] += 1
                    continue
                relation_counts[label] += 1
                source = resolve_endpoint(source_text, components)
                target = resolve_endpoint(target_text, components)
                endpoint_statuses[f"source:{source['status']}"] += 1
                endpoint_statuses[f"target:{target['status']}"] += 1
                if source["component_type"] and target["component_type"]:
                    pair = f"{source['component_type'].title()}→{target['component_type'].title()}"
                    distributions[label][pair] += 1
                    if source["status"] == target["status"] == "exact_unique":
                        relation_mapping["fully_exact_unique"] += 1
                    else:
                        relation_mapping["type_resolved_with_mapping_warning"] += 1
                else:
                    relation_mapping["unresolved_type"] += 1
                    pattern = f"source:{source['status']}|target:{target['status']}"
                    unresolved_patterns[pattern] += 1
                    unresolved_mapping_samples.append({
                        "case_id": case_id,
                        "relation_index": relation_index,
                        "label": label,
                        "source_text": source_text,
                        "target_text": target_text,
                        "source_resolution": source,
                        "target_resolution": target,
                    })
                if source["status"] != "exact_unique" or target["status"] != "exact_unique":
                    if len(mapping_problem_samples) < 50:
                        mapping_problem_samples.append({
                            "case_id": case_id,
                            "relation_index": relation_index,
                            "label": label,
                            "source_text": source_text,
                            "target_text": target_text,
                            "source_resolution": source,
                            "target_resolution": target,
                        })

    duplicates = sorted(item for item, count in Counter(ids).items() if count > 1)
    return {
        "source_file": str(path),
        "columns": ["id", "text", "labels", "relations"],
        "cases": cases,
        "unique_case_ids": len(set(ids)),
        "duplicate_case_ids": duplicates,
        "empty_case_count": len(empty_case_ids),
        "empty_case_ids": empty_case_ids,
        "components": {
            "total": sum(component_counts.values()),
            "Claim": component_counts["claim"],
            "Premise": component_counts["premise"],
        },
        "relations": dict(sorted(relation_counts.items())),
        "source_target_distribution": {
            label: {pair: counts[pair] for pair in
                    ("Claim→Claim", "Premise→Claim", "Claim→Premise", "Premise→Premise")}
            for label, counts in distributions.items()
        },
        "endpoint_mapping_statuses": dict(sorted(endpoint_statuses.items())),
        "relation_mapping_summary": dict(sorted(relation_mapping.items())),
        "unresolved_mapping_patterns": dict(sorted(unresolved_patterns.items())),
        "integrity_problems": integrity_problems,
        "mapping_problem_samples": mapping_problem_samples,
        "unresolved_mapping_samples": unresolved_mapping_samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.input)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
