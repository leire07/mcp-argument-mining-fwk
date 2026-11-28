from __future__ import annotations

import ast
import csv
import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from .models import AgenticArgumentComponent, AgenticArgumentRelation


def _cell(value: str):
    value = value.strip()
    if not value:
        return []
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _sentence_text(tokens: list[str]) -> str:
    # The HF data are tokenised; a deterministic space join preserves every token and
    # gives us stable offsets for benchmarking. We never claim these are original offsets.
    return " ".join(tokens)


@dataclass
class AdaptedCase:
    case_id: str
    text: str
    gold_components: list[AgenticArgumentComponent]
    gold_relations: list[AgenticArgumentRelation]
    relation_mapping_warnings: list[dict]


def _components(case_id: str, sentences: list[list[str]], labels: list[list[str]]):
    if len(sentences) != len(labels):
        raise ValueError(f"{case_id}: text/labels sentence count differs")
    full_parts, components = [], []
    cursor = 0
    serial = 0
    for tokens, tags in zip(sentences, labels):
        if len(tokens) != len(tags):
            raise ValueError(f"{case_id}: token/label count differs")
        sentence = _sentence_text(tokens)
        token_starts, pos = [], 0
        for i, token in enumerate(tokens):
            token_starts.append(pos)
            pos += len(token) + (1 if i < len(tokens)-1 else 0)
        i = 0
        while i < len(tokens):
            tag = tags[i]
            if not tag.startswith("B-"):
                i += 1
                continue
            label = tag[2:].lower()
            if label not in {"premise", "claim"}:
                i += 1
                continue
            j = i + 1
            while j < len(tokens) and tags[j] == f"I-{tag[2:]}":
                j += 1
            local_start = token_starts[i]
            local_end = token_starts[j-1] + len(tokens[j-1])
            text = sentence[local_start:local_end]
            serial += 1
            components.append(AgenticArgumentComponent(
                component_id=f"gold_{case_id}_{serial:03d}", case_id=case_id,
                component_type=label, text=text, start_char=cursor+local_start,
                end_char=cursor+local_end, source_kind="casimedicos", input_kind="gold"))
            i = j
        full_parts.append(sentence)
        cursor += len(sentence) + 1
    return "\n".join(full_parts), components


def _map_endpoint(text: str, components: list[AgenticArgumentComponent]):
    target = _norm(text)
    exact = [c for c in components if _norm(c.text) == target]
    if len(exact) == 1:
        return exact[0], 1.0
    scored = sorted(((SequenceMatcher(None, target, _norm(c.text)).ratio(), c) for c in components),
                    key=lambda x: x[0], reverse=True)
    return (scored[0][1], scored[0][0]) if scored and scored[0][0] >= .90 else (None, scored[0][0] if scored else 0.0)


def adapt_row(row: dict) -> AdaptedCase:
    case_id = str(row["id"])
    sentences, labels, raw_relations = _cell(row["text"]), _cell(row["labels"]), _cell(row["relations"])
    text, components = _components(case_id, sentences, labels)
    relations, warnings = [], []
    for idx, triple in enumerate(raw_relations):
        if len(triple) != 3:
            warnings.append({"relation_index": idx, "reason": "invalid_triplet", "value": triple})
            continue
        source_text, target_text, label = triple
        source, ss = _map_endpoint(source_text, components)
        target, ts = _map_endpoint(target_text, components)
        relation = str(label).strip().lower()
        if relation not in {"support", "attack"} or source is None or target is None:
            warnings.append({"relation_index": idx, "reason": "unmapped_relation",
                             "label": label, "source_score": ss, "target_score": ts,
                             "source": source_text, "target": target_text})
            continue
        relations.append(AgenticArgumentRelation(
            relation_id=f"gold_rel_{case_id}_{idx+1:03d}", source_component_id=source.component_id,
            target_component_id=target.component_id, relation_type=relation, input_kind="gold"))
    return AdaptedCase(case_id, text, components, relations, warnings)


def adapt_csv(source: Path, output: Path, max_cases: int | None = None):
    output.mkdir(parents=True, exist_ok=False)
    manifest = []
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        for n, row in enumerate(csv.DictReader(handle)):
            if max_cases is not None and len(manifest) >= max_cases:
                break
            if not row.get("text", "").strip():
                continue
            case = adapt_row(row)
            folder = output / case.case_id
            folder.mkdir()
            (folder / "text.txt").write_text(case.text, encoding="utf-8")
            for name, data in (("gold_components.json", [x.model_dump() for x in case.gold_components]),
                               ("gold_relations.json", [x.model_dump() for x in case.gold_relations]),
                               ("relation_mapping_warnings.json", case.relation_mapping_warnings)):
                (folder / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest.append({"case_id": case.case_id, "components": len(case.gold_components),
                             "relations": len(case.gold_relations), "warnings": len(case.relation_mapping_warnings)})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
