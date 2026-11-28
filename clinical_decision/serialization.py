from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .models import Condition, PredictionInput


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serialize_evidence(records: list[dict[str, Any]]) -> str:
    lines = ["EXTERNAL EVIDENCE:"]
    for index, record in enumerate(records, start=1):
        lines.extend([
            f"[E{index:03d}] evidence_id={record['evidence_id']}",
            f"Title: {record.get('title') or '(untitled)'}",
            f"Passage: {record['passage_text']}",
            f"Source: {record.get('source') or '(unknown)'}; document_id={record.get('document_id') or '(none)'}; url={record.get('url') or '(none)'}",
            "",
        ])
    return "\n".join(lines).rstrip()


def serialize_propositions(document: dict[str, Any]) -> str:
    """Render proposition text grouped by source, without relations or gold."""
    propositions = document if isinstance(document, list) else document["propositions"]
    has_origin = any(
        proposition.get("origin_type") or (proposition.get("source_span") or {}).get("origin_type")
        for proposition in propositions
    )
    if not has_origin:
        lines = ["PROPOSITIONS:"]
        lines.extend(
            f"[P{index:03d}] proposition_id={item['proposition_id']}; text={item['text']}"
            for index, item in enumerate(propositions, start=1)
        )
        if len(lines) == 1:
            lines.append("(none)")
        return "\n".join(lines)
    clinical, external = [], []
    for proposition in propositions:
        source_span = proposition.get("source_span") or {}
        origin = proposition.get("origin_type") or source_span.get("origin_type")
        (clinical if origin == "clinical_case" else external).append(proposition)
    lines = ["CLINICAL PROPOSITIONS:"]
    for index, proposition in enumerate(clinical, start=1):
        lines.append(f"[CP{index:03d}] proposition_id={proposition['proposition_id']}; text={proposition['text']}")
    if not clinical:
        lines.append("(none)")
    lines.extend(["", "EXTERNAL PROPOSITIONS:"])
    for index, proposition in enumerate(external, start=1):
        evidence_id = proposition.get("evidence_id") or (proposition.get("source_span") or {}).get("evidence_id")
        lines.append(
            f"[EP{index:03d}] proposition_id={proposition['proposition_id']}; "
            f"evidence_id={evidence_id or '(none)'}; text={proposition['text']}"
        )
    if not external:
        lines.append("(none)")
    return "\n".join(lines)


def serialize_xaif(xaif: dict[str, Any], provenance: dict[str, Any]) -> str:
    """Create a deterministic, human-readable view without modifying the xAIF."""
    aif = xaif["AIF"]
    nodes = {str(node["nodeID"]): node for node in aif["nodes"]}
    incoming: dict[str, list[str]] = defaultdict(list)
    outgoing: dict[str, list[str]] = defaultdict(list)
    for edge in aif["edges"]:
        source, target = str(edge["fromID"]), str(edge["toID"])
        outgoing[source].append(target)
        incoming[target].append(source)

    source_by_claim = {item["proposition_id"]: item for item in provenance["propositions"]}
    mappings = xaif.get("frameworkTrace", {}).get("proposition_mappings")
    case_centred = mappings is not None
    if not case_centred:
        mappings = xaif.get("oamfTrace", {}).get("claim_mappings", [])
    label_by_i_node: dict[str, str] = {}
    claim_by_label: dict[str, str] = {}
    evidence_by_label: dict[str, str] = {}
    clinical_lines = ["CLINICAL ARGUMENTS:"]
    external_lines = ["EXTERNAL ARGUMENTS:"]
    legacy_argument_lines = ["ARGUMENTS:"]
    source_lines = ["SOURCES:"]
    for index, mapping in enumerate(mappings, start=1):
        label = f"A{index:03d}"
        i_node_id = str(mapping["i_node_id"])
        claim_id = mapping.get("proposition_id") or mapping["claim_id"]
        evidence_id = mapping.get("evidence_id")
        origin = mapping.get("origin_type") or source_by_claim.get(claim_id, {}).get("origin_type", "external_evidence")
        label_by_i_node[i_node_id] = label
        claim_by_label[label] = claim_id
        evidence_by_label[label] = evidence_id
        if case_centred:
            target_lines = clinical_lines if origin == "clinical_case" else external_lines
            target_lines.append(
                f"[{label}] proposition_id={claim_id}; origin={origin}; "
                f"evidence_id={evidence_id or '(none)'}; text={nodes[i_node_id].get('text', '')}"
            )
        else:
            legacy_argument_lines.append(
                f"[{label}] claim_id={claim_id}; evidence_id={evidence_id}; text={nodes[i_node_id].get('text', '')}"
            )
        source = source_by_claim.get(claim_id, {}).get("original_source") or {}
        if origin != "clinical_case":
            source_lines.append(
                f"[{label}] -> evidence_id={evidence_id}; document_id={source.get('document_id') or '(none)'}; "
                f"title={source.get('title') or '(untitled)'}; source={source.get('source') or '(unknown)'}; "
                f"url={source.get('url') or '(none)'}"
            )

    relation_lines = ["RELATIONS:"]
    for node in aif["nodes"]:
        node_type = node.get("type")
        if node_type not in {"RA", "CA"}:
            continue
        relation_node = str(node["nodeID"])
        sources = [label_by_i_node[value] for value in incoming[relation_node] if value in label_by_i_node]
        targets = [label_by_i_node[value] for value in outgoing[relation_node] if value in label_by_i_node]
        relation_name = "SUPPORTS" if node_type == "RA" else "ATTACKS"
        for source in sources:
            for target in targets:
                relation_lines.append(
                    f"[{source}] {relation_name} [{target}]"
                    f"  # {claim_by_label[source]} -> {claim_by_label[target]}"
                )
    if len(relation_lines) == 1:
        relation_lines.append("(none)")
    if not case_centred:
        return "\n\n".join(("\n".join(legacy_argument_lines), "\n".join(relation_lines),
                              "\n".join(source_lines)))
    if len(clinical_lines) == 1:
        clinical_lines.append("(none)")
    if len(external_lines) == 1:
        external_lines.append("(none)")
    if len(source_lines) == 1:
        source_lines.append("(none)")
    return "\n\n".join(("\n".join(clinical_lines), "\n".join(external_lines),
                          "\n".join(relation_lines), "\n".join(source_lines)))


def build_prediction_input(run_dir: Path, condition: Condition) -> PredictionInput:
    case_path = run_dir / "00_input.json"
    case = read_json(case_path)
    artifacts = {"case": sha256(case_path)}
    context = None
    if condition is Condition.CASE_EVIDENCE:
        evidence_path = run_dir / "03_evidence_records.json"
        context = serialize_evidence(read_json(evidence_path))
        artifacts["evidence"] = sha256(evidence_path)
    elif condition is Condition.CASE_PROPOSITIONS:
        propositions_path = run_dir / "05_propositions.json"
        context = serialize_propositions(read_json(propositions_path))
        artifacts["propositions"] = sha256(propositions_path)
    elif condition is Condition.CASE_XAIF:
        xaif_path = run_dir / "08_graph.predicted.xaif.json"
        provenance_path = run_dir / "09_provenance.json"
        context = serialize_xaif(read_json(xaif_path), read_json(provenance_path))
        artifacts.update(xaif=sha256(xaif_path), provenance=sha256(provenance_path))
    return PredictionInput(
        case_id=case["case_id"], clinical_case=case["clinical_case"], question=case["question"],
        options=case["options"], condition=condition, condition_context=context,
        input_artifacts=artifacts,
    )
