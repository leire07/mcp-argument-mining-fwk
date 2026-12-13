"""Deterministic, category-wise provenance evaluation for completed runs.

The evaluator starts at the informative (``I``) nodes of the final xAIF and
follows the stored framework mappings to the proposition and its source.  It
does not call any model, retrieval service, argument-mining backend, or
Decision Agent.  C1 and C2 are evaluation categories over the same final
representation, not pipeline configurations:

* C1: propositions originating in the clinical case;
* C2: propositions originating in retrieved external evidence.

Only structural consistency and exact text reconstruction are assessed.  The
semantic correctness of Support/Attack relations is deliberately outside the
scope of this module.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


PASS = "PASS"
FAIL = "FAIL"
NOT_APPLICABLE = "NOT_APPLICABLE"
UNVERIFIABLE = "UNVERIFIABLE"

C1 = "C1"
C2 = "C2"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def norm(value: Any) -> str | None:
    return None if value is None else str(value)


def entries(document: Any, key: str) -> list[dict[str, Any]]:
    if isinstance(document, list):
        return [item for item in document if isinstance(item, dict)]
    if isinstance(document, dict):
        value = document.get(key, [])
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def by_key(items: Iterable[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for item in items:
        value = norm(item.get(key))
        if value is not None:
            result[value] = item
    return result


def category_for(origin_type: Any) -> str | None:
    if origin_type == "clinical_case":
        return C1
    if origin_type in {"external_evidence", "external"}:
        return C2
    return None


def status(ok: bool, detail: str = "", *, unavailable: bool = False) -> dict[str, Any]:
    return {
        "status": UNVERIFIABLE if unavailable else (PASS if ok else FAIL),
        "detail": detail,
    }


def aggregate(checks: Iterable[dict[str, Any]]) -> str:
    values = [item.get("status") for item in checks]
    if not values:
        return NOT_APPLICABLE
    if FAIL in values:
        return FAIL
    if UNVERIFIABLE in values:
        return UNVERIFIABLE
    if all(value == PASS for value in values):
        return PASS
    return NOT_APPLICABLE


def load_run(run_dir: Path) -> dict[str, Any]:
    required = [
        "00_input.json",
        "02_retrieval.json",
        "03_evidence_records.json",
        "04_segmentation.json",
        "05_propositions.json",
        "08_graph.predicted.xaif.json",
        "traceability.json",
    ]
    missing = [name for name in required if not (run_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required run artifacts in {run_dir}: {missing}")

    input_doc = read_json(run_dir / "00_input.json")
    retrieval_doc = read_json(run_dir / "02_retrieval.json")
    evidence_doc = read_json(run_dir / "03_evidence_records.json")
    spans_doc = read_json(run_dir / "04_segmentation.json")
    propositions_doc = read_json(run_dir / "05_propositions.json")
    graph = read_json(run_dir / "08_graph.predicted.xaif.json")
    traceability = read_json(run_dir / "traceability.json")

    nodes = (graph.get("AIF") or {}).get("nodes") or []
    informative_nodes = [node for node in nodes if node.get("type") == "I"]
    framework_trace = graph.get("frameworkTrace") or {}
    mappings = entries(framework_trace, "proposition_mappings")
    if not mappings:
        # Older packaged runs may only expose the external oamfTrace.  The
        # final case-centred runs used by this experiment have frameworkTrace.
        mappings = entries(graph.get("oamfTrace") or {}, "claim_mappings")

    return {
        "run_dir": run_dir,
        "input": input_doc,
        "retrieval": retrieval_doc,
        "evidence": entries(evidence_doc, "evidence_records"),
        "spans": entries(spans_doc, "spans"),
        "propositions": entries(propositions_doc, "propositions"),
        "graph": graph,
        "informative_nodes": informative_nodes,
        "mappings": mappings,
        "traceability": traceability,
        "trace_propositions": entries(traceability, "propositions"),
        "relations": entries(traceability, "relations"),
    }


def make_unit(data: dict[str, Any], node: dict[str, Any]) -> dict[str, Any]:
    node_id = norm(node.get("nodeID"))
    mapping = next((item for item in data["mappings"] if norm(item.get("i_node_id")) == node_id), None)
    proposition_id = norm(mapping.get("proposition_id")) if mapping else None
    proposition = next(
        (item for item in data["propositions"] if norm(item.get("proposition_id")) == proposition_id), None
    )
    trace = next(
        (item for item in data["trace_propositions"] if norm(item.get("proposition_id")) == proposition_id), None
    )
    span_id = (
        norm(mapping.get("span_id")) if mapping else None
    ) or (norm(proposition.get("source_span_id")) if proposition else None) or (norm(trace.get("span_id")) if trace else None)
    span = next((item for item in data["spans"] if norm(item.get("span_id")) == span_id), None)
    evidence_id = (
        norm(mapping.get("evidence_id")) if mapping else None
    ) or (norm(proposition.get("evidence_id")) if proposition else None) or (norm(trace.get("evidence_id")) if trace else None)
    evidence = next((item for item in data["evidence"] if norm(item.get("evidence_id")) == evidence_id), None)
    retrieval_results = data["retrieval"].get("results_before_selection") or []
    retrieval = next(
        (item for item in retrieval_results if norm(item.get("retrieval_result_id")) == evidence_id), None
    )
    origin_type = (
        mapping.get("origin_type") if mapping else None
    ) or (proposition.get("origin_type") if proposition else None) or (trace.get("origin_type") if trace else None)
    return {
        "node": node,
        "node_id": node_id,
        "mapping": mapping,
        "proposition": proposition,
        "trace": trace,
        "span": span,
        "evidence": evidence,
        "retrieval": retrieval,
        "category": category_for(origin_type),
        "origin_type": origin_type,
        "proposition_id": proposition_id,
        "span_id": span_id,
        "evidence_id": evidence_id,
    }


def check_unit(unit: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    category = unit["category"]
    mapping = unit["mapping"]
    proposition = unit["proposition"]
    trace = unit["trace"]
    span = unit["span"]
    evidence = unit["evidence"]
    retrieval = unit["retrieval"]
    node_id = unit["node_id"]
    proposition_id = unit["proposition_id"]
    span_id = unit["span_id"]
    evidence_id = unit["evidence_id"]

    if category == C1:
        presence: dict[str, dict[str, Any]] = {
            "xAIF_mapping": status(mapping is not None, "frameworkTrace mapping for I node"),
            "proposition": status(proposition is not None, "05_propositions.json entry"),
            "source_span": status(span is not None, "04_segmentation.json entry"),
            "traceability_entry": status(trace is not None, "traceability.json entry"),
            "clinical_case_identity": status(
                bool(proposition and proposition.get("clinical_case_id") == data["input"].get("case_id")),
                "proposition clinical_case_id matches 00_input.case_id",
            ),
            "case_source_reference": status(
                bool(
                    trace
                    and (trace.get("source_artifact") or {}).get("path") == "00_input.json"
                    and (trace.get("passage_reference") or {}).get("artifact") == "00_input.json"
                    and (trace.get("passage_reference") or {}).get("field") == "clinical_case"
                ),
                "traceability points to 00_input.json#/clinical_case",
            ),
        }
        integrity: dict[str, dict[str, Any]] = {
            "node_mapping_consistent": status(
                bool(mapping and proposition and trace and norm(mapping.get("proposition_id")) == norm(proposition.get("proposition_id")) == norm(trace.get("proposition_id")) and norm(mapping.get("i_node_id")) == node_id == norm(trace.get("xaif_node_id"))),
                "I node, mapping, proposition and traceability identifiers agree",
            ),
            "span_mapping_consistent": status(
                bool(mapping and proposition and trace and span and norm(mapping.get("span_id")) == norm(proposition.get("source_span_id")) == norm(trace.get("span_id")) == norm(span.get("span_id"))),
                "span identifiers agree across artifacts",
            ),
            "origin_consistent": status(
                bool(
                    proposition
                    and span
                    and trace
                    and proposition.get("origin_type") == "clinical_case"
                    and span.get("origin_type") == "clinical_case"
                    and trace.get("origin_type") == "clinical_case"
                    and not proposition.get("evidence_id")
                    and not trace.get("evidence_id")
                ),
                "all records identify a clinical-case origin and no external EvidenceRecord",
            ),
            "clinical_case_id_consistent": status(
                bool(
                    proposition
                    and span
                    and trace
                    and proposition.get("clinical_case_id") == data["input"].get("case_id")
                    and span.get("clinical_case_id") == data["input"].get("case_id")
                    and trace.get("clinical_case_id") == data["input"].get("case_id")
                ),
                "clinical_case_id agrees across proposition, span and trace",
            ),
        }
        text = _clinical_text_checks(unit, data)
    elif category == C2:
        presence = {
            "xAIF_mapping": status(mapping is not None, "frameworkTrace mapping for I node"),
            "proposition": status(proposition is not None, "05_propositions.json entry"),
            "source_span": status(span is not None, "04_segmentation.json entry"),
            "traceability_entry": status(trace is not None, "traceability.json entry"),
            "evidence_record": status(evidence is not None, "03_evidence_records.json entry"),
            "retrieval_result": status(retrieval is not None, "02_retrieval.json selected result"),
            "document_metadata": status(
                bool(evidence and evidence.get("source") and (evidence.get("document_id") or evidence.get("url"))),
                "EvidenceRecord has source and document_id/url",
            ),
            "retrieval_metadata": status(
                bool(
                    evidence
                    and evidence.get("provenance")
                    and isinstance(evidence["provenance"], list)
                    and evidence["provenance"][0].get("retrieved_by")
                    and evidence["provenance"][0].get("tool")
                    and (evidence["provenance"][0].get("retrieval_query") or evidence.get("retrieval_query"))
                ),
                "EvidenceRecord contains retrieval agent, tool and query",
            ),
            "external_source_reference": status(
                bool(
                    trace
                    and (trace.get("source_artifact") or {}).get("path") == "03_evidence_records.json"
                    and (trace.get("passage_reference") or {}).get("artifact") == "03_evidence_records.json"
                    and (trace.get("passage_reference") or {}).get("field") == "passage_text"
                ),
                "traceability points to the EvidenceRecord passage",
            ),
        }
        integrity = {
            "node_mapping_consistent": status(
                bool(mapping and proposition and trace and norm(mapping.get("proposition_id")) == norm(proposition.get("proposition_id")) == norm(trace.get("proposition_id")) and norm(mapping.get("i_node_id")) == node_id == norm(trace.get("xaif_node_id"))),
                "I node, mapping, proposition and traceability identifiers agree",
            ),
            "span_mapping_consistent": status(
                bool(mapping and proposition and trace and span and norm(mapping.get("span_id")) == norm(proposition.get("source_span_id")) == norm(trace.get("span_id")) == norm(span.get("span_id"))),
                "span identifiers agree across artifacts",
            ),
            "evidence_mapping_consistent": status(
                bool(mapping and proposition and trace and span and evidence and retrieval and norm(mapping.get("evidence_id")) == norm(proposition.get("evidence_id")) == norm(span.get("evidence_id")) == norm(trace.get("evidence_id")) == norm(evidence.get("evidence_id")) == norm(retrieval.get("retrieval_result_id"))),
                "EvidenceRecord and retrieval result identifiers agree",
            ),
            "origin_consistent": status(
                bool(proposition and span and trace and proposition.get("origin_type") in {"external_evidence", "external"} and span.get("origin_type") in {"external_evidence", "external"} and trace.get("origin_type") in {"external_evidence", "external"}),
                "all records identify an external-evidence origin",
            ),
            "document_consistent": status(
                bool(evidence and retrieval and evidence.get("document_id") == retrieval.get("document_id") and evidence.get("source") == retrieval.get("source")),
                "selected retrieval result and EvidenceRecord identify the same source",
            ),
            "retrieval_metadata_consistent": status(
                _retrieval_metadata_consistent(evidence, retrieval, trace),
                "retrieval agent, tool and query agree with stored metadata",
            ),
        }
        text = _external_text_checks(unit)
    else:
        return {
            "category": None,
            "presence": {},
            "integrity": {},
            "textual_reconstruction": {},
            "aggregates": {"completeness": NOT_APPLICABLE, "integrity": NOT_APPLICABLE, "textual_reconstruction": NOT_APPLICABLE, "complete_traceability": NOT_APPLICABLE},
        }

    return {
        "category": category,
        "presence": presence,
        "integrity": integrity,
        "textual_reconstruction": text,
        "aggregates": {
            "completeness": aggregate(presence.values()),
            "integrity": aggregate(integrity.values()),
            "textual_reconstruction": aggregate(text.values()),
            # A reformulated proposition may differ textually from its source
            # span while retaining a valid structural provenance path.  The
            # optional proposition-text check is reported under textual
            # reconstruction, but is not allowed to turn that structural path
            # into a semantic-fidelity test.
            "complete_traceability": aggregate([
                *presence.values(),
                *integrity.values(),
                *[value for key, value in text.items() if not key.startswith("proposition_text_")],
            ]),
        },
    }


def _clinical_text_checks(unit: dict[str, Any], data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    span = unit["span"]
    proposition = unit["proposition"]
    trace = unit["trace"]
    source = data["input"].get("clinical_case")
    if not isinstance(source, str):
        return {"clinical_case_slice_exact": status(False, "00_input.clinical_case is unavailable", unavailable=True)}
    if not span:
        return {"clinical_case_slice_exact": status(False, "clinical span is unavailable")}
    offsets = span.get("offsets") or {}
    start, end = offsets.get("start_char"), offsets.get("end_char")
    span_text = span.get("text")
    trace_offsets = (trace or {}).get("source_span") or {}
    return {
        "clinical_case_slice_exact": status(
            isinstance(start, int) and isinstance(end, int) and 0 <= start <= end <= len(source) and source[start:end] == span_text,
            "04_segmentation offsets reproduce span.text from 00_input.clinical_case",
        ),
        "trace_offsets_consistent": status(
            isinstance(start, int) and isinstance(end, int) and trace_offsets.get("start_char") == start and trace_offsets.get("end_char") == end,
            "traceability source_span offsets agree with segmentation",
        ),
        "proposition_text_exact_when_extractive": (
            status(True, "proposition text equals the stored source span")
            if proposition is not None and proposition.get("text") == span_text
            else status(False, "proposition may be reformulated; semantic equivalence is not deterministically verifiable", unavailable=True)
        ),
    }


def _external_text_checks(unit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    span = unit["span"]
    evidence = unit["evidence"]
    proposition = unit["proposition"]
    trace = unit["trace"]
    if not span or not evidence:
        return {"passage_slice_exact": status(False, "external span or EvidenceRecord is unavailable")}
    passage = evidence.get("passage_text")
    offsets = span.get("offsets") or {}
    start, end = offsets.get("start_char"), offsets.get("end_char")
    span_text = span.get("text")
    trace_offsets = (trace or {}).get("source_span") or {}
    passage_ref = (trace or {}).get("passage_reference") or {}
    return {
        "passage_slice_exact": status(
            isinstance(passage, str) and isinstance(start, int) and isinstance(end, int) and 0 <= start <= end <= len(passage) and passage[start:end] == span_text,
            "04_segmentation offsets reproduce span.text from EvidenceRecord.passage_text",
        ),
        "trace_offsets_consistent": status(
            isinstance(start, int) and isinstance(end, int) and trace_offsets.get("start_char") == start and trace_offsets.get("end_char") == end and passage_ref.get("start_char") == start and passage_ref.get("end_char") == end,
            "traceability and passage-reference offsets agree with segmentation",
        ),
        "proposition_text_exact_when_extractive": (
            status(True, "proposition text equals the stored source span")
            if proposition is not None and proposition.get("text") == span_text
            else status(False, "proposition may be reformulated; semantic equivalence is not deterministically verifiable", unavailable=True)
        ),
    }


def _retrieval_metadata_consistent(evidence: dict[str, Any] | None, retrieval: dict[str, Any] | None, trace: dict[str, Any] | None) -> bool:
    if not evidence or not retrieval or not trace:
        return False
    provenance = evidence.get("provenance") or []
    first = provenance[0] if provenance else {}
    trace_retrieval = trace.get("retrieval") or {}
    query = first.get("retrieval_query") or evidence.get("retrieval_query")
    return (
        first.get("retrieved_by") == retrieval.get("agent") == trace_retrieval.get("agent")
        and first.get("tool") == retrieval.get("tool") == trace_retrieval.get("tool")
        and query == retrieval.get("query") == trace_retrieval.get("query")
    )


def _metric_record(results: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    selected = [item for item in results if item.get("category") in {C1, C2}]
    counts = Counter(item.get("aggregates", {}).get(metric) for item in selected)
    denominator = len(selected)
    numerator = counts.get(PASS, 0)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
        "status_counts": {key: counts.get(key, 0) for key in [PASS, FAIL, UNVERIFIABLE, NOT_APPLICABLE]},
    }


def relation_endpoint_report(data: dict[str, Any], result_by_prop: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for relation in data["relations"]:
        source_id = norm(relation.get("source_proposition_id"))
        target_id = norm(relation.get("target_proposition_id"))
        source = result_by_prop.get(source_id)
        target = result_by_prop.get(target_id)
        source_ok = bool(source and source.get("aggregates", {}).get("complete_traceability") == PASS)
        target_ok = bool(target and target.get("aggregates", {}).get("complete_traceability") == PASS)
        rows.append({
            "relation_id": relation.get("relation_id"),
            "source_proposition_id": source_id,
            "target_proposition_id": target_id,
            "source_category": source.get("category") if source else None,
            "target_category": target.get("category") if target else None,
            "source_traceable": source_ok,
            "target_traceable": target_ok,
            "both_endpoints_traceable": source_ok and target_ok,
            "relation_type": relation.get("relation_type"),
        })
    return {
        "semantic_correctness_assessed": data["traceability"].get("semantic_correctness_assessed"),
        "relations_total": len(rows),
        "relations_with_traceable_source": sum(row["source_traceable"] for row in rows),
        "relations_with_traceable_target": sum(row["target_traceable"] for row in rows),
        "relations_with_both_endpoints_traceable": sum(row["both_endpoints_traceable"] for row in rows),
        "endpoint_category_pairs": dict(Counter(f"{row['source_category']}->{row['target_category']}" for row in rows)),
        "relations": rows,
    }


def evaluate_run(run_dir: Path) -> dict[str, Any]:
    data = load_run(run_dir)
    units = []
    results = []
    for node in data["informative_nodes"]:
        unit = make_unit(data, node)
        result = check_unit(unit, data)
        result.update({
            "xAIF_node_id": unit["node_id"],
            "proposition_id": unit["proposition_id"],
            "span_id": unit["span_id"],
            "evidence_id": unit["evidence_id"],
            "origin_type": unit["origin_type"],
        })
        units.append(unit)
        results.append(result)

    result_by_prop = {item["proposition_id"]: item for item in results if item.get("proposition_id")}
    categories = {}
    for category in [C1, C2]:
        category_results = [item for item in results if item.get("category") == category]
        categories[category] = {
            "total_informative_nodes": len(category_results),
            "metrics": {
                "completeness": _metric_record(category_results, "completeness"),
                "integrity": _metric_record(category_results, "integrity"),
                "textual_reconstruction": _metric_record(category_results, "textual_reconstruction"),
                "complete_traceability": _metric_record(category_results, "complete_traceability"),
            },
            "status_counts": {
                metric: dict(Counter(item.get("aggregates", {}).get(metric) for item in category_results))
                for metric in ["completeness", "integrity", "textual_reconstruction", "complete_traceability"]
            },
        }

    unknown = [item for item in results if item.get("category") not in {C1, C2}]
    return {
        "schema_version": "1.0",
        "run": {"path": run_dir.as_posix(), "case_id": data["input"].get("case_id")},
        "scope": {
            "starting_artifact": "08_graph.predicted.xaif.json:AIF.nodes[type=I]",
            "categories": {
                C1: "Internal evidence traceability: clinical_case propositions",
                C2: "External evidence traceability: retrieved external propositions",
            },
            "no_combined_configuration": True,
            "semantic_relation_correctness_assessed": False,
        },
        "counts": {
            "informative_xaif_nodes": len(results),
            "C1": categories[C1]["total_informative_nodes"],
            "C2": categories[C2]["total_informative_nodes"],
            "unclassified_informative_nodes": len(unknown),
        },
        "categories": categories,
        "units": results,
        "relation_endpoint_traceability": relation_endpoint_report(data, result_by_prop),
    }


def _first_category_prop(run_dir: Path, category: str) -> tuple[str, str, str | None]:
    data = load_run(run_dir)
    for node in data["informative_nodes"]:
        unit = make_unit(data, node)
        if unit["category"] == category:
            return unit["proposition_id"], unit["span_id"], unit["evidence_id"]
    raise ValueError(f"No {category} unit found in {run_dir}")


def _rewrite(path: Path, value: Any) -> None:
    write_json(path, value)


def inject_fault(source: Path, destination: Path, name: str) -> dict[str, Any]:
    shutil.copytree(source, destination)
    data = load_run(destination)
    c1_prop, c1_span, _ = _first_category_prop(destination, C1)
    c2_prop, c2_span, c2_evidence = _first_category_prop(destination, C2)

    if name == "C1_missing_source_artifact":
        doc = read_json(destination / "traceability.json")
        row = next(item for item in doc["propositions"] if norm(item.get("proposition_id")) == c1_prop)
        row["source_artifact"] = None
        _rewrite(destination / "traceability.json", doc)
        target = c1_prop
    elif name == "C1_invalid_span_id":
        doc = read_json(destination / "05_propositions.json")
        row = next(item for item in doc["propositions"] if norm(item.get("proposition_id")) == c1_prop)
        row["source_span_id"] = "span_does_not_exist"
        _rewrite(destination / "05_propositions.json", doc)
        target = c1_prop
    elif name == "C1_valid_wrong_span_id":
        doc = read_json(destination / "05_propositions.json")
        clinical = [item for item in doc["propositions"] if item.get("origin_type") == "clinical_case"]
        row = next(item for item in clinical if norm(item.get("proposition_id")) == c1_prop)
        alternate = next(item for item in clinical if norm(item.get("proposition_id")) != c1_prop)
        row["source_span_id"] = alternate["source_span_id"]
        _rewrite(destination / "05_propositions.json", doc)
        target = c1_prop
    elif name == "C1_shifted_offsets":
        doc = read_json(destination / "04_segmentation.json")
        row = next(item for item in doc["spans"] if norm(item.get("span_id")) == c1_span)
        row["offsets"]["start_char"] += 1
        _rewrite(destination / "04_segmentation.json", doc)
        target = c1_prop
    elif name == "C1_missing_clinical_case_id":
        doc = read_json(destination / "traceability.json")
        row = next(item for item in doc["propositions"] if norm(item.get("proposition_id")) == c1_prop)
        row["clinical_case_id"] = None
        _rewrite(destination / "traceability.json", doc)
        target = c1_prop
    elif name == "C1_wrong_clinical_case_id":
        doc = read_json(destination / "05_propositions.json")
        row = next(item for item in doc["propositions"] if norm(item.get("proposition_id")) == c1_prop)
        row["clinical_case_id"] = "case_does_not_match"
        _rewrite(destination / "05_propositions.json", doc)
        target = c1_prop
    elif name == "C2_missing_evidence_id":
        doc = read_json(destination / "05_propositions.json")
        row = next(item for item in doc["propositions"] if norm(item.get("proposition_id")) == c2_prop)
        row["evidence_id"] = None
        _rewrite(destination / "05_propositions.json", doc)
        target = c2_prop
    elif name == "C2_invalid_evidence_id":
        doc = read_json(destination / "05_propositions.json")
        row = next(item for item in doc["propositions"] if norm(item.get("proposition_id")) == c2_prop)
        row["evidence_id"] = "evidence_does_not_exist"
        _rewrite(destination / "05_propositions.json", doc)
        target = c2_prop
    elif name == "C2_valid_wrong_evidence_id":
        doc = read_json(destination / "05_propositions.json")
        external = [item for item in doc["propositions"] if item.get("origin_type") in {"external_evidence", "external"}]
        row = next(item for item in external if norm(item.get("proposition_id")) == c2_prop)
        alternate = next(item for item in external if item.get("evidence_id") != row.get("evidence_id"))
        row["evidence_id"] = alternate["evidence_id"]
        _rewrite(destination / "05_propositions.json", doc)
        target = c2_prop
    elif name == "C2_shifted_offsets":
        doc = read_json(destination / "04_segmentation.json")
        row = next(item for item in doc["spans"] if norm(item.get("span_id")) == c2_span)
        row["offsets"]["start_char"] += 1
        _rewrite(destination / "04_segmentation.json", doc)
        target = c2_prop
    elif name == "C2_missing_document_metadata":
        doc = read_json(destination / "03_evidence_records.json")
        row = next(item for item in doc if norm(item.get("evidence_id")) == c2_evidence)
        row["document_id"] = None
        row["source"] = None
        _rewrite(destination / "03_evidence_records.json", doc)
        target = c2_prop
    elif name == "C2_missing_retrieval_metadata":
        doc = read_json(destination / "03_evidence_records.json")
        row = next(item for item in doc if norm(item.get("evidence_id")) == c2_evidence)
        row["provenance"] = []
        row["retrieval_query"] = None
        _rewrite(destination / "03_evidence_records.json", doc)
        target = c2_prop
    elif name == "C2_mismatched_passage_text":
        doc = read_json(destination / "03_evidence_records.json")
        row = next(item for item in doc if norm(item.get("evidence_id")) == c2_evidence)
        passage = row.get("passage_text") or ""
        row["passage_text"] = ("X" if not passage or passage[0] != "X" else "Y") + passage[1:]
        _rewrite(destination / "03_evidence_records.json", doc)
        target = c2_prop
    elif name == "C2_mismatched_retrieval_query":
        doc = read_json(destination / "02_retrieval.json")
        row = next(item for item in doc.get("results_before_selection", []) if norm(item.get("retrieval_result_id")) == c2_evidence)
        row["query"] = "deliberately mismatched query"
        _rewrite(destination / "02_retrieval.json", doc)
        target = c2_prop
    elif name == "REL_invalid_target_endpoint":
        doc = read_json(destination / "traceability.json")
        row = doc["relations"][0]
        relation_id = row.get("relation_id")
        row["target_proposition_id"] = "proposition_endpoint_does_not_exist"
        _rewrite(destination / "traceability.json", doc)
        return {"kind": "relation", "fault": name, "target_relation_id": relation_id}
    else:
        raise ValueError(f"Unknown fault injection: {name}")
    return {"kind": "unit", "fault": name, "target_proposition_id": target, "target_span_id": c1_span if target == c1_prop else c2_span, "target_evidence_id": c2_evidence if target == c2_prop else None}


FAULTS = [
    "C1_missing_source_artifact",
    "C1_invalid_span_id",
    "C1_valid_wrong_span_id",
    "C1_shifted_offsets",
    "C1_missing_clinical_case_id",
    "C1_wrong_clinical_case_id",
    "C2_missing_evidence_id",
    "C2_invalid_evidence_id",
    "C2_valid_wrong_evidence_id",
    "C2_shifted_offsets",
    "C2_missing_document_metadata",
    "C2_missing_retrieval_metadata",
    "C2_mismatched_passage_text",
    "C2_mismatched_retrieval_query",
    "REL_invalid_target_endpoint",
]


def run_fault_injections(run_dir: Path, output_dir: Path) -> list[dict[str, Any]]:
    baseline = evaluate_run(run_dir)
    baseline_by_prop = {item.get("proposition_id"): item for item in baseline["units"]}
    fault_root = output_dir / "faults"
    if fault_root.exists():
        shutil.rmtree(fault_root)
    rows = []
    for fault in FAULTS:
        destination = fault_root / fault
        target = inject_fault(run_dir, destination, fault)
        evaluation = evaluate_run(destination)
        if target.get("kind") == "relation":
            baseline_endpoints = baseline["relation_endpoint_traceability"]
            fault_endpoints = evaluation["relation_endpoint_traceability"]
            detected = fault_endpoints["relations_with_both_endpoints_traceable"] < baseline_endpoints["relations_with_both_endpoints_traceable"]
            rows.append({
                **target,
                "detected": detected,
                "baseline_status": {
                    "relations_total": baseline_endpoints["relations_total"],
                    "relations_with_both_endpoints_traceable": baseline_endpoints["relations_with_both_endpoints_traceable"],
                },
                "fault_status": {
                    "relations_total": fault_endpoints["relations_total"],
                    "relations_with_both_endpoints_traceable": fault_endpoints["relations_with_both_endpoints_traceable"],
                },
            })
        else:
            affected = next(item for item in evaluation["units"] if item.get("proposition_id") == target["target_proposition_id"])
            baseline_unit = baseline_by_prop[target["target_proposition_id"]]
            detected = affected["aggregates"]["complete_traceability"] != PASS and baseline_unit["aggregates"]["complete_traceability"] == PASS
            rows.append({**target, "detected": detected, "baseline_status": baseline_unit["aggregates"], "fault_status": affected["aggregates"]})
    return rows


def render_markdown(report: dict[str, Any], fault_rows: list[dict[str, Any]] | None = None) -> str:
    lines = [
        "# Provenance evaluation",
        "",
        f"Case: `{report['run']['case_id']}`  ",
        f"Starting point: `{report['scope']['starting_artifact']}`  ",
        "",
        "C1 and C2 are operational provenance categories over the same final xAIF. No C1+C2 configuration or new relation is generated.",
        "",
        "## Metrics",
        "",
        "| Category | Metric | Numerator | Denominator | Rate |",
        "|---|---|---:|---:|---:|",
    ]
    for category in [C1, C2]:
        for metric, value in report["categories"][category]["metrics"].items():
            rate = "—" if value["rate"] is None else f"{value['rate']:.4f}"
            lines.append(f"| {category} | {metric} | {value['numerator']} | {value['denominator']} | {rate} |")
    endpoint = report["relation_endpoint_traceability"]
    lines.extend([
        "",
        "## Relation endpoints",
        "",
        f"{endpoint['relations_with_both_endpoints_traceable']}/{endpoint['relations_total']} relations have both endpoints structurally traceable. Semantic correctness assessed: `{endpoint['semantic_correctness_assessed']}`.",
    ])
    if fault_rows is not None:
        lines.extend(["", "## Controlled fault injection", "", "| Fault | Target | Detected |", "|---|---|---|"])
        for row in fault_rows:
            target = row.get("target_proposition_id") or f"relation:{row.get('target_relation_id')}"
            lines.append(f"| {row['fault']} | `{target}` | {'PASS' if row['detected'] else 'FAIL'} |")
    lines.extend(["", "## Metric definitions", "", "- **Completeness:** every required provenance object/reference for the category is present.", "- **Integrity:** identifiers and category metadata agree across xAIF, mappings, propositions, spans, traceability, and retrieval artifacts.", "- **Textual reconstruction:** stored offsets reproduce the exact source span from the clinical case or EvidenceRecord passage; this does not evaluate semantic truth.", "- **Complete traceability:** all structural checks above pass for the unit. `UNVERIFIABLE` remains in the denominator.", "- Proposition/span text equality is reported separately as `proposition_text_exact_when_extractive`; an unverified reformulation does not become a semantic correctness test or invalidate the structural route by itself."])
    return "\n".join(lines) + "\n"


def evaluate_and_write(run_dir: Path, output_dir: Path, with_faults: bool = True) -> dict[str, Any]:
    report = evaluate_run(run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "evaluation.json", report)
    fault_rows = run_fault_injections(run_dir, output_dir) if with_faults else None
    if fault_rows is not None:
        write_json(output_dir / "fault_injection.json", {"schema_version": "1.0", "results": fault_rows})
    (output_dir / "evaluation.md").write_text(render_markdown(report, fault_rows), encoding="utf-8")
    return {"evaluation": report, "fault_injection": fault_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed run directory")
    parser.add_argument("--output", type=Path, required=True, help="Separate output directory")
    parser.add_argument("--no-faults", action="store_true", help="Skip controlled fault injection")
    args = parser.parse_args()
    result = evaluate_and_write(args.run, args.output, with_faults=not args.no_faults)
    print(json.dumps({
        "run": result["evaluation"]["run"],
        "counts": result["evaluation"]["counts"],
        "categories": result["evaluation"]["categories"],
        "relation_endpoint_traceability": {
            key: value for key, value in result["evaluation"]["relation_endpoint_traceability"].items()
            if key != "relations"
        },
        "faults_detected": None if result["fault_injection"] is None else all(row["detected"] for row in result["fault_injection"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
