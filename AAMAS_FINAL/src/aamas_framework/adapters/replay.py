"""Read-only adapter for auditing current or historical packaged runs."""

import hashlib
import json
from pathlib import Path

from ..domain.models import TraceabilityIndex


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def traceability_from_packaged_run(run_dir: str | Path) -> TraceabilityIndex:
    run_dir = Path(run_dir)
    current_index = run_dir / "traceability.json"
    if current_index.exists():
        return TraceabilityIndex.model_validate(_read(current_index))

    # Compatibility path for historical research runs produced before the
    # canonical traceability index became part of every pipeline execution.
    case = _read(run_dir / "00_input.json")
    evidence = _read(run_dir / "03_evidence_records.json")
    segmentation = _read(run_dir / "04_segmentation.json")
    relation_document = _read(run_dir / "07_relations.json")
    provenance = _read(run_dir / "09_provenance.json")
    xaif = _read(run_dir / "08_graph.predicted.xaif.json")
    evidence_positions = {item["evidence_id"]: i for i, item in enumerate(evidence)}
    spans = {item["span_id"]: item for item in segmentation["spans"]}
    mappings = {item["claim_id"]: item for item in xaif.get("oamfTrace", {}).get("claim_mappings", [])}
    propositions = []
    for item in provenance["propositions"]:
        source = item.get("original_source") or {}
        retrieval_provenance = source.get("provenance") or []
        retrieval = retrieval_provenance[0] if retrieval_provenance else {}
        span = spans.get(item["span_id"], {})
        offsets = span.get("offsets") or {}
        position = evidence_positions.get(item.get("evidence_id"))
        propositions.append({
            "proposition_id": item["proposition_id"],
            "xaif_node_id": (mappings.get(item["proposition_id"]) or {}).get("i_node_id"),
            "span_id": item["span_id"],
            "origin_type": "external",
            "source_span": {"start_char": offsets.get("start_char"), "end_char": offsets.get("end_char")},
            "evidence_id": item.get("evidence_id"),
            "clinical_case_id": None,
            "source_artifact": {"path": "03_evidence_records.json", "json_pointer": f"/{position}" if position is not None else None},
            "passage_reference": {"artifact": "03_evidence_records.json", "field": "passage_text",
                                  "start_char": offsets.get("start_char"), "end_char": offsets.get("end_char")},
            "original_source": {key: source.get(key) for key in ("document_id", "source", "url", "raw_file")},
            "retrieval": {"agent": retrieval.get("retrieved_by"), "tool": retrieval.get("tool"),
                          "query": retrieval.get("retrieval_query")},
        })
    relation_nodes = {}
    relation_predictions = {
        (item["source_id"], item["target_id"]): item
        for item in relation_document.get("predictions", [])
    }
    # Old xAIF did not preserve relation_id -> RA/CA node mappings.
    relations = []
    for item in provenance["relations"]:
        if item.get("prediction") == "NONE" or not item.get("relation_id"):
            continue
        prediction = relation_predictions.get((item["source_id"], item["target_id"]), {})
        relations.append({
            "relation_id": item["relation_id"], "xaif_node_id": relation_nodes.get(item["relation_id"]),
            "source_proposition_id": item["source_id"], "target_proposition_id": item["target_id"],
            "source_trace_ref": f"propositions/{item['source_id']}",
            "target_trace_ref": f"propositions/{item['target_id']}",
            "relation_type": item["prediction"].lower(), "generated_by": prediction.get("backend"),
            "run_id": run_dir.name, "confidence": prediction.get("confidence"),
        })
    artifacts = []
    for name in ("00_input.json", "03_evidence_records.json", "04_segmentation.json",
                 "05_propositions.json", "07_relations.json", "08_graph.predicted.xaif.json", "09_provenance.json"):
        path = run_dir / name
        artifacts.append({"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return TraceabilityIndex(case_id=case["case_id"], run_id=run_dir.name,
                             propositions=propositions, relations=relations, artifacts=artifacts)
