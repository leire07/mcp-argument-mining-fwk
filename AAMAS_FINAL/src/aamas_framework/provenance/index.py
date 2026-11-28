from __future__ import annotations

from ..domain.models import TraceabilityIndex


def build_traceability_index(case, evidence, propositions, relations, graph, run_id):
    evidence_positions = {item.evidence_id: i for i, item in enumerate(evidence)}
    evidence_by_id = {item.evidence_id: item for item in evidence}
    proposition_entries = []
    for proposition in propositions:
        span = proposition.source_span
        common = {
            "proposition_id": proposition.proposition_id,
            "xaif_node_id": graph.proposition_node_map.get(proposition.proposition_id),
            "span_id": span.span_id,
            "origin_type": span.origin_type,
            "source_span": {"start_char": span.start_char, "end_char": span.end_char},
            "evidence_id": span.evidence_id,
            "clinical_case_id": span.clinical_case_id,
        }
        if span.origin_type in {"external", "external_evidence"}:
            item = evidence_by_id.get(span.evidence_id)
            position = evidence_positions.get(span.evidence_id)
            if item and item.passage_text[span.start_char:span.end_char] != span.text:
                raise ValueError(f"Span {span.span_id} does not match its EvidenceRecord")
            provenance = item.provenance[0] if item and item.provenance else {}
            common.update({
                "source_artifact": {
                    "path": "03_evidence_records.json",
                    "json_pointer": f"/{position}" if position is not None else None,
                },
                "passage_reference": {
                    "artifact": "03_evidence_records.json",
                    "field": "passage_text",
                    "start_char": span.start_char,
                    "end_char": span.end_char,
                } if item else None,
                "original_source": {
                    "document_id": item.document_id or None,
                    "source": item.source,
                    "url": item.url,
                    "raw_file": item.raw_file,
                } if item else None,
                "retrieval": {
                    "agent": provenance.get("retrieved_by"),
                    "tool": provenance.get("tool"),
                    "query": provenance.get("retrieval_query") or (item.retrieval_query if item else None),
                } if item else None,
            })
        else:
            if span.clinical_case_id != case.case_id:
                raise ValueError(f"Span {span.span_id} points to a different ClinicalCase")
            if case.clinical_case[span.start_char:span.end_char] != span.text:
                raise ValueError(f"Span {span.span_id} does not match its ClinicalCase")
            common.update({
                "source_artifact": {"path": "00_input.json", "json_pointer": "/clinical_case"},
                "passage_reference": {
                    "artifact": "00_input.json", "field": "clinical_case",
                    "start_char": span.start_char, "end_char": span.end_char,
                },
                "original_source": None,
                "retrieval": None,
            })
        proposition_entries.append(common)

    proposition_ids = {p.proposition_id for p in propositions}
    relation_entries = [{
        "relation_id": relation.relation_id,
        "xaif_node_id": graph.relation_node_map.get(relation.relation_id),
        "source_proposition_id": relation.source_proposition_id,
        "target_proposition_id": relation.target_proposition_id,
        "source_trace_ref": f"propositions/{relation.source_proposition_id}" if relation.source_proposition_id in proposition_ids else None,
        "target_trace_ref": f"propositions/{relation.target_proposition_id}" if relation.target_proposition_id in proposition_ids else None,
        "relation_type": relation.relation_type,
        "generated_by": relation.generated_by,
        "run_id": relation.run_id or run_id,
        "confidence": relation.confidence,
    } for relation in relations]
    missing = [r["relation_id"] for r in relation_entries if not r["source_trace_ref"] or not r["target_trace_ref"]]
    if missing:
        raise ValueError(f"Relations with unknown endpoints: {missing}")
    return TraceabilityIndex(
        case_id=case.case_id,
        run_id=run_id,
        propositions=proposition_entries,
        relations=relation_entries,
        artifacts=[],
    )

