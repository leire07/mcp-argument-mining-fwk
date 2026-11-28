from __future__ import annotations


class TraceabilityValidator:
    """Deterministic structural validation; it does not assess clinical truth."""

    def validate(self, index):
        propositions = index.propositions
        external = [p for p in propositions if p.get("origin_type") in {"external", "external_evidence"}]
        clinical = [p for p in propositions if p.get("origin_type") == "clinical_case"]

        def external_traceable(p):
            original = p.get("original_source") or {}
            retrieval = p.get("retrieval") or {}
            return bool(
                p.get("xaif_node_id") is not None
                and p.get("evidence_id")
                and p.get("passage_reference")
                and original.get("source")
                and (original.get("document_id") or original.get("url"))
                and retrieval.get("agent")
                and retrieval.get("tool")
            )

        def clinical_traceable(p):
            return bool(
                p.get("xaif_node_id") is not None
                and p.get("clinical_case_id")
                and p.get("source_span")
                and (p.get("source_artifact") or {}).get("json_pointer") == "/clinical_case"
            )

        traceable_ids = {
            p["proposition_id"] for p in propositions
            if (external_traceable(p) if p.get("origin_type") in {"external", "external_evidence"} else clinical_traceable(p))
        }
        relations = index.relations
        total = len(propositions)
        return {
            "total_final_propositions": total,
            "traceable_propositions": len(traceable_ids),
            "traceability_rate": len(traceable_ids) / total if total else 1.0,
            "external_propositions": len(external),
            "external_with_evidence_record": sum(bool(p.get("evidence_id") and p.get("source_artifact")) for p in external),
            "external_with_passage": sum(bool(p.get("passage_reference")) for p in external),
            "external_with_original_source": sum(bool((p.get("original_source") or {}).get("source") and ((p.get("original_source") or {}).get("document_id") or (p.get("original_source") or {}).get("url"))) for p in external),
            "external_with_retrieval_agent": sum(bool((p.get("retrieval") or {}).get("agent") and (p.get("retrieval") or {}).get("tool")) for p in external),
            "external_with_retrieval_query": sum(bool((p.get("retrieval") or {}).get("query")) for p in external),
            "case_propositions": len(clinical),
            "case_with_source_span": sum(bool(p.get("clinical_case_id") and p.get("source_span")) for p in clinical),
            "relations_total": len(relations),
            "relations_with_traceable_source": sum(r.get("source_proposition_id") in traceable_ids for r in relations),
            "relations_with_traceable_target": sum(r.get("target_proposition_id") in traceable_ids for r in relations),
            "relations_with_both_endpoints_traceable": sum(r.get("source_proposition_id") in traceable_ids and r.get("target_proposition_id") in traceable_ids for r in relations),
        }

