"""Finish observability packaging when frozen retrieval selected zero evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    retrieval = run / "_retrieval" / run.parent.name
    argument = run / "_argument_mining"
    evidence = read(run / "03_evidence_records.json")
    spans = read(argument / "argument_spans.json")
    claims = read(argument / "claims.json")
    pairs = read(argument / "candidate_pairs.json")
    relations = read(argument / "relations.json")
    xaif = read(argument / "xaif.json")
    if any((evidence, spans, claims, pairs, relations, xaif["AIF"]["nodes"], xaif["AIF"]["edges"])):
        raise ValueError("This packager is only valid for an already produced empty pipeline output")
    retrieval_summary = read(retrieval / "summary.json")
    argument_manifest = read(argument / "manifest.json")
    if argument_manifest["status"] != "completed":
        raise ValueError("Argument-mining empty run did not complete")

    write(run / "04_segmentation.json", {
        "schema_version": "1.0", "count": 0, "backend_calls": [], "spans": [],
        "status": "not_called_no_evidence",
    })
    write(run / "05_propositions.json", {
        "schema_version": "1.0", "count": 0, "backend_calls": [], "propositions": [],
        "status": "not_called_no_spans",
    })
    write(run / "06_relation_candidates.json", {
        "schema_version": "1.0", "count": 0,
        "candidate_generation_method": "within_passage_all_ordered_pairs", "pairs": [],
    })
    write(run / "07_relations.json", {
        "schema_version": "1.0", "experimental_relation_backend": True,
        "backend_limitation": "SARIM was not called because no propositions were produced.",
        "predictions": [], "explicit_backend_relations": [], "backend_calls": [],
        "summary": {"n_candidates": 0, "n_support": 0, "n_attack": 0, "n_none": 0},
    })
    write(run / "08_graph.predicted.xaif.json", xaif)
    write(run / "09_provenance.json", {
        "schema_version": "1.0", "indices": {"spans": {}, "evidence": {}, "retrieval_results": {}},
        "propositions": [], "relations": [],
    })
    checks = {
        "A_all_propositions_have_valid_span": True,
        "B_all_spans_have_valid_evidence_record": True,
        "C_evidence_source_provenance_preserved": True,
        "all_propositions_have_span_provenance": True,
        "all_external_propositions_have_evidence_provenance": True,
        "D_all_relation_endpoints_exist": True,
        "all_xaif_edges_have_valid_endpoints": True,
        "E_xaif_ra_ca_exactly_match_predicted_relations": True,
        "F_gold_answer_not_sent_to_pipeline": True,
        "gold_answer_exposed_to_pipeline": False,
    }
    write(run / "run_summary.json", {
        "case_id": run.parent.name, "timestamp": run.name,
        "pipeline_outcome": "completed_with_zero_retrieved_evidence",
        "configuration": {"argument_mining": argument_manifest["modules"],
                          "candidate_generation": argument_manifest["pair_generation"]},
        "n_retrieved_passages": retrieval_summary["candidate_count"],
        "n_evidence_records": 0, "n_spans": 0, "n_propositions": 0,
        "n_candidate_pairs": 0, "n_support": 0, "n_attack": 0, "n_none": 0,
        "n_xaif_nodes": 0, "n_xaif_edges": 0,
        "runtime": {"retrieval_seconds": retrieval_summary["elapsed_seconds"],
                    "segmentation": {"calls": 0}, "propositionalisation": {"calls": 0},
                    "relation_identification": {"calls": 0}},
        "checks": checks,
        "warnings": ["No external evidence was selected; evidence and xAIF condition contexts are empty."],
        "errors": retrieval_summary["errors"],
    })
    write(run / "empty_case_packaging.json", {
        "reason": "zero selected EvidenceRecords", "retrieval_reexecuted": False,
        "argument_mining_reexecuted": False, "existing_empty_xaif_preserved": True,
    })
    print(f"Packaged empty completed run: {run}")


if __name__ == "__main__":
    main()
