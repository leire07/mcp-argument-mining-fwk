from __future__ import annotations

import hashlib
import sys
from pathlib import Path


HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))

from evaluate import C1, C2, PASS, evaluate_run, run_fault_injections  # noqa: E402


RUN = HERE.parents[3] / "runs" / "107_206" / "case_centred_final_v1"


def test_pilot_has_independent_c1_c2_metrics() -> None:
    report = evaluate_run(RUN)
    assert report["counts"] == {
        "informative_xaif_nodes": 22,
        "C1": 3,
        "C2": 19,
        "unclassified_informative_nodes": 0,
    }
    for category, expected in [(C1, 3), (C2, 19)]:
        assert report["categories"][category]["total_informative_nodes"] == expected
        for metric in report["categories"][category]["metrics"].values():
            assert metric["numerator"] == expected
            assert metric["denominator"] == expected
            assert metric["rate"] == 1.0
    endpoints = report["relation_endpoint_traceability"]
    assert endpoints["relations_total"] == 72
    assert endpoints["relations_with_both_endpoints_traceable"] == 72
    assert endpoints["semantic_correctness_assessed"] is False


def test_controlled_faults_are_detected_without_mutating_source(tmp_path: Path) -> None:
    original_hash = hashlib.sha256((RUN / "00_input.json").read_bytes()).hexdigest()
    rows = run_fault_injections(RUN, tmp_path / "faults")
    assert len(rows) == 15
    assert all(row["detected"] for row in rows)
    assert {row["fault"] for row in rows} >= {
        "C1_missing_clinical_case_id",
        "C1_wrong_clinical_case_id",
        "C2_missing_document_metadata",
        "C2_missing_retrieval_metadata",
        "C2_mismatched_passage_text",
        "C2_mismatched_retrieval_query",
        "REL_invalid_target_endpoint",
    }
    assert hashlib.sha256((RUN / "00_input.json").read_bytes()).hexdigest() == original_hash

