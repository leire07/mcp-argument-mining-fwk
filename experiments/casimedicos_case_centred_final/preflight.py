"""Offline candidate-universe inventory for the case-centred final experiment."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AAMAS_FINAL" / "src"))

from aamas_framework.adapters.argument_mining.case_centred_oamf import DirectedSARIMAdapter
from aamas_framework.adapters.graph.xaif import XAIFAdapter
from aamas_framework.domain.models import ArgumentRelation, ClinicalCase, Proposition, SourceSpan


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def describe(values: list[int]) -> dict[str, float | int]:
    return {
        "minimum": min(values), "maximum": max(values),
        "mean": statistics.fmean(values), "median": statistics.median(values),
        "total": sum(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "outputs" / "casimedicos_case_centred_preflight",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    selection = read_json(ROOT / "data/external/casimedicos_arg/validation_all_eligible_v1/selection_manifest.json")
    historical = read_json(ROOT / "runs/decision_evaluation/validation55_frozen_gpt41mini_20260928/config.json")
    run_locations = historical["pipeline_run_locations"]
    rows = []
    for selected in selection["selected"]:
        case_id = selected["case_id"]
        case = read_json(ROOT / selected["case_file"])
        run = ROOT / run_locations.get(case_id, f"runs/{case_id}/validation55_frozen_20260928")
        propositions_path = run / "05_propositions.json"
        if propositions_path.exists():
            document = read_json(propositions_path)
            external = len(document.get("propositions", document if isinstance(document, list) else []))
            external_status = "frozen_reused"
        else:
            evidence_path = run / "03_evidence_records.json"
            evidence = read_json(evidence_path) if evidence_path.exists() else None
            if evidence == []:
                external = 0
                external_status = "frozen_empty_evidence"
            else:
                raise ValueError(f"No reusable external propositions for {case_id}")
        if not case.get("clinical_case"):
            raise ValueError(f"Eligible case has no clinical_case: {case_id}")

        # Clinical counts are deliberately not guessed: DSG/SPG has not processed
        # clinical_case yet. c=1 is only a mathematical lower-bound scenario for
        # a successful non-empty clinical branch, never a predicted module output.
        c, e = 1, external
        rows.append({
            "case_id": case_id,
            "external_propositions": e,
            "external_status": external_status,
            "clinical_propositions": "pending_DSG_SPG",
            "clinical_lower_bound_scenario": c,
            "formula_clinical_to_clinical": "c*(c-1)",
            "formula_clinical_to_external": f"c*{e}",
            "formula_external_to_clinical": f"{e}*c",
            "formula_external_to_external": f"{e}*({e}-1)",
            "formula_total": f"(c+{e})*(c+{e}-1)",
            "lower_bound_clinical_to_clinical": c * (c - 1),
            "lower_bound_clinical_to_external": c * e,
            "lower_bound_external_to_clinical": e * c,
            "exact_external_to_external": e * (e - 1),
            "lower_bound_total_candidates": (c + e) * (c + e - 1),
        })

    with (args.output / "candidate_inventory.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metric_fields = (
        "external_propositions", "lower_bound_clinical_to_clinical",
        "lower_bound_clinical_to_external", "lower_bound_external_to_clinical",
        "exact_external_to_external", "lower_bound_total_candidates",
    )
    summary = {
        "policy": "all_directed_non_self_v1",
        "eligible_cases": len(rows),
        "gold_used": False,
        "external_calls_made": 0,
        "clinical_counts_status": (
            "unknown until clinical_case is processed by the frozen DSG and SPG; "
            "no substitute segmenter or gold annotation was used"
        ),
        "lower_bound_definition": (
            "c=1 per non-empty eligible clinical case; this is a mathematical scenario, "
            "not a DSG/SPG prediction"
        ),
        "statistics": {
            field: describe([int(row[field]) for row in rows]) for field in metric_fields
        },
        "cases": rows,
    }
    (args.output / "candidate_inventory.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    direction_propositions = [
        Proposition(proposition_id=f"p{i}", text=f"Proposition {i}", source_span=SourceSpan(
            span_id=f"sp{i}", text=f"Proposition {i}", start_char=0,
            end_char=len(f"Proposition {i}"), origin_type="clinical_case", clinical_case_id="preflight"))
        for i in range(1, 4)
    ]
    boundary_calls = []

    def recording_runner(source, target, candidate_id):
        boundary_calls.append({"source_id": source.proposition_id, "target_id": target.proposition_id,
                               "candidate_id": candidate_id})
        return [ArgumentRelation(
            relation_id=f"rel_{candidate_id}", source_proposition_id=source.proposition_id,
            target_proposition_id=target.proposition_id, relation_type="support")]

    directed = DirectedSARIMAdapter(recording_runner)
    directed.identify(direction_propositions)
    direction_audit = dict(directed.last_audit)
    direction_audit.update({
        "actual_public_sarim_called": False,
        "internal_public_model_pairs_observed": None,
        "scope": "adapter boundary and response reconstruction with an in-memory recorder",
        "reverse_pair_present": {
            "p1_to_p2": any(x["source_id"] == "p1" and x["target_id"] == "p2" for x in boundary_calls),
            "p2_to_p1": any(x["source_id"] == "p2" and x["target_id"] == "p1" for x in boundary_calls),
        },
    })
    (args.output / "directionality_audit.json").write_text(
        json.dumps(direction_audit, ensure_ascii=False, indent=2), encoding="utf-8")

    example_case = ClinicalCase(case_id="preflight", clinical_case="Patient finding.",
                                question="Question?", options=["A", "B"])
    example_props = [
        Proposition(proposition_id="c1", text="Patient", source_span=SourceSpan(
            span_id="sc1", text="Patient", start_char=0, end_char=7,
            origin_type="clinical_case", clinical_case_id="preflight")),
        Proposition(proposition_id="c2", text="Patient finding.", source_span=SourceSpan(
            span_id="sc2", text="Patient finding.", start_char=0, end_char=16,
            origin_type="clinical_case", clinical_case_id="preflight")),
        Proposition(proposition_id="e1", text="External", source_span=SourceSpan(
            span_id="se1", text="External", start_char=0, end_char=8,
            origin_type="external_evidence", evidence_id="ev_preflight")),
        Proposition(proposition_id="e2", text="External finding.", source_span=SourceSpan(
            span_id="se2", text="External finding.", start_char=0, end_char=17,
            origin_type="external_evidence", evidence_id="ev_preflight")),
    ]
    example_relations = [
        ArgumentRelation(relation_id="cc", source_proposition_id="c1", target_proposition_id="c2", relation_type="support"),
        ArgumentRelation(relation_id="ce", source_proposition_id="c1", target_proposition_id="e1", relation_type="attack"),
        ArgumentRelation(relation_id="ec", source_proposition_id="e1", target_proposition_id="c1", relation_type="support"),
        ArgumentRelation(relation_id="ee", source_proposition_id="e1", target_proposition_id="e2", relation_type="attack"),
    ]
    graph = XAIFAdapter().build(example_case, example_props, example_relations, "preflight")
    (args.output / "integrated_xaif_example.json").write_text(
        json.dumps(graph.payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["statistics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
