"""Package one completed retrieval + argument-mining run as an observable E2E run.

This module does not perform inference.  It preserves the exact outputs of the
existing Coordinator/MCP and MAS argument-mining pipelines, adds stable
cross-stage references, and validates their provenance graph.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def seconds_between(start: str, end: str) -> float:
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def stage_runtime(module_runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not module_runs:
        return {"wall_seconds": 0.0, "sum_request_seconds": 0.0, "calls": 0}
    starts = [datetime.fromisoformat(item["started_at"]) for item in module_runs]
    ends = [datetime.fromisoformat(item["completed_at"]) for item in module_runs]
    return {
        "wall_seconds": round((max(ends) - min(starts)).total_seconds(), 6),
        "sum_request_seconds": round(sum(seconds_between(x["started_at"], x["completed_at"]) for x in module_runs), 6),
        "calls": len(module_runs),
    }


def source_constants(source: Path) -> tuple[str, str]:
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    values: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"COORDINATOR", "SPECIALIST"}:
                values[node.targets[0].id] = ast.literal_eval(node.value)
    return values["COORDINATOR"], values["SPECIALIST"]


def extract_gold_answer(dataset: Path, case_id: str) -> dict[str, Any]:
    with dataset.open(encoding="utf-8-sig", newline="") as handle:
        row = next((item for item in csv.DictReader(handle) if item["id"] == case_id), None)
    if row is None:
        raise ValueError(f"Case {case_id} not found in {dataset}")
    paragraphs = ast.literal_eval(row["text"])
    matches = [part[2] for part in paragraphs if len(part) >= 3 and part[0:2] == ["CORRECT", "ANSWER:"]]
    if len(matches) != 1:
        raise ValueError(f"Expected one gold answer marker for {case_id}; found {len(matches)}")
    return {
        "case_id": case_id,
        "correct_answer": matches[0],
        "source": dataset.as_posix(),
        "usage": "future_evaluation_only",
        "exposed_to_pipeline": False,
    }


def retrieval_results(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for item in candidates:
        provenance = item.get("provenance") or []
        first = provenance[0] if provenance else {}
        results.append({
            "retrieval_result_id": item["evidence_id"],
            "agent": first.get("retrieved_by"),
            "tool": first.get("tool"),
            "query": item.get("retrieval_query"),
            "source": item.get("source"),
            "title": item.get("title"),
            "passage": item.get("passage_text"),
            "document_id": item.get("document_id"),
            "url": item.get("url"),
            "pmid": item.get("pmid"),
            "rank": item.get("source_rank"),
            "score": next((a.get("relevance_score") for a in item.get("assessments", [])), None),
            "raw_source_file": item.get("raw_file"),
            "raw_metadata": item,
        })
    return results


def relation_raw_ref(group_id: str) -> str:
    return f"_argument_mining/relation_identification/relation_identification/raw/{group_id}.json"


def package(case_path: Path, retrieval_run: Path, argument_run: Path, output: Path, gold_dataset: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    case = read_json(case_path)
    safe_input = {key: case[key] for key in ("case_id", "clinical_case", "question", "options")}
    case_id = safe_input["case_id"]
    write_json(output / "00_input.json", safe_input)
    write_json(output / "gold_answer.private.json", extract_gold_answer(gold_dataset, case_id))

    plan = read_json(retrieval_run / "plan.json")
    retrieval_config = read_json(retrieval_run / "config.json")
    coordinator_template, specialist_template = source_constants(Path("clinical_retrieval/agents.py"))
    specialist_base = specialist_template.format(
        role="{role}",
        search_budget=retrieval_config["max_search_calls"],
        fetch_budget=retrieval_config["max_fetch_calls"],
        result_limit=retrieval_config["results_per_search"],
    )
    coordinator = {
        "case_id": case_id,
        "input_fields_received": list(safe_input),
        "gold_fields_received": [],
        "coordinator_instruction_template": coordinator_template,
        "decision": plan,
        "selected_agents": [task["agent"] for task in plan["tasks"]],
        "agent_dispatches": [
            {
                "agent": task["agent"],
                "objective": task["objective"],
                "queries": task["queries"],
                "instruction": specialist_base.replace(
                    "{role}", "GuidelineAgent" if task["agent"] == "guideline_agent" else "LiteratureAgent"
                ) + "\nCaso y pregunta:\n{case_input}\nTarea del coordinador:\n{active_task}\n",
                "active_task": task,
                "case_input_reference": "00_input.json",
            }
            for task in plan["tasks"]
        ],
    }
    write_json(output / "01_coordinator.json", coordinator)

    tool_events = read_jsonl(retrieval_run / "tools.jsonl")
    candidates = read_json(retrieval_run / "candidates.json")
    retrieval_summary = read_json(retrieval_run / "summary.json")
    retrieval = {
        "schema_version": "1.0",
        "case_id": case_id,
        "source_run": str(retrieval_run.as_posix()),
        "tool_events_raw": tool_events,
        "results_before_selection": retrieval_results(candidates),
        "result_count": len(candidates),
        "selection_rule": retrieval_summary.get("ranking"),
    }
    write_json(output / "02_retrieval.json", retrieval)

    evidence = read_json(retrieval_run / "evidence.json")
    write_json(output / "03_evidence_records.json", evidence)
    evidence_by_id = {item["evidence_id"]: item for item in evidence}
    retrieval_by_id = {item["retrieval_result_id"]: item for item in retrieval["results_before_selection"]}

    spans = read_json(argument_run / "argument_spans.json")
    segmentation_runs = read_json(argument_run / "segmentation/module_runs.json")
    segmentation_by_evidence = {run["input_sha256"]: run for run in segmentation_runs}
    segmentation_items = []
    for span in spans:
        run = span.get("generated_by")
        segmentation_items.append({
            "span_id": span["span_id"],
            "text": span["source_span"]["text"],
            "evidence_id": span["evidence_id"],
            "source_origin": {
                "evidence_record": "03_evidence_records.json",
                "retrieval_result_id": span["evidence_id"],
            },
            "backend": run,
            "offsets": {"start_char": span["source_span"]["start_char"], "end_char": span["source_span"]["end_char"]},
            "l_node_id": span["l_node_id"],
            "raw_backend_input": f"_argument_mining/segmentation/segmentation/inputs/{span['evidence_id']}.json",
            "raw_backend_output": f"_argument_mining/segmentation/segmentation/raw/{span['evidence_id']}.json",
        })
    write_json(output / "04_segmentation.json", {
        "schema_version": "1.0", "count": len(spans), "backend_calls": segmentation_runs,
        "spans": segmentation_items,
    })

    claims = read_json(argument_run / "claims.json")
    proposition_runs = read_json(argument_run / "propositionalisation/module_runs.json")
    propositions = []
    for claim in claims:
        propositions.append({
            "proposition_id": claim["claim_id"],
            "text": claim["proposition_text"],
            "type": None,
            "source_span_id": claim["span_id"],
            "evidence_id": claim["evidence_id"],
            "l_node_id": claim["l_node_id"],
            "i_node_id": claim["i_node_id"],
            "provenance": claim["source"],
            "backend": claim.get("generated_by"),
            "confidence": claim.get("confidence"),
            "quality_flags": claim.get("quality_flags", []),
            "raw_backend_input": f"_argument_mining/propositionalisation/propositionalisation/inputs/{claim['evidence_id']}.json",
            "raw_backend_output": f"_argument_mining/propositionalisation/propositionalisation/raw/{claim['evidence_id']}.json",
        })
    write_json(output / "05_propositions.json", {
        "schema_version": "1.0", "count": len(claims), "backend_calls": proposition_runs,
        "propositions": propositions,
    })

    claims_by_id = {claim["claim_id"]: claim for claim in claims}
    pairs = read_json(argument_run / "candidate_pairs.json")
    group_evidence: dict[str, str] = {}
    candidate_items = []
    for pair in pairs:
        source = claims_by_id[pair["source_claim_id"]]
        target = claims_by_id[pair["target_claim_id"]]
        group_evidence[pair["group_id"]] = source["evidence_id"]
        candidate_items.append({
            "source_proposition_id": source["claim_id"],
            "target_proposition_id": target["claim_id"],
            "source_text": source["proposition_text"],
            "target_text": target["proposition_text"],
            "candidate_generation_method": "within_passage_all_ordered_pairs",
            "group_id": pair["group_id"],
            "evidence_id": source["evidence_id"],
            "backend_input": f"_argument_mining/relation_identification/relation_identification/inputs/{pair['group_id']}.json",
        })
    write_json(output / "06_relation_candidates.json", {
        "schema_version": "1.0", "count": len(candidate_items),
        "candidate_generation_method": "within_passage_all_ordered_pairs",
        "pairs": candidate_items,
    })

    raw_relations = read_json(argument_run / "relations.json")
    relation_runs = read_json(argument_run / "relation_identification/module_runs.json")
    explicit_by_pair = {(r["source_claim_id"], r["target_claim_id"]): r for r in raw_relations}
    prediction_items = []
    for candidate in candidate_items:
        key = (candidate["source_proposition_id"], candidate["target_proposition_id"])
        explicit = explicit_by_pair.get(key)
        prediction_items.append({
            "source_id": key[0],
            "target_id": key[1],
            "prediction": explicit["relation"].upper() if explicit else "NONE",
            "confidence": explicit.get("confidence") if explicit else None,
            "backend": explicit.get("generated_by") if explicit else {
                "module_id": "SARIM", "experimental": True,
            },
            "raw_output": relation_raw_ref(candidate["group_id"]),
            "relation_id": explicit.get("relation_id") if explicit else None,
            "prediction_record": explicit,
            "none_semantics": None if explicit else "no explicit relation edge returned for this ordered candidate",
        })
    prediction_counts = Counter(item["prediction"] for item in prediction_items)
    relations_document = {
        "schema_version": "1.0",
        "experimental_relation_backend": True,
        "backend_limitation": "SARIM is a provisional oAMF baseline and is not considered reliable for clinical Attack identification.",
        "predictions": prediction_items,
        "explicit_backend_relations": raw_relations,
        "backend_calls": relation_runs,
        "summary": {
            "n_candidates": len(candidate_items),
            "n_support": prediction_counts["SUPPORT"],
            "n_attack": prediction_counts["ATTACK"],
            "n_none": prediction_counts["NONE"],
        },
    }
    write_json(output / "07_relations.json", relations_document)

    xaif = read_json(argument_run / "xaif.json")
    write_json(output / "08_graph.predicted.xaif.json", xaif)

    span_by_id = {span["span_id"]: span for span in spans}
    proposition_provenance = []
    for claim in claims:
        ev = evidence_by_id[claim["evidence_id"]]
        proposition_provenance.append({
            "proposition_id": claim["claim_id"],
            "span_id": claim["span_id"],
            "evidence_id": claim["evidence_id"],
            "retrieval_result_id": claim["evidence_id"],
            "original_source": {
                "document_id": ev.get("document_id"), "title": ev.get("title"),
                "source": ev.get("source"), "url": ev.get("url"), "pmid": ev.get("pmid"),
                "raw_file": ev.get("raw_file"), "provenance": ev.get("provenance", []),
            },
        })
    relation_provenance = [{
        "source_id": item["source_id"], "target_id": item["target_id"],
        "prediction": item["prediction"], "relation_id": item["relation_id"],
        "source_provenance_ref": item["source_id"], "target_provenance_ref": item["target_id"],
    } for item in prediction_items]
    provenance = {
        "schema_version": "1.0",
        "indices": {
            "spans": {span_id: span["evidence_id"] for span_id, span in span_by_id.items()},
            "evidence": {evidence_id: evidence_id for evidence_id in evidence_by_id},
            "retrieval_results": {result_id: result["raw_source_file"] for result_id, result in retrieval_by_id.items()},
        },
        "propositions": proposition_provenance,
        "relations": relation_provenance,
    }
    write_json(output / "09_provenance.json", provenance)

    span_ids = set(span_by_id)
    evidence_ids = set(evidence_by_id)
    claim_ids = set(claims_by_id)
    all_prop_span = all(claim["span_id"] in span_ids for claim in claims)
    all_span_evidence = all(span["evidence_id"] in evidence_ids for span in spans)
    all_external_prop_evidence = all(claim["evidence_id"] in evidence_ids and bool(claim["source"].get("retrieval_provenance")) for claim in claims)
    evidence_provenance_preserved = all(
        item.get("provenance") == evidence_by_id[item["evidence_id"]].get("provenance")
        for item in read_json(argument_run / "evidence.json")
    )
    all_relation_endpoints = all(item["source_id"] in claim_ids and item["target_id"] in claim_ids for item in prediction_items)
    nodes = xaif["AIF"]["nodes"]
    edges = xaif["AIF"]["edges"]
    node_ids = {node["nodeID"] for node in nodes}
    all_xaif_edge_endpoints = all(edge["fromID"] in node_ids and edge["toID"] in node_ids for edge in edges)

    mapping = {item["claim_id"]: item["i_node_id"] for item in xaif["oamfTrace"]["claim_mappings"]}
    edge_from = defaultdict(list)
    edge_to = defaultdict(list)
    for edge in edges:
        edge_from[edge["fromID"]].append(edge["toID"])
        edge_to[edge["toID"]].append(edge["fromID"])
    inverse_mapping = {node_id: claim_id for claim_id, node_id in mapping.items()}
    graph_relations = Counter()
    for node in nodes:
        if node["type"] not in {"RA", "CA"}:
            continue
        sources = [inverse_mapping[x] for x in edge_to[node["nodeID"]] if x in inverse_mapping]
        targets = [inverse_mapping[x] for x in edge_from[node["nodeID"]] if x in inverse_mapping]
        for source in sources:
            for target in targets:
                graph_relations[(source, target, "SUPPORT" if node["type"] == "RA" else "ATTACK")] += 1
    predicted_graph_relations = Counter(
        (item["source_id"], item["target_id"], item["prediction"])
        for item in prediction_items if item["prediction"] in {"SUPPORT", "ATTACK"}
    )
    xaif_matches_relations = graph_relations == predicted_graph_relations

    downstream_files = [output / f"{index:02d}_{name}.json" for index, name in [
        (0, "input"), (1, "coordinator"), (2, "retrieval"), (3, "evidence_records"),
        (4, "segmentation"), (5, "propositions"), (6, "relation_candidates"),
        (7, "relations"), (9, "provenance"),
    ]] + [output / "08_graph.predicted.xaif.json"]
    forbidden_keys = {"gold", "gold_answer", "correct_answer", "answer_key"}
    exposed_locations = []
    for path in downstream_files:
        def walk(value: Any, prefix: str = "") -> None:
            if isinstance(value, dict):
                for key, child in value.items():
                    if key.lower() in forbidden_keys:
                        exposed_locations.append(f"{path.name}:{prefix}/{key}")
                    walk(child, f"{prefix}/{key}")
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    walk(child, f"{prefix}/{index}")
        walk(read_json(path))
    gold_not_exposed = not exposed_locations

    errors = read_jsonl(retrieval_run / "errors.jsonl") if (retrieval_run / "errors.jsonl").exists() else []
    warnings = []
    if retrieval_summary.get("status") != "completed":
        warnings.append(f"retrieval status={retrieval_summary.get('status')}")
    warnings.extend(error.get("message", str(error)) for error in errors)
    warnings.append("SARIM is experimental for this domain; NONE denotes absence of an explicit returned edge for an ordered candidate, including reverse directions removed by the backend.")

    checks = {
        "A_all_propositions_have_valid_span": all_prop_span,
        "B_all_spans_have_valid_evidence_record": all_span_evidence,
        "C_evidence_source_provenance_preserved": evidence_provenance_preserved,
        "all_propositions_have_span_provenance": all_prop_span,
        "all_external_propositions_have_evidence_provenance": all_external_prop_evidence,
        "D_all_relation_endpoints_exist": all_relation_endpoints,
        "all_xaif_edges_have_valid_endpoints": all_xaif_edge_endpoints,
        "E_xaif_ra_ca_exactly_match_predicted_relations": xaif_matches_relations,
        "F_gold_answer_not_sent_to_pipeline": gold_not_exposed,
        "gold_answer_exposed_to_pipeline": not gold_not_exposed,
    }
    manifest = read_json(argument_run / "manifest.json")
    timestamp = output.name
    run_summary = {
        "case_id": case_id,
        "timestamp": timestamp,
        "configuration": {
            "retrieval": retrieval_config,
            "argument_mining": manifest.get("modules"),
            "candidate_generation": manifest.get("pair_generation"),
        },
        "backends": {
            "retrieval_model": retrieval_config.get("model"),
            "segmentation": segmentation_runs[0] if segmentation_runs else None,
            "propositionalisation": proposition_runs[0] if proposition_runs else None,
            "relation_identification": relation_runs[0] if relation_runs else None,
        },
        "n_retrieved_passages": len(candidates),
        "n_evidence_records": len(evidence),
        "n_spans": len(spans),
        "n_propositions": len(claims),
        "n_candidate_pairs": len(candidate_items),
        "n_support": prediction_counts["SUPPORT"],
        "n_attack": prediction_counts["ATTACK"],
        "n_none": prediction_counts["NONE"],
        "n_xaif_nodes": len(nodes),
        "n_xaif_edges": len(edges),
        "runtime": {
            "retrieval_seconds": retrieval_summary.get("elapsed_seconds"),
            "segmentation": stage_runtime(segmentation_runs),
            "propositionalisation": stage_runtime(proposition_runs),
            "relation_identification": stage_runtime(relation_runs),
        },
        "checks": checks,
        "warnings": warnings,
        "errors": errors,
        "source_artifacts_sha256": {
            "case": hashlib.sha256(case_path.read_bytes()).hexdigest(),
            "retrieval_evidence": hashlib.sha256((retrieval_run / "evidence.json").read_bytes()).hexdigest(),
            "argument_manifest": hashlib.sha256((argument_run / "manifest.json").read_bytes()).hexdigest(),
        },
    }
    write_json(output / "run_summary.json", run_summary)
    if not all(value for key, value in checks.items() if key != "gold_answer_exposed_to_pipeline") or checks["gold_answer_exposed_to_pipeline"]:
        raise RuntimeError(f"Final validation failed: {checks}")
    return run_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--retrieval-run", type=Path, required=True)
    parser.add_argument("--argument-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gold-dataset", type=Path, default=Path("data/external/casimedicos_arg/train_en_all.csv"))
    args = parser.parse_args()
    summary = package(args.case, args.retrieval_run, args.argument_run, args.output, args.gold_dataset)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
