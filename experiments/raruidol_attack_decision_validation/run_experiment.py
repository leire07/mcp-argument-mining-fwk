"""Run the frozen four-condition decision experiment with an Attack-augmented xAIF.

This is an isolated downstream experiment.  It reuses the 53 completed frozen
CasiMedicos validation runs and never changes their artifacts.  The English
Debate classifier is applied to the *existing* directed relation candidates.
Its prediction is fused conservatively: SARIM NONE -> ATTACK only when the
classifier predicts ATTACK.  Existing SUPPORT/ATTACK predictions are preserved.

Only CASE_XAIF receives a different input.  CASE_ONLY, CASE_EVIDENCE and
CASE_PROPOSITIONS are repeated controls using the same DecisionAgent settings.
Gold is copied into a staged run only after every augmented graph has been built;
the existing clinical_decision command reads it only after predictions exist.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
FROZEN_CONFIG = ROOT / "runs/decision_evaluation/validation55_frozen_gpt41mini_20260928/config.json"
FROZEN_SUMMARY = ROOT / "runs/decision_evaluation/validation55_frozen_gpt41mini_20260928/summary.json"
MODEL_ID = "raruidol/ArgumentMining-EN-ARI-Debate"
MODEL_REVISION = "56f9c3dd394fac5168f56ba21c531aa6f4011a06"
LABELS = {0: "NONE", 1: "SUPPORT", 2: "ATTACK"}
CONDITIONS = ["CASE_ONLY", "CASE_EVIDENCE", "CASE_PROPOSITIONS", "CASE_XAIF"]
REQUIRED = [
    "00_input.json",
    "03_evidence_records.json",
    "05_propositions.json",
    "06_relation_candidates.json",
    "07_relations.json",
    "08_graph.predicted.xaif.json",
    "09_provenance.json",
    "gold_answer.private.json",
]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_frozen_cases(config_path: Path) -> list[dict[str, Any]]:
    config = read_json(config_path)
    if config.get("model") != "gpt-4.1-mini" or float(config.get("temperature", -1)) != 0.0:
        raise ValueError("Frozen experiment is not the expected gpt-4.1-mini/temperature=0 configuration")
    if config.get("conditions") != CONDITIONS:
        raise ValueError(f"Unexpected frozen conditions: {config.get('conditions')}")
    locations = config.get("pipeline_run_locations", {})
    cases: list[dict[str, Any]] = []
    for case_id, relative in locations.items():
        run_dir = ROOT / relative
        missing = [name for name in REQUIRED if not (run_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{case_id}: missing frozen artifacts: {missing}")
        actual_id = str(read_json(run_dir / "00_input.json")["case_id"])
        if actual_id != str(case_id):
            raise ValueError(f"Case ID mismatch: config={case_id}, artifact={actual_id}")
        cases.append({"case_id": str(case_id), "run_dir": run_dir})
    if len(cases) != 53:
        raise ValueError(f"Expected the 53 completed frozen cases, found {len(cases)}")
    return cases


def candidate_rows(run_dir: Path) -> list[dict[str, Any]]:
    document = read_json(run_dir / "06_relation_candidates.json")
    rows = document.get("pairs", [])
    if document.get("count") != len(rows):
        raise ValueError(f"Candidate count mismatch in {run_dir}")
    required = {"source_proposition_id", "target_proposition_id", "source_text", "target_text"}
    if any(not required.issubset(row) for row in rows):
        raise ValueError(f"Invalid candidate contract in {run_dir}")
    return rows


def baseline_by_pair(run_dir: Path) -> dict[tuple[str, str], str]:
    predictions = read_json(run_dir / "07_relations.json").get("predictions", [])
    result: dict[tuple[str, str], str] = {}
    for row in predictions:
        key = (str(row["source_id"]), str(row["target_id"]))
        label = str(row["prediction"]).upper()
        if label not in LABELS.values() or key in result:
            raise ValueError(f"Invalid or duplicate relation prediction {key} in {run_dir}")
        result[key] = label
    return result


def predict_candidates(
    rows: list[dict[str, Any]], tokenizer: Any, model: Any, torch: Any, batch_size: int
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset : offset + batch_size]
        encoded = tokenizer(
            [row["source_text"] for row in batch],
            [row["target_text"] for row in batch],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.inference_mode():
            probabilities = torch.softmax(model(**encoded).logits, dim=-1)
        for row, scores in zip(batch, probabilities):
            predicted_id = int(scores.argmax().item())
            output.append(
                {
                    "source_proposition_id": row["source_proposition_id"],
                    "target_proposition_id": row["target_proposition_id"],
                    "source_text": row["source_text"],
                    "target_text": row["target_text"],
                    "evidence_id": row.get("evidence_id"),
                    "sarim_prediction": None,
                    "attack_detector_prediction": LABELS[predicted_id],
                    "probabilities": {
                        LABELS[index]: float(value) for index, value in enumerate(scores.tolist())
                    },
                    "gold_used": False,
                }
            )
    return output


def graph_relation_pairs(xaif: dict[str, Any]) -> set[tuple[str, str, str]]:
    aif = xaif["AIF"]
    mappings = xaif.get("oamfTrace", {}).get("claim_mappings", [])
    claim_by_node = {str(item["i_node_id"]): str(item["claim_id"]) for item in mappings}
    node_type = {str(node["nodeID"]): node.get("type") for node in aif["nodes"]}
    incoming: dict[str, list[str]] = defaultdict(list)
    outgoing: dict[str, list[str]] = defaultdict(list)
    for edge in aif["edges"]:
        incoming[str(edge["toID"])].append(str(edge["fromID"]))
        outgoing[str(edge["fromID"])].append(str(edge["toID"]))
    result: set[tuple[str, str, str]] = set()
    for relation_node, kind in node_type.items():
        if kind not in {"RA", "CA"}:
            continue
        for source_node in incoming[relation_node]:
            for target_node in outgoing[relation_node]:
                if source_node in claim_by_node and target_node in claim_by_node:
                    result.add((claim_by_node[source_node], claim_by_node[target_node], kind))
    return result


def augment_xaif(
    original: dict[str, Any], detector_rows: list[dict[str, Any]], baseline: dict[tuple[str, str], str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return a copied graph plus conservative NONE->ATTACK additions."""
    xaif = copy.deepcopy(original)
    aif = xaif["AIF"]
    claim_to_i = {
        str(item["claim_id"]): item["i_node_id"]
        for item in xaif.get("oamfTrace", {}).get("claim_mappings", [])
    }
    existing = graph_relation_pairs(xaif)
    next_node = max((int(node["nodeID"]) for node in aif["nodes"]), default=-1) + 1
    next_edge = max((int(edge["edgeID"]) for edge in aif["edges"]), default=-1) + 1
    injected: list[dict[str, Any]] = []
    for row in detector_rows:
        source = str(row["source_proposition_id"])
        target = str(row["target_proposition_id"])
        key = (source, target)
        if key not in baseline:
            raise ValueError(f"Candidate missing from SARIM output: {key}")
        row["sarim_prediction"] = baseline[key]
        applies = baseline[key] == "NONE" and row["attack_detector_prediction"] == "ATTACK"
        row["attack_override_applied"] = applies
        if not applies:
            continue
        if source not in claim_to_i or target not in claim_to_i:
            raise ValueError(f"xAIF claim mapping missing for candidate: {key}")
        if any(item[0] == source and item[1] == target for item in existing):
            raise ValueError(f"Refusing to duplicate existing xAIF relation: {key}")
        relation_node = next_node
        aif["nodes"].append({"nodeID": relation_node, "text": "Default Conflict", "type": "CA"})
        aif["edges"].append({"edgeID": next_edge, "fromID": claim_to_i[source], "toID": relation_node})
        aif["edges"].append({"edgeID": next_edge + 1, "fromID": relation_node, "toID": claim_to_i[target]})
        injected.append(
            {
                "source_proposition_id": source,
                "target_proposition_id": target,
                "xaif_relation_node_id": relation_node,
                "xaif_relation_type": "CA",
                "rule": "SARIM NONE -> ATTACK when English Debate predicts ATTACK",
            }
        )
        existing.add((source, target, "CA"))
        next_node += 1
        next_edge += 2
    return xaif, injected


def stage_case(
    case: dict[str, Any], staging_root: Path, tokenizer: Any, model: Any, torch: Any, batch_size: int
) -> dict[str, Any]:
    case_id, run_dir = case["case_id"], case["run_dir"]
    stage = staging_root / case_id
    stage.mkdir(parents=True, exist_ok=False)
    candidates = candidate_rows(run_dir)
    baseline = baseline_by_pair(run_dir)
    candidate_keys = {
        (str(row["source_proposition_id"]), str(row["target_proposition_id"])) for row in candidates
    }
    if candidate_keys != set(baseline):
        raise ValueError(f"SARIM/candidate universe mismatch for {case_id}")
    predictions = predict_candidates(candidates, tokenizer, model, torch, batch_size)
    original_xaif = read_json(run_dir / "08_graph.predicted.xaif.json")
    augmented, injected = augment_xaif(original_xaif, predictions, baseline)

    # Only files consumed by the four frozen conditions are staged. Gold is
    # deliberately excluded here and copied in a later phase.
    for name in ["00_input.json", "03_evidence_records.json", "05_propositions.json", "09_provenance.json"]:
        shutil.copy2(run_dir / name, stage / name)
    write_json(stage / "08_graph.predicted.xaif.json", augmented)
    write_json(stage / "attack_predictions.json", predictions)
    write_json(
        stage / "attack_fusion_manifest.json",
        {
            "case_id": case_id,
            "created_at": utc_now(),
            "source_run": str(run_dir.resolve()),
            "source_xaif_sha256": sha256(run_dir / "08_graph.predicted.xaif.json"),
            "augmented_xaif_sha256": sha256(stage / "08_graph.predicted.xaif.json"),
            "candidate_generation": "frozen within_passage_all_ordered_pairs",
            "candidate_count": len(candidates),
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "input_contract": "tokenizer(source_text, target_text)",
            "direction": "source_text -> target_text",
            "fusion_rule": "replace SARIM NONE with ATTACK only when detector predicts ATTACK",
            "support_overridden": False,
            "existing_relations_removed": False,
            "injected_attack_count": len(injected),
            "injected_relations": injected,
            "gold_read": False,
        },
    )
    return {
        "case_id": case_id,
        "source_run": str(run_dir.resolve()),
        "staged_run": str(stage.resolve()),
        "candidate_count": len(candidates),
        "detector_distribution": dict(Counter(row["attack_detector_prediction"] for row in predictions)),
        "injected_attack_count": len(injected),
    }


def copy_gold_after_graph_construction(cases: list[dict[str, Any]], staging_root: Path) -> None:
    for case in cases:
        shutil.copy2(
            case["run_dir"] / "gold_answer.private.json",
            staging_root / case["case_id"] / "gold_answer.private.json",
        )


def run_decision_case(case_id: str, stage: Path, output: Path, log: Path) -> dict[str, Any]:
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "clinical_decision",
        "--case-runs",
        str(stage),
        "--output",
        str(output),
        "--model",
        "gpt-4.1-mini",
        "--temperature",
        "0.0",
        "--run-id",
        f"decision-attack-augmented-{case_id}",
        "--conditions",
        *CONDITIONS,
    ]
    started = time.monotonic()
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = round(time.monotonic() - started, 3)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(completed.stdout, encoding="utf-8")
    ok = completed.returncode == 0 and (output / "predictions.csv").is_file()
    return {
        "case_id": case_id,
        "status": "completed" if ok else "failed",
        "returncode": completed.returncode,
        "elapsed_seconds": elapsed,
        "log": str(log.resolve()),
    }


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def aggregate(output_root: Path, graph_rows: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    for decision in decisions:
        if decision["status"] == "completed":
            rows.extend(read_csv(output_root / "decision" / decision["case_id"] / "predictions.csv"))
    fields = ["case_id", "condition", "predicted_option", "gold_option", "correct", "model", "run_id"]
    with (output_root / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    by_case: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        by_case[row["case_id"]][row["condition"]] = row
    complete = {case_id: value for case_id, value in by_case.items() if set(value) == set(CONDITIONS)}
    metrics = {}
    for condition in CONDITIONS:
        items = [value[condition] for value in complete.values()]
        correct = sum(row["correct"].lower() == "true" for row in items)
        metrics[condition] = {
            "correct": correct,
            "total": len(items),
            "accuracy": correct / len(items) if items else None,
        }
    transitions = {}
    for left, right in zip(CONDITIONS, CONDITIONS[1:]):
        corrected = [
            case_id for case_id, value in complete.items()
            if value[left]["correct"].lower() == "false" and value[right]["correct"].lower() == "true"
        ]
        regressed = [
            case_id for case_id, value in complete.items()
            if value[left]["correct"].lower() == "true" and value[right]["correct"].lower() == "false"
        ]
        transitions[f"{left}_to_{right}"] = {
            "corrections": len(corrected), "correction_case_ids": corrected,
            "regressions": len(regressed), "regression_case_ids": regressed,
        }
    changed = [
        case_id for case_id, value in complete.items()
        if len({value[condition]["predicted_option"] for condition in CONDITIONS}) > 1
    ]
    frozen = read_json(FROZEN_SUMMARY)
    return {
        "status": "completed" if len(complete) == 53 else "partial",
        "created_at": utc_now(),
        "completed_cases": len(complete),
        "failed_cases": 53 - len(complete),
        "metrics": metrics,
        "transitions": transitions,
        "cases_with_prediction_change": {"count": len(changed), "case_ids": changed},
        "attack_module": {
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "total_candidates": sum(row["candidate_count"] for row in graph_rows),
            "injected_attacks": sum(row["injected_attack_count"] for row in graph_rows),
            "cases_with_injected_attacks": sum(row["injected_attack_count"] > 0 for row in graph_rows),
        },
        "frozen_no_new_attack_module_metrics": frozen["metrics"],
        "comparability_note": (
            "Only CASE_XAIF contains the Attack-augmented graph. The other three conditions are "
            "repeated controls; API variation can change their predictions."
        ),
        "decision_runs": decisions,
    }


def preflight(cases: Iterable[dict[str, Any]]) -> dict[str, Any]:
    total_candidates = 0
    baseline_distribution: Counter[str] = Counter()
    graph_distribution: Counter[str] = Counter()
    for case in cases:
        candidates = candidate_rows(case["run_dir"])
        baseline = baseline_by_pair(case["run_dir"])
        keys = {(str(x["source_proposition_id"]), str(x["target_proposition_id"])) for x in candidates}
        if keys != set(baseline):
            raise ValueError(f"Candidate/SARIM mismatch for {case['case_id']}")
        total_candidates += len(candidates)
        baseline_distribution.update(baseline.values())
        graph_distribution.update(kind for _, _, kind in graph_relation_pairs(
            read_json(case["run_dir"] / "08_graph.predicted.xaif.json")
        ))
    return {
        "status": "preflight_passed_no_models_executed",
        "cases": len(list(cases)) if not isinstance(cases, list) else len(cases),
        "total_relation_candidates": total_candidates,
        "sarim_prediction_distribution": dict(baseline_distribution),
        "existing_xaif_relation_distribution": dict(graph_distribution),
        "gold_read": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-config", type=Path, default=FROZEN_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--decision-only-from",
        type=Path,
        help=(
            "Reuse a completed Attack run containing staged_case_runs and attack_summary.json; "
            "do not load the Attack model or classify relation candidates again"
        ),
    )
    parser.add_argument(
        "--allow-model-download", action="store_true",
        help="Allow Hugging Face access if the pinned model is not already cached",
    )
    args = parser.parse_args()

    if args.decision_only_from is not None:
        source = args.decision_only_from.resolve()
        attack_summary_path = source / "attack_summary.json"
        staging_root = source / "staged_case_runs"
        if not attack_summary_path.is_file() or not staging_root.is_dir():
            raise SystemExit(
                "--decision-only-from must contain attack_summary.json and staged_case_runs/"
            )
        graph_rows = read_json(attack_summary_path)
        if len(graph_rows) != 53 or len({row["case_id"] for row in graph_rows}) != 53:
            raise ValueError("Expected 53 unique completed Attack cases")
        for row in graph_rows:
            stage = staging_root / row["case_id"]
            required = [
                "00_input.json", "03_evidence_records.json", "05_propositions.json",
                "08_graph.predicted.xaif.json", "09_provenance.json",
                "gold_answer.private.json", "attack_predictions.json",
                "attack_fusion_manifest.json",
            ]
            missing = [name for name in required if not (stage / name).is_file()]
            if missing:
                raise FileNotFoundError(f"{row['case_id']}: incomplete staged run: {missing}")
        if args.output is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            args.output = source / f"decision_retry_{stamp}"
        if args.output.exists():
            raise SystemExit(f"Output already exists; refusing to overwrite: {args.output}")
        args.output.mkdir(parents=True)
        write_json(
            args.output / "config.json",
            {
                "created_at": utc_now(),
                "mode": "decision_only_reusing_completed_attack_artifacts",
                "attack_source": str(source),
                "attack_model_rerun": False,
                "retrieval_rerun": False,
                "argument_mining_rerun": False,
                "cases": 53,
                "conditions": CONDITIONS,
                "decision_model": "gpt-4.1-mini",
                "decision_temperature": 0.0,
                "gold_used_by_decision_agent": False,
            },
        )
        decisions = []
        for position, row in enumerate(graph_rows, start=1):
            case_id = row["case_id"]
            print(f"DECISION {position:02d}/53 {case_id}", flush=True)
            decisions.append(
                run_decision_case(
                    case_id,
                    staging_root / case_id,
                    args.output / "decision" / case_id,
                    args.output / "logs" / f"{case_id}.log",
                )
            )
        summary = aggregate(args.output, graph_rows, decisions)
        summary["attack_artifacts_reused_from"] = str(source)
        summary["attack_model_rerun"] = False
        write_json(args.output / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    cases = load_frozen_cases(args.frozen_config)
    report = preflight(cases)
    if args.preflight_only:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.output = ROOT / f"runs/decision_evaluation/validation53_attack_english_debate_{stamp}"
    if args.output.exists():
        raise SystemExit(f"Output already exists; refusing to overwrite or cherry-pick results: {args.output}")
    args.output.mkdir(parents=True)
    write_json(args.output / "preflight.json", report)
    write_json(
        args.output / "config.json",
        {
            "created_at": utc_now(),
            "cases": 53,
            "case_source": str(args.frozen_config.resolve()),
            "conditions": CONDITIONS,
            "decision_model": "gpt-4.1-mini",
            "decision_temperature": 0.0,
            "attack_model": MODEL_ID,
            "attack_model_revision": MODEL_REVISION,
            "attack_input": "existing within-passage directed candidate pairs",
            "fusion_rule": "SARIM NONE -> ATTACK only when detector predicts ATTACK",
            "max_length": 512,
            "batch_size": args.batch_size,
            "gold_used_by_attack_module": False,
            "test_used": False,
            "original_runs_modified": False,
            "aamas_final_modified": False,
        },
    )

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("This experiment needs the already-used torch and transformers environment") from exc
    local_only = not args.allow_model_download
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=local_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=local_only
    )
    model.eval()

    staging_root = args.output / "staged_case_runs"
    graph_rows = []
    for position, case in enumerate(cases, start=1):
        print(f"ATTACK {position:02d}/53 {case['case_id']}", flush=True)
        graph_rows.append(stage_case(case, staging_root, tokenizer, model, torch, args.batch_size))
    # This is the first operation in this script that touches gold.
    copy_gold_after_graph_construction(cases, staging_root)
    write_json(args.output / "attack_summary.json", graph_rows)

    decisions = []
    for position, case in enumerate(cases, start=1):
        case_id = case["case_id"]
        print(f"DECISION {position:02d}/53 {case_id}", flush=True)
        decisions.append(
            run_decision_case(
                case_id,
                staging_root / case_id,
                args.output / "decision" / case_id,
                args.output / "logs" / f"{case_id}.log",
            )
        )
    summary = aggregate(args.output, graph_rows, decisions)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
