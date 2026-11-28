"""Source/agent ablation using frozen EvidenceRecords and the final DecisionAgent.

Only LITERATURE_ONLY and GUIDELINE_ONLY contact the model. CASE_ONLY and
FULL_MAS are copied from the gold-isolated predictions of the final GPT-5 run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from conn import crear_cliente  # noqa: E402
from clinical_decision.agent import (  # noqa: E402
    ClinicalDecisionAgent,
    audit_prompt,
    build_prompt,
    option_id,
)
from clinical_decision.models import Condition, PredictionInput  # noqa: E402
from clinical_decision.serialization import serialize_evidence, sha256  # noqa: E402


FINAL_RUN = ROOT / "runs/decision_evaluation/casimedicos_case_centred_final_validation55_gpt5_v1"
SELECTION_MANIFEST = ROOT / "data/external/casimedicos_arg/validation_all_eligible_v1/selection_manifest.json"
DEFAULT_OUTPUT = ROOT / "experiments/source_agent_ablation/results_gpt5_v1"
MODEL = "gpt-5"
TEMPERATURE = 0.0
NEW_CONDITIONS = ("LITERATURE_ONLY", "GUIDELINE_ONLY")
ALL_CONDITIONS = ("CASE_ONLY", "LITERATURE_ONLY", "GUIDELINE_ONLY", "FULL_MAS")
AGENT_BY_CONDITION = {
    "LITERATURE_ONLY": "literature_agent",
    "GUIDELINE_ONLY": "guideline_agent",
}
PAIRED_COMPARISONS = (
    ("CASE_ONLY", "LITERATURE_ONLY"),
    ("CASE_ONLY", "GUIDELINE_ONLY"),
    ("CASE_ONLY", "FULL_MAS"),
    ("LITERATURE_ONLY", "FULL_MAS"),
    ("GUIDELINE_ONLY", "FULL_MAS"),
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def selected_case_ids() -> list[str]:
    manifest = read_json(SELECTION_MANIFEST)
    ids = [item["case_id"] for item in manifest["selected"]]
    if len(ids) != 55 or len(set(ids)) != 55:
        raise ValueError("Expected exactly 55 unique eligible validation cases")
    return ids


def record_agents(record: dict[str, Any]) -> set[str]:
    return {
        str(item.get("retrieved_by"))
        for item in (record.get("provenance") or [])
        if item.get("retrieved_by")
    }


def filtered_evidence(case_id: str, condition: str) -> tuple[list[dict[str, Any]], Path]:
    evidence_path = ROOT / "runs" / case_id / "case_centred_final_v1" / "03_evidence_records.json"
    records = read_json(evidence_path)
    agent = AGENT_BY_CONDITION[condition]
    return [record for record in records if agent in record_agents(record)], evidence_path


def build_ablation_input(case_id: str, condition: str) -> tuple[PredictionInput, list[dict[str, Any]], Path]:
    run_dir = ROOT / "runs" / case_id / "case_centred_final_v1"
    case_path = run_dir / "00_input.json"
    case = read_json(case_path)
    records, evidence_path = filtered_evidence(case_id, condition)
    value = PredictionInput(
        case_id=case_id,
        clinical_case=case["clinical_case"],
        question=case["question"],
        options=case["options"],
        # Keeping CASE_EVIDENCE here preserves the exact historical prompt.
        condition=Condition.CASE_EVIDENCE,
        condition_context=serialize_evidence(records),
        input_artifacts={
            "case": sha256(case_path),
            "frozen_evidence_file": sha256(evidence_path),
            "evidence_subset": canonical_hash(records),
        },
    )
    return value, records, evidence_path


def response_format(value: PredictionInput) -> dict[str, Any]:
    allowed = [option_id(item) for item in value.options]
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "ClinicalDecisionChoice",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"predicted_option": {"type": "string", "enum": allowed}},
                "required": ["predicted_option"],
            },
        },
    }


def prepare_inputs(output: Path, case_ids: list[str]) -> tuple[dict[str, dict[str, int]], list[dict[str, Any]]]:
    counts: dict[str, dict[str, int]] = {condition: {} for condition in NEW_CONDITIONS}
    audits: list[dict[str, Any]] = []
    for case_id in case_ids:
        for condition in NEW_CONDITIONS:
            value, records, evidence_path = build_ablation_input(case_id, condition)
            prompt = build_prompt(value)
            audit = audit_prompt(value, prompt)
            if not audit.passed:
                raise ValueError(f"Prompt audit failed for {case_id}/{condition}: {audit.model_dump(mode='json')}")
            counts[condition][case_id] = len(records)
            target = output / "inputs" / case_id
            target.mkdir(parents=True, exist_ok=True)
            (target / f"{condition}.prompt.txt").write_text(prompt, encoding="utf-8")
            write_json(target / f"{condition}.input.json", {
                "ablation_condition": condition,
                "decision_input": value.model_dump(mode="json"),
                "num_evidence_records": len(records),
                "included_evidence_ids": [record["evidence_id"] for record in records],
                "frozen_evidence_path": evidence_path.relative_to(ROOT).as_posix(),
            })
            write_json(target / f"{condition}.request.json", {
                "model": MODEL,
                "temperature": TEMPERATURE,
                "messages": [
                    {"role": "system", "content": ClinicalDecisionAgent.SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "response_format": response_format(value),
            })
            audit_row = {
                "case_id": case_id,
                "ablation_condition": condition,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "num_evidence_records": len(records),
                **audit.model_dump(mode="json"),
            }
            # The stored condition in PromptAudit is CASE_EVIDENCE by design.
            audit_row["decision_prompt_condition"] = audit_row.pop("condition")
            write_json(target / f"{condition}.audit.json", audit_row)
            audits.append(audit_row)
    return counts, audits


def load_historical_predictions(case_ids: list[str]) -> dict[tuple[str, str], dict[str, Any]]:
    loaded: dict[tuple[str, str], dict[str, Any]] = {}
    condition_map = {"CASE_ONLY": "CASE_ONLY", "CASE_EVIDENCE": "FULL_MAS"}
    for case_id in case_ids:
        path = FINAL_RUN / "cases" / case_id / "predictions.pre_gold.json"
        for item in read_json(path):
            if item["condition"] in condition_map:
                condition = condition_map[item["condition"]]
                copied = dict(item)
                copied["condition"] = condition
                copied["reused_from_condition"] = item["condition"]
                loaded[(case_id, condition)] = copied
    expected = len(case_ids) * 2
    if len(loaded) != expected:
        raise ValueError(f"Expected {expected} reusable historical predictions, found {len(loaded)}")
    return loaded


def run_new_predictions(
    output: Path,
    case_ids: list[str],
    counts: dict[str, dict[str, int]],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]], int]:
    predictions: dict[tuple[str, str], dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    new_calls = 0
    client = crear_cliente()
    agent = ClinicalDecisionAgent(client, MODEL, temperature=TEMPERATURE)
    try:
        total = len(case_ids) * len(NEW_CONDITIONS)
        position = 0
        for case_id in case_ids:
            for condition in NEW_CONDITIONS:
                position += 1
                prediction_path = output / "new_predictions" / case_id / f"{condition}.json"
                if prediction_path.exists():
                    item = read_json(prediction_path)
                    if item.get("prompt_sha256") != hashlib.sha256(
                        (output / "inputs" / case_id / f"{condition}.prompt.txt").read_bytes()
                    ).hexdigest():
                        raise ValueError(f"Stored prediction prompt hash mismatch: {case_id}/{condition}")
                    predictions[(case_id, condition)] = item
                    print(f"RESUME {position}/{total} {case_id} {condition}", flush=True)
                    continue
                started = time.monotonic()
                try:
                    value, records, _ = build_ablation_input(case_id, condition)
                    result, prompt, audit = agent.predict(
                        value, run_id=f"source-agent-ablation-gpt5-{case_id}-{condition.lower()}"
                    )
                    item = result.model_dump(mode="json")
                    item.update({
                        "condition": condition,
                        "decision_prompt_condition": "CASE_EVIDENCE",
                        "reasoning_source": condition,
                        "num_evidence_records": len(records),
                        "elapsed_seconds": round(time.monotonic() - started, 3),
                        "gold_opened": False,
                    })
                    write_json(prediction_path, item)
                    predictions[(case_id, condition)] = item
                    new_calls += 1
                    print(f"DONE   {position}/{total} {case_id} {condition} option={item['predicted_option']}", flush=True)
                except Exception as exc:
                    error = {
                        "case_id": case_id,
                        "condition": condition,
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "elapsed_seconds": round(time.monotonic() - started, 3),
                    }
                    errors.append(error)
                    print(f"ERROR  {position}/{total} {case_id} {condition}: {exc}", flush=True)
                write_json(output / "errors.json", errors)
    finally:
        client.close()
    return predictions, errors, new_calls


def load_existing_new_predictions(output: Path, case_ids: list[str]) -> dict[tuple[str, str], dict[str, Any]]:
    predictions = {}
    for case_id in case_ids:
        for condition in NEW_CONDITIONS:
            path = output / "new_predictions" / case_id / f"{condition}.json"
            if path.exists():
                predictions[(case_id, condition)] = read_json(path)
    return predictions


def transition(rows_by_key: dict[tuple[str, str], dict[str, Any]], source: str, target: str, case_ids: list[str]) -> dict[str, Any]:
    both_correct: list[str] = []
    corrections: list[str] = []
    regressions: list[str] = []
    both_incorrect: list[str] = []
    changes: list[str] = []
    for case_id in case_ids:
        left = rows_by_key[(case_id, source)]
        right = rows_by_key[(case_id, target)]
        if left["predicted_option"] != right["predicted_option"]:
            changes.append(case_id)
        if left["correct"] and right["correct"]:
            both_correct.append(case_id)
        elif not left["correct"] and right["correct"]:
            corrections.append(case_id)
        elif left["correct"] and not right["correct"]:
            regressions.append(case_id)
        else:
            both_incorrect.append(case_id)
    return {
        "source_condition": source,
        "target_condition": target,
        "both_correct": len(both_correct),
        "corrections": len(corrections),
        "regressions": len(regressions),
        "both_incorrect": len(both_incorrect),
        "prediction_changes": len(changes),
        "case_ids_with_prediction_change": changes,
        "correction_case_ids": corrections,
        "regression_case_ids": regressions,
        "both_correct_case_ids": both_correct,
        "both_incorrect_case_ids": both_incorrect,
    }


def finalize(
    output: Path,
    case_ids: list[str],
    counts: dict[str, dict[str, int]],
    historical: dict[tuple[str, str], dict[str, Any]],
    new: dict[tuple[str, str], dict[str, Any]],
    calls_this_invocation: int,
) -> dict[str, Any]:
    all_pre_gold = {**historical, **new}
    expected = len(case_ids) * len(ALL_CONDITIONS)
    if len(all_pre_gold) != expected:
        raise RuntimeError(f"Cannot finalize: expected {expected} pre-gold predictions, found {len(all_pre_gold)}")

    # Save all predicted options before opening any private gold file.
    ordered_pre_gold = [all_pre_gold[(case_id, condition)] for case_id in case_ids for condition in ALL_CONDITIONS]
    write_json(output / "predictions.pre_gold.json", ordered_pre_gold)

    gold = {
        case_id: str(read_json(ROOT / "runs" / case_id / "case_centred_final_v1" / "gold_answer.private.json")["correct_answer"])
        for case_id in case_ids
    }
    rows: list[dict[str, Any]] = []
    for case_id in case_ids:
        for condition in ALL_CONDITIONS:
            item = all_pre_gold[(case_id, condition)]
            num_records: int | None
            if condition == "CASE_ONLY":
                num_records = 0
            elif condition == "FULL_MAS":
                num_records = len(read_json(ROOT / "runs" / case_id / "case_centred_final_v1" / "03_evidence_records.json"))
            else:
                num_records = counts[condition][case_id]
            rows.append({
                "case_id": case_id,
                "condition": condition,
                "num_evidence_records": num_records,
                "predicted_option": str(item["predicted_option"]),
                "gold_option": gold[case_id],
                "correct": str(item["predicted_option"]) == gold[case_id],
                "error": "",
            })

    rows_by_key = {(row["case_id"], row["condition"]): row for row in rows}
    historical_csv = {
        (row["case_id"], row["condition"]): row
        for row in csv.DictReader((FINAL_RUN / "predictions.csv").open(encoding="utf-8-sig", newline=""))
        if row["condition"] in {"CASE_ONLY", "CASE_EVIDENCE"}
    }
    for case_id in case_ids:
        for condition, historical_condition in (("CASE_ONLY", "CASE_ONLY"), ("FULL_MAS", "CASE_EVIDENCE")):
            current = rows_by_key[(case_id, condition)]
            old = historical_csv[(case_id, historical_condition)]
            if current["predicted_option"] != old["predicted_option"] or current["correct"] != (old["correct"].casefold() == "true"):
                raise ValueError(f"Historical prediction mismatch for {case_id}/{condition}")

    metrics: dict[str, Any] = {}
    for condition in ALL_CONDITIONS:
        items = [row for row in rows if row["condition"] == condition]
        correct = sum(row["correct"] for row in items)
        total_er = None if condition == "CASE_ONLY" else sum(row["num_evidence_records"] for row in items)
        metrics[condition] = {
            "n": len(items),
            "correct": correct,
            "accuracy": correct / len(items),
            "total_evidence_records": total_er,
            "mean_evidence_records_per_case": None if total_er is None else total_er / len(items),
            "zero_evidence_cases": None if condition == "CASE_ONLY" else sum(row["num_evidence_records"] == 0 for row in items),
        }

    transitions = {
        f"{source} -> {target}": transition(rows_by_key, source, target, case_ids)
        for source, target in PAIRED_COMPARISONS
    }
    lit_only_correct = [cid for cid in case_ids if rows_by_key[(cid, "LITERATURE_ONLY")]["correct"] and not rows_by_key[(cid, "GUIDELINE_ONLY")]["correct"]]
    guideline_only_correct = [cid for cid in case_ids if rows_by_key[(cid, "GUIDELINE_ONLY")]["correct"] and not rows_by_key[(cid, "LITERATURE_ONLY")]["correct"]]
    both_correct = [cid for cid in case_ids if rows_by_key[(cid, "LITERATURE_ONLY")]["correct"] and rows_by_key[(cid, "GUIDELINE_ONLY")]["correct"]]
    both_incorrect = [cid for cid in case_ids if not rows_by_key[(cid, "LITERATURE_ONLY")]["correct"] and not rows_by_key[(cid, "GUIDELINE_ONLY")]["correct"]]
    complementarity = {
        "literature_correct_guideline_incorrect": lit_only_correct,
        "guideline_correct_literature_incorrect": guideline_only_correct,
        "both_correct": both_correct,
        "both_incorrect": both_incorrect,
        "full_mas_corrects_literature": transitions["LITERATURE_ONLY -> FULL_MAS"]["correction_case_ids"],
        "full_mas_corrects_guideline": transitions["GUIDELINE_ONLY -> FULL_MAS"]["correction_case_ids"],
        "full_mas_regresses_from_literature": transitions["LITERATURE_ONLY -> FULL_MAS"]["regression_case_ids"],
        "full_mas_regresses_from_guideline": transitions["GUIDELINE_ONLY -> FULL_MAS"]["regression_case_ids"],
    }

    write_json(output / "predictions.json", rows)
    fields = ["case_id", "condition", "num_evidence_records", "predicted_option", "gold_option", "correct", "error"]
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    comparison_fields = ["case_id", "gold_option"]
    for condition in ALL_CONDITIONS:
        comparison_fields.extend([f"{condition}_prediction", f"{condition}_correct", f"{condition}_num_evidence_records"])
    comparison_rows = []
    for case_id in case_ids:
        item: dict[str, Any] = {"case_id": case_id, "gold_option": gold[case_id]}
        for condition in ALL_CONDITIONS:
            row = rows_by_key[(case_id, condition)]
            item.update({
                f"{condition}_prediction": row["predicted_option"],
                f"{condition}_correct": row["correct"],
                f"{condition}_num_evidence_records": row["num_evidence_records"],
            })
        comparison_rows.append(item)
    with (output / "per_case_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=comparison_fields)
        writer.writeheader()
        writer.writerows(comparison_rows)

    write_json(output / "metrics.json", {
        "status": "completed",
        "conditions": metrics,
        "complementarity": complementarity,
        "validation": {
            "cases_per_condition": {condition: sum(row["condition"] == condition for row in rows) for condition in ALL_CONDITIONS},
            "unique_prediction_per_case_condition": len(rows_by_key) == expected,
            "case_only_matches_final": True,
            "full_mas_matches_final_case_evidence": True,
            "retrieval_calls": 0,
            "argument_mining_calls": 0,
            "new_decision_predictions_total": len(new),
            "gold_opened_after_all_predictions_saved": True,
            "all_prompts_gold_free": True,
        },
        "calls_this_invocation": {"DecisionAgent": calls_this_invocation, "retrieval": 0, "argument_mining": 0},
    })
    write_json(output / "paired_transitions.json", transitions)

    changed_ids = sorted({cid for value in transitions.values() for cid in value["case_ids_with_prediction_change"]})
    report_lines = [
        "# Source/agent ablation",
        "",
        "| Condition | Correct/N | Accuracy | # EvidenceRecords | Mean ER/case |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in ALL_CONDITIONS:
        item = metrics[condition]
        total_text = "--" if item["total_evidence_records"] is None else str(item["total_evidence_records"])
        mean_text = "--" if item["mean_evidence_records_per_case"] is None else f"{item['mean_evidence_records_per_case']:.3f}"
        report_lines.append(f"| {condition} | {item['correct']}/{item['n']} | {item['accuracy']:.4f} | {total_text} | {mean_text} |")
    report_lines.extend(["", "## Paired transitions", ""])
    for name, item in transitions.items():
        report_lines.extend([
            f"### {name}",
            "",
            f"- Both correct: {item['both_correct']}",
            f"- Corrections: {item['corrections']} — {', '.join(item['correction_case_ids']) or '(none)'}",
            f"- Regressions: {item['regressions']} — {', '.join(item['regression_case_ids']) or '(none)'}",
            f"- Both incorrect: {item['both_incorrect']}",
            f"- Prediction changes: {item['prediction_changes']} — {', '.join(item['case_ids_with_prediction_change']) or '(none)'}",
            "",
        ])
    report_lines.extend([
        "## Complementarity", "",
        f"- Literature correct / Guideline incorrect: {', '.join(lit_only_correct) or '(none)'}",
        f"- Guideline correct / Literature incorrect: {', '.join(guideline_only_correct) or '(none)'}",
        f"- Both correct: {', '.join(both_correct) or '(none)'}",
        f"- Both incorrect: {', '.join(both_incorrect) or '(none)'}",
        "", "## Validation", "",
        "All four conditions contain exactly 55 unique cases. CASE_ONLY and FULL_MAS are byte-source-reused predictions from the final run. Retrieval and argument mining were not executed. The 110 new prompts were saved before evaluation and contain no gold fields or markers.",
    ])
    (output / "REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return {"metrics": metrics, "transitions": transitions, "changed_case_ids": changed_ids, "complementarity": complementarity}


def write_config(output: Path, case_ids: list[str], counts: dict[str, dict[str, int]], audits: list[dict[str, Any]]) -> None:
    shared = 0
    for case_id in case_ids:
        records = read_json(ROOT / "runs" / case_id / "case_centred_final_v1" / "03_evidence_records.json")
        shared += sum({"literature_agent", "guideline_agent"}.issubset(record_agents(record)) for record in records)
    write_json(output / "config.json", {
        "experiment": "source_agent_ablation",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "HiTZ/casimedicos-arg/en validation",
        "case_selection_manifest": SELECTION_MANIFEST.relative_to(ROOT).as_posix(),
        "num_cases": len(case_ids),
        "case_ids": case_ids,
        "historical_final_run": FINAL_RUN.relative_to(ROOT).as_posix(),
        "frozen_evidence_pattern": "runs/<case_id>/case_centred_final_v1/03_evidence_records.json",
        "agent_field": "provenance[].retrieved_by",
        "agent_values": AGENT_BY_CONDITION,
        "overlap_policy": "An EvidenceRecord retrieved by both agents is included in both source conditions.",
        "shared_agent_provenance_records": shared,
        "conditions": list(ALL_CONDITIONS),
        "reused_conditions": {"CASE_ONLY": "CASE_ONLY", "FULL_MAS": "CASE_EVIDENCE"},
        "new_conditions": list(NEW_CONDITIONS),
        "model": MODEL,
        "temperature": TEMPERATURE,
        "system_prompt": ClinicalDecisionAgent.SYSTEM_PROMPT,
        "serialization_function": "clinical_decision.serialization.serialize_evidence",
        "prompt_function": "clinical_decision.agent.build_prompt",
        "structured_output": True,
        "client": {"timeout_seconds": 120.0, "max_retries": 3},
        "evidence_counts": {
            condition: {
                "total": sum(values.values()),
                "mean_per_case": sum(values.values()) / len(case_ids),
                "zero_evidence_cases": [case_id for case_id in case_ids if values[case_id] == 0],
            }
            for condition, values in counts.items()
        },
        "planned_new_prediction_requests": len(case_ids) * len(NEW_CONDITIONS),
        "retrieval_calls": 0,
        "argument_mining_calls": 0,
        "prompt_audits": {"count": len(audits), "passed": sum(item["passed"] for item in audits)},
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the frozen EvidenceRecord source/agent ablation")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prepare-only", action="store_true", help="Create and audit all inputs without model calls or gold access")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    case_ids = selected_case_ids()
    counts, audits = prepare_inputs(output, case_ids)
    historical = load_historical_predictions(case_ids)
    write_config(output, case_ids, counts, audits)
    if args.prepare_only:
        write_json(output / "preflight.json", {
            "status": "prepared_no_model_calls_no_gold_access",
            "cases": len(case_ids),
            "inputs": len(audits),
            "prompt_audits_passed": sum(item["passed"] for item in audits),
            "historical_predictions_reused": len(historical),
            "planned_new_prediction_requests": len(case_ids) * len(NEW_CONDITIONS),
        })
        print(json.dumps(read_json(output / "preflight.json"), indent=2))
        return

    new, errors, calls = run_new_predictions(output, case_ids, counts)
    # Include predictions from earlier invocations when resuming.
    new = load_existing_new_predictions(output, case_ids)
    if errors or len(new) != len(case_ids) * len(NEW_CONDITIONS):
        write_json(output / "status.json", {
            "status": "incomplete",
            "new_predictions_completed": len(new),
            "new_predictions_expected": len(case_ids) * len(NEW_CONDITIONS),
            "calls_this_invocation": calls,
            "errors": errors,
        })
        raise SystemExit("Ablation incomplete; rerun the same command to resume missing predictions")
    result = finalize(output, case_ids, counts, historical, new, calls)
    write_json(output / "status.json", {
        "status": "completed",
        "new_predictions_completed": len(new),
        "new_prediction_requests_total": len(new),
        "calls_this_invocation": calls,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    })
    print(json.dumps({"output": str(output), **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
