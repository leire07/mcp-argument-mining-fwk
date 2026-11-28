"""Resumable 55-case simplified case-centred experiment."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from build_case import ROOT, build_case, read_json, write_json


CONDITIONS = ["CASE_ONLY", "CASE_EVIDENCE", "CASE_PROPOSITIONS", "CASE_XAIF"]


def load_case_ids(only_case: str | None) -> list[str]:
    manifest = read_json(ROOT / "data/external/casimedicos_arg/validation_all_eligible_v1/selection_manifest.json")
    case_ids = [item["case_id"] for item in manifest["selected"]]
    if len(case_ids) != 55 or len(set(case_ids)) != 55:
        raise ValueError("Expected the frozen set of 55 unique eligible validation cases")
    if only_case:
        if only_case not in case_ids:
            raise ValueError(f"Case {only_case} is not in the frozen eligible set")
        return [only_case]
    return case_ids


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def aggregate(output: Path, case_ids: list[str], results: list[dict], model: str) -> dict:
    rows = []
    for case_id in case_ids:
        path = output / "cases" / case_id / "predictions.csv"
        if path.exists():
            rows.extend(read_csv(path))
    fields = ["case_id", "condition", "predicted_option", "gold_option", "correct", "model", "run_id"]
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    metrics = {}
    for condition in CONDITIONS:
        items = grouped[condition]
        correct = sum(item["correct"].casefold() == "true" for item in items)
        metrics[condition] = {"correct": correct, "total": len(items),
                              "accuracy": correct / len(items) if items else None}
    completed = sorted({row["case_id"] for row in rows if sum(
        x["case_id"] == row["case_id"] for x in rows) == len(CONDITIONS)})
    summary = {
        "status": "completed" if len(completed) == len(case_ids) else "partial",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "requested_cases": len(case_ids), "completed_cases": len(completed),
        "failed_cases": len([item for item in results if item["status"] == "failed"]),
        "conditions": CONDITIONS, "model": model, "temperature": 0.0,
        "metrics": metrics, "calls_total": {
            "retrieval": 0,
            "DSG": sum(item.get("calls_total", {}).get("DSG", 0) for item in results),
            "SPG": sum(item.get("calls_total", {}).get("SPG", 0) for item in results),
            "SARIM": 0, "English_Debate": 0,
            "DecisionAgent": sum(item.get("calls_total", {}).get("DecisionAgent", 0) for item in results),
        },
        "calls_this_invocation": {
            "retrieval": 0,
            "DSG": sum(item.get("calls_this_invocation", {}).get("DSG", 0) for item in results),
            "SPG": sum(item.get("calls_this_invocation", {}).get("SPG", 0) for item in results),
            "SARIM": 0, "English_Debate": 0,
            "DecisionAgent": sum(item.get("calls_this_invocation", {}).get("DecisionAgent", 0) for item in results),
        },
        "results": results,
    }
    write_json(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True,
                        help="Stable experiment folder; reuse the same value to resume")
    parser.add_argument("--case-id", help="Run a single eligible case, useful for smoke tests")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Build and audit prompts without DecisionAgent calls or opening gold")
    parser.add_argument("--model", default="gpt-4.1-mini")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "cases").mkdir(exist_ok=True)
    (output / "case_status").mkdir(exist_ok=True)
    case_ids = load_case_ids(args.case_id)
    results = []
    errors = []
    for position, case_id in enumerate(case_ids, start=1):
        started = time.monotonic()
        integrated = ROOT / "runs" / case_id / "case_centred_final_v1"
        decision = output / "cases" / case_id
        print(f"START {position}/{len(case_ids)} {case_id}", flush=True)
        try:
            build_summary = build_case(case_id, integrated)
            predictions = decision / "predictions.csv"
            prepared_manifest = decision / "run_manifest.json"
            decision_complete = predictions.exists() or (
                args.prepare_only and prepared_manifest.exists()
                and read_json(prepared_manifest).get("status") == "prepared_no_model_calls"
            )
            decision_calls = 0
            resumed = decision_complete
            status_path = output / "case_status" / f"{case_id}.json"
            if decision_complete and status_path.exists():
                previous = read_json(status_path)
                previous["resumed_this_invocation"] = True
                previous["calls_this_invocation"] = {
                    "retrieval": 0, "DSG": 0, "SPG": 0, "SARIM": 0,
                    "English_Debate": 0, "DecisionAgent": 0,
                }
                results.append(previous)
                write_json(output / "errors.json", errors)
                aggregate(output, case_ids, results, args.model)
                print(f"END   {position}/{len(case_ids)} {case_id} {previous['status']}", flush=True)
                continue
            if not decision_complete:
                if decision.exists():
                    # Only an incomplete folder inside this experiment is replaced.
                    shutil.rmtree(decision)
                command = [
                    sys.executable, "-X", "utf8", "-m", "clinical_decision",
                    "--case-runs", str(integrated), "--output", str(decision),
                    "--model", args.model, "--temperature", "0",
                    "--run-id", f"case-centred-final-{case_id}",
                    "--conditions", *CONDITIONS,
                ]
                if args.prepare_only:
                    command.append("--prepare-only")
                completed = subprocess.run(command, cwd=ROOT, text=True,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           encoding="utf-8", errors="replace")
                (output / "logs").mkdir(exist_ok=True)
                (output / "logs" / f"{case_id}.log").write_text(completed.stdout, encoding="utf-8")
                if completed.returncode != 0:
                    raise RuntimeError(f"Decision stage failed with exit {completed.returncode}; see logs/{case_id}.log")
                decision_calls = 0 if args.prepare_only else len(CONDITIONS)
            calls_this = dict(build_summary.get("calls_this_invocation", {}))
            calls_this["DecisionAgent"] = decision_calls
            calls_total = dict(build_summary.get("calls_total_for_run", {}))
            calls_total["DecisionAgent"] = 0 if args.prepare_only else len(CONDITIONS)
            result = {
                "case_id": case_id, "status": "prepared" if args.prepare_only else "completed",
                "resumed_decision": resumed, "elapsed_seconds": round(time.monotonic() - started, 3),
                "integrated_run": str(integrated.resolve()), "decision_output": str(decision.resolve()),
                "counts": build_summary["counts"], "checks": build_summary["checks"],
                "calls_this_invocation": calls_this, "calls_total": calls_total,
            }
            results.append(result)
            write_json(status_path, result)
        except Exception as exc:
            error = {"case_id": case_id, "type": type(exc).__name__, "message": str(exc),
                     "elapsed_seconds": round(time.monotonic() - started, 3)}
            errors.append(error)
            results.append({"case_id": case_id, "status": "failed", **error,
                            "calls_this_invocation": {}, "calls_total": {}})
        write_json(output / "errors.json", errors)
        aggregate(output, case_ids, results, args.model)
        print(f"END   {position}/{len(case_ids)} {case_id} {results[-1]['status']}", flush=True)
    summary = aggregate(output, case_ids, results, args.model)
    print(json.dumps({"output": str(output), "status": summary["status"],
                      "completed_cases": summary["completed_cases"],
                      "failed_cases": summary["failed_cases"],
                      "calls_total": summary["calls_total"],
                      "calls_this_invocation": summary["calls_this_invocation"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
