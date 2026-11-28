"""GPT-5 relevance judging for the 306 frozen EvidenceRecords."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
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


HERE = Path(__file__).resolve().parent
SELECTION_MANIFEST = ROOT / "data/external/casimedicos_arg/validation_all_eligible_v1/selection_manifest.json"
MODEL = "gpt-5"
TEMPERATURE = 0.0
LABELS = {"RELEVANT", "NOT_RELEVANT"}
FORBIDDEN_PATTERNS = {
    "correct_answer": re.compile(r"correct_answer", re.IGNORECASE),
    "gold_option": re.compile(r"gold_option", re.IGNORECASE),
    "gold_answer": re.compile(r"gold_answer", re.IGNORECASE),
    "answer_key": re.compile(r"answer_key", re.IGNORECASE),
    "correct answer marker": re.compile(r"\bcorrect\s+answer\s*:", re.IGNORECASE),
}
PROMPT_TEMPLATE = """Given the clinical case and clinical question, determine whether the
following evidence passage contains information that is potentially
useful for answering or reasoning about the clinical question.

Judge the passage itself. Do not determine whether the final answer is
correct and do not require the passage to directly state an answer.

Return exactly one label:

RELEVANT
NOT_RELEVANT

Input:

Clinical case:
{clinical_case}

Clinical question:
{question}

Evidence passage:
{passage}
"""


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def selected_cases() -> list[dict[str, Any]]:
    selected = read_json(SELECTION_MANIFEST)["selected"]
    if len(selected) != 55 or len({item["case_id"] for item in selected}) != 55:
        raise ValueError("Expected exactly 55 unique eligible validation cases")
    return selected


def provenance_agents(record: dict[str, Any]) -> list[str]:
    return list(dict.fromkeys(
        str(item["retrieved_by"])
        for item in (record.get("provenance") or [])
        if item.get("retrieved_by")
    ))


def stable_document_id(record: dict[str, Any]) -> tuple[str, str]:
    candidates = (
        ("document_id", record.get("document_id")),
        ("doi", record.get("doi")),
        ("pmid", record.get("pmid")),
        ("pmcid", record.get("pmcid")),
        ("url", record.get("url")),
        ("evidence_id_fallback", record.get("evidence_id")),
    )
    for kind, value in candidates:
        if value and str(value).strip():
            return kind, str(value).strip()
    raise ValueError(f"EvidenceRecord has no stable document fallback: {record}")


def collect_records() -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    case_ids: list[str] = []
    seen: set[tuple[str, str]] = set()
    for selected in selected_cases():
        case_id = selected["case_id"]
        case_ids.append(case_id)
        run_dir = ROOT / "runs" / case_id / "case_centred_final_v1"
        case = read_json(run_dir / "00_input.json")
        records = read_json(run_dir / "03_evidence_records.json")
        for record in records:
            key = (case_id, str(record["evidence_id"]))
            if key in seen:
                raise ValueError(f"Duplicate case_id + evidence_id: {key}")
            seen.add(key)
            agents = provenance_agents(record)
            literature = "literature_agent" in agents
            guideline = "guideline_agent" in agents
            if not literature and not guideline:
                raise ValueError(f"Record belongs to neither target agent: {key}; agents={agents}")
            document_id_kind, stable_id = stable_document_id(record)
            prompt = PROMPT_TEMPLATE.format(
                clinical_case=case["clinical_case"],
                question=case["question"],
                passage=record["passage_text"],
            )
            forbidden = [name for name, pattern in FORBIDDEN_PATTERNS.items() if pattern.search(prompt)]
            if forbidden:
                raise ValueError(f"Forbidden gold marker in prompt {key}: {forbidden}")
            rows.append({
                "case_id": case_id,
                "evidence_id": str(record["evidence_id"]),
                "clinical_case": case["clinical_case"],
                "question": case["question"],
                "passage": record["passage_text"],
                "document_id": str(record.get("document_id") or ""),
                "stable_document_id": stable_id,
                "stable_document_id_kind": document_id_kind,
                "source": str(record.get("source") or ""),
                "retrieved_by": "|".join(agents),
                "literature_agent": literature,
                "guideline_agent": guideline,
                "shared_between_agents": literature and guideline,
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            })
    if len(rows) != 306:
        raise ValueError(f"Expected 306 unique EvidenceRecords, found {len(rows)}")
    shared = sum(row["shared_between_agents"] for row in rows)
    if shared != 3:
        raise ValueError(f"Expected 3 shared records, found {shared}")
    return rows, case_ids


def write_preflight(rows: list[dict[str, Any]], case_ids: list[str]) -> None:
    write_json(HERE / "relevance_preflight.json", {
        "status": "prepared_no_model_calls_no_gold_access",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "temperature": TEMPERATURE,
        "cases": len(case_ids),
        "unique_case_evidence_records": len(rows),
        "literature_records": sum(row["literature_agent"] for row in rows),
        "guideline_records": sum(row["guideline_agent"] for row in rows),
        "shared_records": sum(row["shared_between_agents"] for row in rows),
        "prompts_with_forbidden_gold_markers": 0,
        "planned_judging_calls": len(rows),
        "retrieval_calls": 0,
        "argument_mining_calls": 0,
        "decision_agent_calls": 0,
    })


def prediction_path(row: dict[str, Any]) -> Path:
    return HERE / "relevance_judging" / row["case_id"] / f"{row['evidence_id']}.json"


def run_judging(rows: list[dict[str, Any]]) -> tuple[int, list[dict[str, Any]]]:
    calls = 0
    errors: list[dict[str, Any]] = []
    client = crear_cliente()
    try:
        for index, row in enumerate(rows, start=1):
            path = prediction_path(row)
            if path.exists():
                saved = read_json(path)
                if saved.get("prompt_sha256") != row["prompt_sha256"]:
                    raise ValueError(f"Prompt hash changed for {row['case_id']}/{row['evidence_id']}")
                if saved.get("parsed_label") not in LABELS:
                    raise ValueError(f"Invalid saved label in {path}: {saved.get('parsed_label')}")
                print(f"RESUME {index}/{len(rows)} {row['case_id']} {row['evidence_id']}", flush=True)
                continue
            started = time.monotonic()
            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    temperature=TEMPERATURE,
                    messages=[{"role": "user", "content": row["prompt"]}],
                )
                calls += 1
                raw = response.choices[0].message.content or ""
                label = raw.strip().upper()
                if label not in LABELS:
                    raise ValueError(f"Expected exactly RELEVANT or NOT_RELEVANT; got {raw!r}")
                result = {
                    "case_id": row["case_id"],
                    "evidence_id": row["evidence_id"],
                    "prompt": row["prompt"],
                    "prompt_sha256": row["prompt_sha256"],
                    "model": MODEL,
                    "temperature": TEMPERATURE,
                    "raw_response": raw,
                    "parsed_label": label,
                    "provider_response_id": getattr(response, "id", None),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                    "gold_opened": False,
                }
                write_json(path, result)
                print(f"DONE   {index}/{len(rows)} {row['case_id']} {row['evidence_id']} {label}", flush=True)
            except Exception as exc:
                errors.append({
                    "case_id": row["case_id"],
                    "evidence_id": row["evidence_id"],
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                })
                print(f"ERROR  {index}/{len(rows)} {row['case_id']} {row['evidence_id']}: {exc}", flush=True)
            write_json(HERE / "relevance_errors.json", errors)
    finally:
        client.close()
    return calls, errors


def load_predictions(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    loaded = {}
    for row in rows:
        path = prediction_path(row)
        if path.exists():
            result = read_json(path)
            loaded[(row["case_id"], row["evidence_id"])] = result
    return loaded


def condition_rows(rows: list[dict[str, Any]], condition: str) -> list[dict[str, Any]]:
    if condition == "LITERATURE_ONLY":
        return [row for row in rows if row["literature_agent"]]
    if condition == "GUIDELINE_ONLY":
        return [row for row in rows if row["guideline_agent"]]
    if condition == "FULL_MAS":
        return list(rows)
    raise ValueError(condition)


def finalize(rows: list[dict[str, Any]], case_ids: list[str], calls_this_invocation: int) -> dict[str, Any]:
    predictions = load_predictions(rows)
    if len(predictions) != 306:
        raise RuntimeError(f"Cannot finalize: expected 306 saved evaluations, found {len(predictions)}")
    combined = []
    for row in rows:
        result = predictions[(row["case_id"], row["evidence_id"])]
        if result["parsed_label"] not in LABELS:
            raise ValueError(f"Unexpected label: {result['parsed_label']}")
        combined.append({**row, **{
            "model": result["model"],
            "temperature": result["temperature"],
            "raw_response": result["raw_response"],
            "parsed_label": result["parsed_label"],
            "provider_response_id": result.get("provider_response_id"),
        }})

    csv_fields = [
        "case_id", "evidence_id", "clinical_case", "question", "passage",
        "document_id", "stable_document_id", "stable_document_id_kind", "source",
        "retrieved_by", "literature_agent", "guideline_agent", "shared_between_agents",
        "prompt", "model", "temperature", "raw_response", "parsed_label",
        "provider_response_id",
    ]
    with (HERE / "evidence_relevance_labels.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(combined)

    metrics: dict[str, Any] = {}
    conditions = ("LITERATURE_ONLY", "GUIDELINE_ONLY", "FULL_MAS")
    for condition in conditions:
        selected = condition_rows(combined, condition)
        relevant = [row for row in selected if row["parsed_label"] == "RELEVANT"]
        relevant_cases = {row["case_id"] for row in relevant}
        unique_documents = {row["stable_document_id"] for row in selected}
        documents_by_case: dict[str, set[str]] = {case_id: set() for case_id in case_ids}
        for row in selected:
            documents_by_case[row["case_id"]].add(row["stable_document_id"])
        metrics[condition] = {
            "evidence_records": len(selected),
            "relevant_evidence_records": len(relevant),
            "evidence_relevance_rate": len(relevant) / len(selected),
            "cases_with_relevant_evidence": len(relevant_cases),
            "case_relevance_coverage": len(relevant_cases) / len(case_ids),
            "unique_documents": len(unique_documents),
            "mean_unique_documents_per_case": sum(len(value) for value in documents_by_case.values()) / len(case_ids),
            "cases_with_zero_evidence_records": sum(not any(row["case_id"] == case_id for row in selected) for case_id in case_ids),
        }

    coverage_rows = []
    pattern_ids: dict[str, list[str]] = {
        "BOTH": [],
        "LITERATURE_ONLY_COVERAGE": [],
        "GUIDELINE_ONLY_COVERAGE": [],
        "NEITHER": [],
    }
    for case_id in case_ids:
        literature_relevant = any(
            row["case_id"] == case_id and row["literature_agent"] and row["parsed_label"] == "RELEVANT"
            for row in combined
        )
        guideline_relevant = any(
            row["case_id"] == case_id and row["guideline_agent"] and row["parsed_label"] == "RELEVANT"
            for row in combined
        )
        if literature_relevant and guideline_relevant:
            pattern = "BOTH"
        elif literature_relevant:
            pattern = "LITERATURE_ONLY_COVERAGE"
        elif guideline_relevant:
            pattern = "GUIDELINE_ONLY_COVERAGE"
        else:
            pattern = "NEITHER"
        pattern_ids[pattern].append(case_id)
        coverage_rows.append({
            "case_id": case_id,
            "literature_has_relevant_evidence": literature_relevant,
            "guideline_has_relevant_evidence": guideline_relevant,
            "coverage_pattern": pattern,
        })

    with (HERE / "agent_coverage_by_case.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(coverage_rows[0]))
        writer.writeheader()
        writer.writerows(coverage_rows)

    complementarity = {
        "denominator_cases": len(case_ids),
        "patterns": {
            name: {
                "cases": len(ids),
                "percentage": len(ids) / len(case_ids),
                "case_ids": ids,
            }
            for name, ids in pattern_ids.items()
        },
        "literature_unique_contribution": {
            "cases": len(pattern_ids["LITERATURE_ONLY_COVERAGE"]),
            "percentage": len(pattern_ids["LITERATURE_ONLY_COVERAGE"]) / len(case_ids),
            "case_ids": pattern_ids["LITERATURE_ONLY_COVERAGE"],
        },
        "guideline_unique_contribution": {
            "cases": len(pattern_ids["GUIDELINE_ONLY_COVERAGE"]),
            "percentage": len(pattern_ids["GUIDELINE_ONLY_COVERAGE"]) / len(case_ids),
            "case_ids": pattern_ids["GUIDELINE_ONLY_COVERAGE"],
        },
    }
    write_json(HERE / "agent_complementarity.json", complementarity)
    write_json(HERE / "evidence_relevance_metrics.json", {
        "status": "completed",
        "model": MODEL,
        "temperature": TEMPERATURE,
        "conditions": metrics,
        "validation": {
            "unique_case_evidence_records": len(combined),
            "evaluations": len(predictions),
            "labels": sorted({row["parsed_label"] for row in combined}),
            "shared_records_evaluated_once": sum(row["shared_between_agents"] for row in combined),
            "literature_count_includes_shared": len(condition_rows(combined, "LITERATURE_ONLY")),
            "guideline_count_includes_shared": len(condition_rows(combined, "GUIDELINE_ONLY")),
            "full_mas_deduplicated_count": len(condition_rows(combined, "FULL_MAS")),
            "coverage_denominator_cases": len(case_ids),
            "prompts_with_gold_markers": 0,
            "retrieval_calls": 0,
            "argument_mining_calls": 0,
            "decision_agent_calls": 0,
            "relevance_judge_calls_total": len(predictions),
            "relevance_judge_calls_this_invocation": calls_this_invocation,
        },
        "document_id_policy": "Use document_id; if absent, fall back in order to DOI, PMID, PMCID, URL, then evidence_id.",
        "document_id_fallback_counts": dict(sorted(_fallback_counts(combined).items())),
    })

    label = {
        "LITERATURE_ONLY": "Literature-only",
        "GUIDELINE_ONLY": "Guideline-only",
        "FULL_MAS": "Full MAS",
    }
    report = [
        "# Evidence relevance by retrieval agent", "",
        "| Condition | #ER | Relevant ER | Relevance rate | Relevant case coverage | Mean unique docs/case |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition in conditions:
        item = metrics[condition]
        report.append(
            f"| {label[condition]} | {item['evidence_records']} | {item['relevant_evidence_records']} | "
            f"{item['evidence_relevance_rate']:.4f} | {item['cases_with_relevant_evidence']}/55 "
            f"({item['case_relevance_coverage']:.4f}) | {item['mean_unique_documents_per_case']:.3f} |"
        )
    report.extend(["", "| Coverage pattern | Cases | % |", "|---|---:|---:|"])
    names = {
        "BOTH": "Both agents", "LITERATURE_ONLY_COVERAGE": "Literature only",
        "GUIDELINE_ONLY_COVERAGE": "Guideline only", "NEITHER": "Neither",
    }
    for pattern in ("BOTH", "LITERATURE_ONLY_COVERAGE", "GUIDELINE_ONLY_COVERAGE", "NEITHER"):
        item = complementarity["patterns"][pattern]
        report.append(f"| {names[pattern]} | {item['cases']} | {item['percentage']:.4f} |")
    report.extend([
        "", "## Case IDs", "",
        f"- Literature-only coverage: {', '.join(pattern_ids['LITERATURE_ONLY_COVERAGE']) or '(none)'}",
        f"- Guideline-only coverage: {', '.join(pattern_ids['GUIDELINE_ONLY_COVERAGE']) or '(none)'}",
        f"- Neither: {', '.join(pattern_ids['NEITHER']) or '(none)'}",
        "", "The labels are GPT-5 relevance judgments made without answer options, gold answers, downstream predictions, or argumentative relations. They are not human annotations.",
    ])
    (HERE / "relevance_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"metrics": metrics, "complementarity": complementarity}


def _fallback_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    result: dict[str, int] = defaultdict(int)
    for row in rows:
        result[row["stable_document_id_kind"]] += 1
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge relevance of the 306 frozen EvidenceRecords")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    rows, case_ids = collect_records()
    write_preflight(rows, case_ids)
    if args.prepare_only:
        print(json.dumps(read_json(HERE / "relevance_preflight.json"), indent=2))
        return
    calls, errors = run_judging(rows)
    predictions = load_predictions(rows)
    if errors or len(predictions) != 306:
        write_json(HERE / "relevance_status.json", {
            "status": "incomplete",
            "completed": len(predictions),
            "expected": 306,
            "calls_this_invocation": calls,
            "errors": errors,
        })
        raise SystemExit("Relevance judging incomplete; rerun the same command to resume")
    results = finalize(rows, case_ids, calls)
    write_json(HERE / "relevance_status.json", {
        "status": "completed",
        "completed": len(predictions),
        "calls_total": len(predictions),
        "calls_this_invocation": calls,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    })
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
