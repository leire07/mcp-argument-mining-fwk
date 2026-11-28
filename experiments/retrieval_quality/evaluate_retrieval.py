"""Validate manual retrieval annotations and compute retrieval-quality metrics.

This script uses only Python's standard library. It never reads clinical gold
answers and never calls retrieval services or language models.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


HERE = Path(__file__).resolve().parent
REQUIRED_COLUMNS = (
    "case_id",
    "evidence_id",
    "source",
    "source_type",
    "document_id",
    "title",
    "retrieval_query",
    "retrieved_by",
    "passage_text",
    "relevance_label",
    "usefulness_label",
    "annotation_notes",
)


class AnnotationError(ValueError):
    """Raised when annotations cannot be evaluated safely."""


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _mean(total: int, denominator: int) -> float | None:
    return total / denominator if denominator else None


def _format_metric(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def _read_manifest(path: Path) -> tuple[list[str], dict[str, int]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise AnnotationError(f"Selection manifest not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise AnnotationError(f"Invalid JSON selection manifest: {path}: {exc}") from exc

    case_ids = data.get("selected_case_ids")
    if not isinstance(case_ids, list) or not case_ids or not all(isinstance(x, str) for x in case_ids):
        raise AnnotationError("selection_manifest.json must contain a non-empty selected_case_ids list")
    if len(case_ids) != len(set(case_ids)):
        raise AnnotationError("selection_manifest.json contains duplicate selected case IDs")

    expected_counts: dict[str, int] = {}
    for item in data.get("selected_cases", []):
        if not isinstance(item, dict):
            continue
        case_id = item.get("case_id")
        count = item.get("evidence_record_count")
        if isinstance(case_id, str) and isinstance(count, int):
            expected_counts[case_id] = count
    return case_ids, expected_counts


def _read_and_validate_annotations(
    path: Path,
    selected_case_ids: list[str],
    expected_counts: dict[str, int],
) -> list[dict[str, Any]]:
    try:
        handle = path.open("r", encoding="utf-8-sig", newline="")
    except FileNotFoundError as exc:
        raise AnnotationError(f"Annotation CSV not found: {path}") from exc

    with handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing_columns = [name for name in REQUIRED_COLUMNS if name not in fieldnames]
        if missing_columns:
            raise AnnotationError("Missing required CSV columns: " + ", ".join(missing_columns))
        raw_rows = list(reader)

    if not raw_rows:
        raise AnnotationError("The annotation CSV contains no EvidenceRecords")

    selected = set(selected_case_ids)
    seen: set[tuple[str, str]] = set()
    duplicate_keys: list[str] = []
    missing_labels: list[int] = []
    invalid_relevance: list[str] = []
    invalid_usefulness: list[str] = []
    unexpected_cases: set[str] = set()
    observed_counts: dict[str, int] = defaultdict(int)
    rows: list[dict[str, Any]] = []

    for line_number, row in enumerate(raw_rows, start=2):
        case_id = (row.get("case_id") or "").strip()
        evidence_id = (row.get("evidence_id") or "").strip()
        key = (case_id, evidence_id)
        if key in seen:
            duplicate_keys.append(f"line {line_number}: {case_id} + {evidence_id}")
        seen.add(key)
        observed_counts[case_id] += 1
        if case_id not in selected:
            unexpected_cases.add(case_id)

        relevance_raw = (row.get("relevance_label") or "").strip()
        usefulness_raw = (row.get("usefulness_label") or "").strip()
        if not relevance_raw or not usefulness_raw:
            missing_labels.append(line_number)
            continue
        if relevance_raw not in {"0", "1", "2"}:
            invalid_relevance.append(f"line {line_number}: {relevance_raw!r}")
        if usefulness_raw not in {"0", "1"}:
            invalid_usefulness.append(f"line {line_number}: {usefulness_raw!r}")
        if relevance_raw in {"0", "1", "2"} and usefulness_raw in {"0", "1"}:
            parsed = dict(row)
            parsed["case_id"] = case_id
            parsed["evidence_id"] = evidence_id
            parsed["relevance_label"] = int(relevance_raw)
            parsed["usefulness_label"] = int(usefulness_raw)
            rows.append(parsed)

    errors: list[str] = []
    if missing_labels:
        preview = ", ".join(map(str, missing_labels[:20]))
        suffix = "..." if len(missing_labels) > 20 else ""
        errors.append(f"missing relevance/usefulness labels on CSV lines: {preview}{suffix}")
    if invalid_relevance:
        errors.append("relevance_label must be one of {0,1,2}: " + "; ".join(invalid_relevance[:20]))
    if invalid_usefulness:
        errors.append("usefulness_label must be one of {0,1}: " + "; ".join(invalid_usefulness[:20]))
    if duplicate_keys:
        errors.append("duplicate case_id + evidence_id records: " + "; ".join(duplicate_keys[:20]))
    if unexpected_cases:
        errors.append("CSV contains cases outside the selection manifest: " + ", ".join(sorted(unexpected_cases)))
    if expected_counts:
        count_mismatches = [
            f"{case_id}: expected {expected_counts.get(case_id, 0)}, found {observed_counts.get(case_id, 0)}"
            for case_id in selected_case_ids
            if observed_counts.get(case_id, 0) != expected_counts.get(case_id, 0)
        ]
        if count_mismatches:
            errors.append("EvidenceRecord counts differ from the frozen manifest: " + "; ".join(count_mismatches))
    if errors:
        raise AnnotationError("Invalid retrieval annotations:\n- " + "\n- ".join(errors))
    return rows


def _summarize_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    materialized = list(rows)
    total = len(materialized)
    relevant = sum(row["relevance_label"] == 2 for row in materialized)
    partial = sum(row["relevance_label"] == 1 for row in materialized)
    irrelevant = sum(row["relevance_label"] == 0 for row in materialized)
    useful = sum(row["usefulness_label"] == 1 for row in materialized)
    return {
        "n_records": total,
        "relevant": relevant,
        "partial": partial,
        "irrelevant": irrelevant,
        "useful": useful,
        "strict_relevance_precision": _rate(relevant, total),
        "broad_relevance_rate": _rate(relevant + partial, total),
        "useful_evidence_rate": _rate(useful, total),
    }


def _agent_names(value: str) -> list[str]:
    names = [item.strip() for item in value.split("|") if item.strip()]
    return names or ["(missing)"]


def evaluate(rows: list[dict[str, Any]], selected_case_ids: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    by_case: dict[str, list[dict[str, Any]]] = {case_id: [] for case_id in selected_case_ids}
    by_source: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_agent: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        by_case[row["case_id"]].append(row)
        by_source[((row.get("source") or "").strip(), (row.get("source_type") or "").strip())].append(row)
        for agent in _agent_names(row.get("retrieved_by") or ""):
            by_agent[agent].append(row)

    per_case: list[dict[str, Any]] = []
    for case_id in selected_case_ids:
        summary = _summarize_rows(by_case[case_id])
        per_case.append({"case_id": case_id, **summary})

    per_source: list[dict[str, Any]] = []
    for (source, source_type), source_rows in sorted(by_source.items()):
        summary = _summarize_rows(source_rows)
        per_source.append({"source": source, "source_type": source_type, **summary})

    per_agent: list[dict[str, Any]] = []
    for agent, agent_rows in sorted(by_agent.items()):
        summary = _summarize_rows(agent_rows)
        per_agent.append({"retrieved_by": agent, **summary})

    overall = _summarize_rows(rows)
    n_cases = len(selected_case_ids)
    relevant_cases = sum(item["relevant"] > 0 for item in per_case)
    useful_cases = sum(item["useful"] > 0 for item in per_case)
    metrics = {
        "n_cases_evaluated": n_cases,
        "n_evidence_records_annotated": overall["n_records"],
        "strict_relevance_precision": overall["strict_relevance_precision"],
        "broad_relevance_rate": overall["broad_relevance_rate"],
        "useful_evidence_rate": overall["useful_evidence_rate"],
        "case_relevance_coverage": _rate(relevant_cases, n_cases),
        "case_useful_coverage": _rate(useful_cases, n_cases),
        "mean_relevant_records_per_case": _mean(overall["relevant"], n_cases),
        "mean_useful_records_per_case": _mean(overall["useful"], n_cases),
        "counts": {
            "relevant": overall["relevant"],
            "partial": overall["partial"],
            "irrelevant": overall["irrelevant"],
            "useful": overall["useful"],
            "cases_with_relevant_evidence": relevant_cases,
            "cases_with_useful_evidence": useful_cases,
        },
        "notes": {
            "coverage_denominator_includes_zero_evidence_cases": True,
            "multi_agent_records": "A record is counted once under each retrieved_by value listed in the annotation CSV.",
            "global_exhaustive_retrieval_metric": "Not computed because no exhaustive external evidence gold standard exists.",
        },
    }
    return metrics, per_case, per_source, per_agent


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_outputs(
    output_dir: Path,
    metrics: dict[str, Any],
    per_case: list[dict[str, Any]],
    per_source: list[dict[str, Any]],
    per_agent: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    common_columns = [
        "n_records", "relevant", "partial", "irrelevant", "useful",
        "strict_relevance_precision", "broad_relevance_rate", "useful_evidence_rate",
    ]
    _write_csv(output_dir / "per_case_metrics.csv", per_case, ["case_id", *common_columns])
    _write_csv(output_dir / "per_source_metrics.csv", per_source, ["source", "source_type", *common_columns])
    _write_csv(output_dir / "per_agent_metrics.csv", per_agent, ["retrieved_by", *common_columns])

    lines = [
        "# Retrieval-quality metrics",
        "",
        f"- Cases evaluated: {metrics['n_cases_evaluated']}",
        f"- EvidenceRecords annotated: {metrics['n_evidence_records_annotated']}",
        f"- Strict relevance precision: {_format_metric(metrics['strict_relevance_precision'])}",
        f"- Broad relevance rate: {_format_metric(metrics['broad_relevance_rate'])}",
        f"- Useful evidence rate: {_format_metric(metrics['useful_evidence_rate'])}",
        f"- Case relevance coverage: {_format_metric(metrics['case_relevance_coverage'])}",
        f"- Case useful coverage: {_format_metric(metrics['case_useful_coverage'])}",
        f"- Mean relevant records per case: {_format_metric(metrics['mean_relevant_records_per_case'])}",
        f"- Mean useful records per case: {_format_metric(metrics['mean_useful_records_per_case'])}",
        "",
        "No global exhaustive retrieval metric is reported because the dataset has no exhaustive external evidence gold standard.",
    ]
    (output_dir / "metrics_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate manually annotated EvidenceRecords.")
    parser.add_argument("--input", type=Path, default=HERE / "retrieval_annotation.csv")
    parser.add_argument("--manifest", type=Path, default=HERE / "selection_manifest.json")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        selected_case_ids, expected_counts = _read_manifest(args.manifest)
        rows = _read_and_validate_annotations(args.input, selected_case_ids, expected_counts)
        metrics, per_case, per_source, per_agent = evaluate(rows, selected_case_ids)
        _write_outputs(args.output_dir, metrics, per_case, per_source, per_agent)
    except AnnotationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Evaluated {len(rows)} EvidenceRecords across {len(selected_case_ids)} selected cases.")
    print(f"Outputs written to: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
