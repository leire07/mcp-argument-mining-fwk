from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from .common import (
        APPLICABILITY_COLUMN,
        AUTONOMY_COLUMN,
        AUTONOMY_LABELS,
        CONTEXT_REASON_COLUMN,
        CONTEXT_REASONS,
        HUMAN_APPLICABILITY_LABELS,
        HUMAN_STANCE_LABELS,
        read_csv,
        stance_column,
        write_json,
    )
except ImportError:
    from common import (
        APPLICABILITY_COLUMN,
        AUTONOMY_COLUMN,
        AUTONOMY_LABELS,
        CONTEXT_REASON_COLUMN,
        CONTEXT_REASONS,
        HUMAN_APPLICABILITY_LABELS,
        HUMAN_STANCE_LABELS,
        read_csv,
        stance_column,
        write_json,
    )


REPORT_HEADER = "Piloto diagnóstico dirigido; no es una estimación general de rendimiento."


def _unique(rows: list[dict[str, str]], label: str) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        identifier = row.get("item_id", "").strip()
        if not identifier:
            raise ValueError(f"{label}: blank item_id")
        if identifier in result:
            raise ValueError(f"{label}: duplicate item_id {identifier}")
        result[identifier] = row
    return result


def _validate_autonomy(
    rows: dict[str, dict[str, str]],
    expected_ids: set[str],
    label: str,
) -> None:
    if set(rows) != expected_ids:
        raise ValueError(f"{label}: item identifiers do not match the expected set")
    for identifier, row in rows.items():
        autonomy = row.get(AUTONOMY_COLUMN, "").strip()
        reason = row.get(CONTEXT_REASON_COLUMN, "").strip()
        if autonomy not in AUTONOMY_LABELS:
            raise ValueError(f"{label}/{identifier}: invalid or blank autonomy label")
        if reason not in CONTEXT_REASONS:
            raise ValueError(f"{label}/{identifier}: invalid context reason")
        if autonomy == "NECESITA_CONTEXTO" and not reason:
            raise ValueError(f"{label}/{identifier}: context reason is required")
        if autonomy != "NECESITA_CONTEXTO" and reason:
            raise ValueError(f"{label}/{identifier}: context reason only applies to NECESITA_CONTEXTO")


def _option_numbers(key_row: dict[str, str]) -> list[int]:
    return [
        option_number for option_number in range(1, 6)
        if key_row.get(f"pred_stance_opt{option_number}", "").strip()
    ]


def _validate_relations(
    rows: dict[str, dict[str, str]],
    key: dict[str, dict[str, str]],
    expected_ids: set[str],
    label: str,
) -> None:
    if set(rows) != expected_ids:
        raise ValueError(f"{label}: item identifiers do not match the expected set")
    for identifier in expected_ids:
        if key[identifier]["item_type"] != "external":
            continue
        applicability = rows[identifier].get(APPLICABILITY_COLUMN, "").strip()
        if applicability not in HUMAN_APPLICABILITY_LABELS:
            raise ValueError(f"{label}/{identifier}: invalid or blank applicability label")
        for option_number in _option_numbers(key[identifier]):
            stance = rows[identifier].get(stance_column(option_number), "").strip()
            if stance not in HUMAN_STANCE_LABELS:
                raise ValueError(
                    f"{label}/{identifier}/option {option_number}: invalid or blank stance label"
                )


def _matrix(pairs: list[tuple[str, str]], labels: list[str]) -> dict[str, dict[str, int]]:
    matrix = {human: {agent: 0 for agent in labels} for human in labels}
    for human, agent in pairs:
        matrix[human][agent] += 1
    return matrix


def _counts_by_case(records: list[dict[str, str]], field: str) -> dict[str, dict[str, int]]:
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        grouped[record["case_id"]][record[field]] += 1
    return {case_id: dict(sorted(counts.items())) for case_id, counts in sorted(grouped.items())}


def _agreement(
    main: dict[str, dict[str, str]],
    repeated: dict[str, dict[str, str]],
    key: dict[str, dict[str, str]],
) -> dict[str, Any]:
    discrepancies: list[dict[str, Any]] = []

    def compare(judgment: str, values: list[tuple[str, str, str]]) -> dict[str, Any]:
        matches = 0
        for identifier, first, second in values:
            if first == second:
                matches += 1
            else:
                discrepancies.append({
                    "item_id": identifier,
                    "judgment": judgment,
                    "first": first,
                    "reannotation": second,
                })
        return {
            "judgments": len(values),
            "matches": matches,
            "match_rate": matches / len(values) if values else None,
        }

    autonomy_values = [
        (identifier, main[identifier][AUTONOMY_COLUMN].strip(), row[AUTONOMY_COLUMN].strip())
        for identifier, row in repeated.items()
    ]
    applicability_values = [
        (identifier, main[identifier][APPLICABILITY_COLUMN].strip(), row[APPLICABILITY_COLUMN].strip())
        for identifier, row in repeated.items()
    ]
    stance_values = []
    for identifier, row in repeated.items():
        for option_number in _option_numbers(key[identifier]):
            column = stance_column(option_number)
            stance_values.append((
                f"{identifier}:opt{option_number}",
                main[identifier][column].strip(),
                row[column].strip(),
            ))
    return {
        "autonomy": compare("autonomy", autonomy_values),
        "applicability": compare("applicability", applicability_values),
        "stance": compare("stance", stance_values),
        "discrepancies": discrepancies,
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Resultados del piloto E-B",
        "",
        f"**{REPORT_HEADER}**",
        "",
        "## Cobertura",
        "",
        f"- Proposiciones anotadas: {report['coverage']['items']}",
        f"- Afirmaciones externas: {report['coverage']['external_items']}",
        f"- Proposiciones clínicas: {report['coverage']['clinical_items']}",
        f"- Pares opción-afirmación: {report['coverage']['stance_pairs']}",
        "",
        "## Resultados descriptivos",
        "",
        "Los recuentos completos por clase y caso, las matrices de confusión y las discrepancias de reanotación están en `score_report.json`.",
        "",
        f"- NO_SE en aplicabilidad: {report['no_se']['applicability']['count']}/{report['no_se']['applicability']['total']}",
        f"- NO_SE en postura: {report['no_se']['stance']['count']}/{report['no_se']['stance']['total']}",
        f"- Coincidencia de autonomía en reanotación: {report['intra_annotator']['autonomy']['matches']}/{report['intra_annotator']['autonomy']['judgments']}",
        f"- Coincidencia de aplicabilidad en reanotación: {report['intra_annotator']['applicability']['matches']}/{report['intra_annotator']['applicability']['judgments']}",
        f"- Coincidencia de postura en reanotación: {report['intra_annotator']['stance']['matches']}/{report['intra_annotator']['stance']['judgments']}",
        "",
        "Estos valores describen únicamente la muestra dirigida de seis casos.",
    ]
    return "\n".join(lines) + "\n"


def score_pilot(
    autonomy_path: Path,
    relations_path: Path,
    key_path: Path,
    reannotation_autonomy_path: Path,
    reannotation_relations_path: Path,
    output: Path,
) -> dict[str, Any]:
    key = _unique(read_csv(key_path), "sample_key")
    autonomy = _unique(read_csv(autonomy_path), "autonomy")
    relations = _unique(read_csv(relations_path), "relations")
    re_autonomy = _unique(read_csv(reannotation_autonomy_path), "reannotation autonomy")
    re_relations = _unique(read_csv(reannotation_relations_path), "reannotation relations")

    all_ids = set(key)
    external_ids = {identifier for identifier, row in key.items() if row["item_type"] == "external"}
    clinical_ids = all_ids - external_ids
    repeated_ids = set(re_autonomy)
    if len(all_ids) != 47 or len(external_ids) != 30 or len(clinical_ids) != 17:
        raise ValueError("Sample key must contain 30 external and 17 clinical items")
    if len(repeated_ids) != 12 or set(re_relations) != repeated_ids or not repeated_ids <= external_ids:
        raise ValueError("Reannotation files must contain the same 12 external items")
    _validate_autonomy(autonomy, all_ids, "autonomy")
    _validate_relations(relations, key, all_ids, "relations")
    _validate_autonomy(re_autonomy, repeated_ids, "reannotation autonomy")
    _validate_relations(re_relations, key, repeated_ids, "reannotation relations")

    agent_app_records: list[dict[str, str]] = []
    human_app_records: list[dict[str, str]] = []
    agent_stance_records: list[dict[str, str]] = []
    human_stance_records: list[dict[str, str]] = []
    app_pairs: list[tuple[str, str]] = []
    stance_pairs: list[tuple[str, str]] = []
    app_no_se = 0
    stance_no_se = 0
    for identifier in sorted(external_ids):
        case_id = key[identifier]["case_id"]
        human_app = relations[identifier][APPLICABILITY_COLUMN].strip()
        agent_app = key[identifier]["pred_applicability"].strip()
        agent_app_records.append({"case_id": case_id, "label": agent_app})
        human_app_records.append({"case_id": case_id, "label": human_app})
        if human_app == "NO_SE":
            app_no_se += 1
        else:
            app_pairs.append((human_app, agent_app))
        for option_number in _option_numbers(key[identifier]):
            human_stance = relations[identifier][stance_column(option_number)].strip()
            agent_stance = key[identifier][f"pred_stance_opt{option_number}"].strip()
            agent_stance_records.append({"case_id": case_id, "label": agent_stance})
            human_stance_records.append({"case_id": case_id, "label": human_stance})
            if human_stance == "NO_SE":
                stance_no_se += 1
            else:
                stance_pairs.append((human_stance, agent_stance))

    autonomy_records = [
        {
            "item_type": key[identifier]["item_type"],
            "autonomy": row[AUTONOMY_COLUMN].strip(),
            "reason": row[CONTEXT_REASON_COLUMN].strip(),
        }
        for identifier, row in autonomy.items()
    ]
    autonomy_summary: dict[str, Any] = {}
    for item_type in ("external", "clinical"):
        subset = [record for record in autonomy_records if record["item_type"] == item_type]
        autonomy_summary[item_type] = {
            "autonomy_counts": dict(Counter(record["autonomy"] for record in subset)),
            "context_reason_counts": dict(Counter(
                record["reason"] for record in subset if record["reason"]
            )),
        }

    agreement_main = {
        identifier: {**autonomy[identifier], **relations[identifier]}
        for identifier in repeated_ids
    }
    agreement_repeat = {
        identifier: {**re_autonomy[identifier], **re_relations[identifier]}
        for identifier in repeated_ids
    }
    report = {
        "header": REPORT_HEADER,
        "coverage": {
            "items": len(all_ids),
            "external_items": len(external_ids),
            "clinical_items": len(clinical_ids),
            "stance_pairs": len(agent_stance_records),
            "reannotation_items": len(repeated_ids),
        },
        "agent_counts": {
            "applicability": dict(Counter(record["label"] for record in agent_app_records)),
            "stance": dict(Counter(record["label"] for record in agent_stance_records)),
            "applicability_by_case": _counts_by_case(agent_app_records, "label"),
            "stance_by_case": _counts_by_case(agent_stance_records, "label"),
        },
        "human_counts": {
            "applicability": dict(Counter(record["label"] for record in human_app_records)),
            "stance": dict(Counter(record["label"] for record in human_stance_records)),
            "applicability_by_case": _counts_by_case(human_app_records, "label"),
            "stance_by_case": _counts_by_case(human_stance_records, "label"),
        },
        "confusion_matrices_excluding_no_se": {
            "applicability_human_rows_agent_columns": _matrix(
                app_pairs, ["APLICA", "PARCIAL", "NO_APLICA"]
            ),
            "stance_human_rows_agent_columns": _matrix(
                stance_pairs, ["SUPPORT", "ATTACK", "NONE"]
            ),
        },
        "no_se": {
            "applicability": {
                "count": app_no_se,
                "total": len(human_app_records),
                "rate": app_no_se / len(human_app_records),
            },
            "stance": {
                "count": stance_no_se,
                "total": len(human_stance_records),
                "rate": stance_no_se / len(human_stance_records),
            },
        },
        "autonomy": autonomy_summary,
        "intra_annotator": _agreement(agreement_main, agreement_repeat, key),
        "interpretation_limit": "Resultados descriptivos de una muestra dirigida de seis casos; no permiten generalización.",
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "score_report.json", report)
    (output / "score_report.md").write_text(_markdown(report), encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Score completed E-B pilot annotation files")
    parser.add_argument("--autonomy", type=Path, required=True)
    parser.add_argument("--relations", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--reannotation-autonomy", type=Path, required=True)
    parser.add_argument("--reannotation-relations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = score_pilot(
        args.autonomy,
        args.relations,
        args.key,
        args.reannotation_autonomy,
        args.reannotation_relations,
        args.output,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
