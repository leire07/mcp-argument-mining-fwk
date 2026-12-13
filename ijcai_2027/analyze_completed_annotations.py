from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from .common import (
        APPLICABILITY_COLUMN,
        AUTONOMY_COLUMN,
        CONTEXT_REASON_COLUMN,
        read_csv,
        stance_column,
        write_csv,
        write_json,
    )
except ImportError:
    from common import (
        APPLICABILITY_COLUMN,
        AUTONOMY_COLUMN,
        CONTEXT_REASON_COLUMN,
        read_csv,
        stance_column,
        write_csv,
        write_json,
    )


APP_LABELS = ["APLICA", "PARCIAL", "NO_APLICA"]
STANCE_LABELS = ["SUPPORT", "ATTACK", "NONE"]
AUTONOMY_LABELS = ["AUTONOMA", "NECESITA_CONTEXTO", "FRAGMENTO"]


def _indexed(rows: list[dict[str, str]], name: str) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    for row in rows:
        identifier = row.get("item_id", "")
        if not identifier or identifier in indexed:
            raise ValueError(f"{name}: item_id blank or duplicated: {identifier!r}")
        indexed[identifier] = row
    return indexed


def _validate_against_original(
    completed_path: Path,
    original_path: Path,
    editable: set[str],
) -> dict[str, Any]:
    completed_rows = read_csv(completed_path)
    original_rows = read_csv(original_path)
    completed = _indexed(completed_rows, completed_path.name)
    original = _indexed(original_rows, original_path.name)
    completed_headers = list(completed_rows[0])
    original_headers = list(original_rows[0])
    if completed_headers != original_headers:
        raise ValueError(f"{completed_path.name}: headers differ from the original blind CSV")
    if set(completed) != set(original):
        missing = sorted(set(original) - set(completed))
        extra = sorted(set(completed) - set(original))
        raise ValueError(f"{completed_path.name}: item_id mismatch; missing={missing}, extra={extra}")
    immutable = set(original_headers) - editable
    changed = []
    for identifier in original:
        for field in immutable:
            if completed[identifier][field] != original[identifier][field]:
                changed.append({"item_id": identifier, "field": field})
    if changed:
        raise ValueError(f"{completed_path.name}: original content changed: {changed[:5]}")
    return {
        "file": completed_path.name,
        "rows": len(completed),
        "headers_exact": True,
        "item_ids_exact": True,
        "immutable_content_exact": True,
    }


def _matrix(pairs: list[tuple[str, str]], labels: list[str]) -> dict[str, dict[str, int]]:
    result = {human: {agent: 0 for agent in labels} for human in labels}
    for human, agent in pairs:
        result[human][agent] += 1
    return result


def _binary_counts(pairs: list[tuple[str, str]], label: str) -> dict[str, int]:
    return {
        "coincidencia_positiva": sum(h == label and a == label for h, a in pairs),
        "falso_positivo": sum(h != label and a == label for h, a in pairs),
        "falso_negativo": sum(h == label and a != label for h, a in pairs),
        "coincidencia_negativa": sum(h != label and a != label for h, a in pairs),
    }


def _agreement(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    matches = sum(first == second for first, second in pairs)
    return {
        "judgments": len(pairs),
        "matches": matches,
        "disagreements": len(pairs) - matches,
        "match_fraction": matches / len(pairs) if pairs else None,
    }


def _option_numbers(key_row: dict[str, str]) -> list[int]:
    return [
        number for number in range(1, 6)
        if key_row.get(f"pred_stance_opt{number}", "")
    ]


def _disagreement_row(
    kind: str,
    identifier: str,
    key_row: dict[str, str],
    relation_row: dict[str, str],
    field: str,
    first: str,
    second: str,
    option_number: int | None = None,
    model_justification: str = "",
) -> dict[str, Any]:
    return {
        "comparison": kind,
        "item_id": identifier,
        "case_id": key_row["case_id"],
        "field": field,
        "proposition_text": key_row["proposition_text"],
        "source_passage_marked": key_row["source_passage_marked"],
        "option_number": option_number or "",
        "option_text": relation_row.get(f"option{option_number}_text", "") if option_number else "",
        "first_label": first,
        "second_label": second,
        "model_justification": model_justification,
    }


def _markdown(report: dict[str, Any], agent_examples: list[dict[str, Any]], human_examples: list[dict[str, Any]]) -> str:
    app = report["agent_human"]["applicability"]
    stance = report["agent_human"]["stance"]
    intra = report["human_reannotation"]
    lines = [
        "# Informe diagnóstico del piloto E-B",
        "",
        "**Muestra dirigida de seis casos. Estos resultados no estiman precisión, recall ni rendimiento general.**",
        "",
        "## Primera anotación humana frente a GPT-5",
        "",
        f"- Aplicabilidad: {app['agreement']['matches']}/{app['agreement']['judgments']} coincidencias.",
        f"- Postura por par afirmación-opción: {stance['agreement']['matches']}/{stance['agreement']['judgments']} coincidencias.",
        f"- SUPPORT: {stance['one_vs_rest']['SUPPORT']['coincidencia_positiva']} coincidencias positivas, {stance['one_vs_rest']['SUPPORT']['falso_positivo']} falsos positivos y {stance['one_vs_rest']['SUPPORT']['falso_negativo']} falsos negativos.",
        f"- ATTACK: {stance['one_vs_rest']['ATTACK']['coincidencia_positiva']} coincidencias positivas, {stance['one_vs_rest']['ATTACK']['falso_positivo']} falsos positivos y {stance['one_vs_rest']['ATTACK']['falso_negativo']} falsos negativos.",
        "",
        "### Matriz de aplicabilidad",
        "",
        "Filas humanas; columnas GPT-5.",
        "",
        "| Humana \\ GPT-5 | APLICA | PARCIAL | NO_APLICA |",
        "|---|---:|---:|---:|",
    ]
    for label in APP_LABELS:
        row = app["confusion_matrix"][label]
        lines.append(f"| {label} | {row['APLICA']} | {row['PARCIAL']} | {row['NO_APLICA']} |")
    lines.extend([
        "",
        "### Matriz de postura",
        "",
        "Filas humanas; columnas GPT-5.",
        "",
        "| Humana \\ GPT-5 | SUPPORT | ATTACK | NONE |",
        "|---|---:|---:|---:|",
    ])
    for label in STANCE_LABELS:
        row = stance["confusion_matrix"][label]
        lines.append(f"| {label} | {row['SUPPORT']} | {row['ATTACK']} | {row['NONE']} |")
    lines.extend([
        "",
        "## Consistencia entre anotaciones humanas",
        "",
        f"- Autonomía: {intra['autonomy']['matches']}/{intra['autonomy']['judgments']} coincidencias.",
        f"- Razón de contexto: {intra['context_reason']['matches']}/{intra['context_reason']['judgments']} coincidencias exactas.",
        f"- Aplicabilidad: {intra['applicability']['matches']}/{intra['applicability']['judgments']} coincidencias.",
        f"- Postura: {intra['stance']['matches']}/{intra['stance']['judgments']} coincidencias.",
        "",
        "Las dos pasadas se mantienen separadas y no se ha creado una etiqueta humana fusionada.",
        "",
        "## Ejemplos para revisión científica",
        "",
    ])
    for row in (agent_examples[:4] + human_examples[:4]):
        option = f"; opción {row['option_number']}: {row['option_text']}" if row["option_number"] else ""
        lines.append(
            f"- `{row['comparison']}` `{row['item_id']}` ({row['field']}): "
            f"{row['first_label']} → {row['second_label']}{option}. "
            f"Evidencia: {row['proposition_text']}"
        )
    lines.extend([
        "",
        "Los CSV de discrepancias contienen todos los casos, el pasaje fuente y la opción correspondiente.",
        "",
        "Las predicciones del modelo no se han usado para modificar las etiquetas humanas.",
    ])
    return "\n".join(lines) + "\n"


def analyze(
    incoming: Path,
    original: Path,
    output: Path,
) -> dict[str, Any]:
    paths = {
        "autonomy": (incoming / "pilot_autonomy_completed.csv", original / "annotation_autonomy_blind.csv"),
        "relations": (incoming / "pilot_relations_completed.csv", original / "annotation_blind.csv"),
        "reautonomy": (incoming / "pilot_reannotation_autonomy_completed.csv", original / "annotation_reannotation_autonomy_blind.csv"),
        "rerelations": (incoming / "pilot_reannotation_relations_completed.csv", original / "annotation_reannotation_blind.csv"),
    }
    validation = []
    autonomy_editable = {AUTONOMY_COLUMN, CONTEXT_REASON_COLUMN, "annotation_comment"}
    relation_editable = {
        APPLICABILITY_COLUMN, "annotation_comment", *[stance_column(i) for i in range(1, 6)]
    }
    for name, (completed, blind) in paths.items():
        validation.append(_validate_against_original(
            completed,
            blind,
            autonomy_editable if "autonomy" in name else relation_editable,
        ))

    autonomy = _indexed(read_csv(paths["autonomy"][0]), "autonomy")
    relations = _indexed(read_csv(paths["relations"][0]), "relations")
    reautonomy = _indexed(read_csv(paths["reautonomy"][0]), "reautonomy")
    rerelations = _indexed(read_csv(paths["rerelations"][0]), "rerelations")
    key = _indexed(read_csv(original / "sample_key.csv"), "sample_key")
    if set(autonomy) != set(relations) or set(autonomy) != set(key):
        raise ValueError("First-pass autonomy, relations, and sample key item_id sets differ")
    if set(reautonomy) != set(rerelations) or not set(reautonomy) <= set(key):
        raise ValueError("Reannotation item_id sets differ or contain unknown items")

    external_ids = [identifier for identifier, row in key.items() if row["item_type"] == "external"]
    app_pairs: list[tuple[str, str]] = []
    stance_pairs: list[tuple[str, str]] = []
    agent_disagreements: list[dict[str, Any]] = []
    for identifier in external_ids:
        key_row = key[identifier]
        relation = relations[identifier]
        human_app = relation[APPLICABILITY_COLUMN]
        agent_app = key_row["pred_applicability"]
        if human_app != "NO_SE":
            app_pairs.append((human_app, agent_app))
        if human_app != agent_app:
            agent_disagreements.append(_disagreement_row(
                "human_first_vs_gpt5", identifier, key_row, relation,
                "applicability", human_app, agent_app,
            ))
        for option_number in _option_numbers(key_row):
            human_stance = relation[stance_column(option_number)]
            agent_stance = key_row[f"pred_stance_opt{option_number}"]
            if human_stance != "NO_SE":
                stance_pairs.append((human_stance, agent_stance))
            if human_stance != agent_stance:
                agent_disagreements.append(_disagreement_row(
                    "human_first_vs_gpt5", identifier, key_row, relation,
                    f"stance_opt{option_number}", human_stance, agent_stance,
                    option_number, key_row[f"pred_justification_opt{option_number}"],
                ))

    autonomy_pairs = [
        (autonomy[identifier][AUTONOMY_COLUMN], reautonomy[identifier][AUTONOMY_COLUMN])
        for identifier in reautonomy
    ]
    context_pairs = [
        (autonomy[identifier][CONTEXT_REASON_COLUMN], reautonomy[identifier][CONTEXT_REASON_COLUMN])
        for identifier in reautonomy
    ]
    re_app_pairs = [
        (relations[identifier][APPLICABILITY_COLUMN], rerelations[identifier][APPLICABILITY_COLUMN])
        for identifier in rerelations
    ]
    re_stance_pairs: list[tuple[str, str]] = []
    human_disagreements: list[dict[str, Any]] = []
    calculated_discrepancies: set[tuple[str, str, str, str]] = set()
    for identifier in reautonomy:
        key_row = key[identifier]
        relation = relations[identifier]
        first = autonomy[identifier][AUTONOMY_COLUMN]
        second = reautonomy[identifier][AUTONOMY_COLUMN]
        if first != second:
            calculated_discrepancies.add((identifier, "autonomy", first, second))
            human_disagreements.append(_disagreement_row(
                "human_first_vs_reannotation", identifier, key_row, relation,
                "autonomy", first, second,
            ))
        first_reason = autonomy[identifier][CONTEXT_REASON_COLUMN]
        second_reason = reautonomy[identifier][CONTEXT_REASON_COLUMN]
        if first_reason != second_reason:
            human_disagreements.append(_disagreement_row(
                "human_first_vs_reannotation", identifier, key_row, relation,
                "context_reason", first_reason, second_reason,
            ))
    for identifier in rerelations:
        key_row = key[identifier]
        relation = relations[identifier]
        first_app = relation[APPLICABILITY_COLUMN]
        second_app = rerelations[identifier][APPLICABILITY_COLUMN]
        if first_app != second_app:
            calculated_discrepancies.add((identifier, "applicability", first_app, second_app))
            human_disagreements.append(_disagreement_row(
                "human_first_vs_reannotation", identifier, key_row, relation,
                "applicability", first_app, second_app,
            ))
        for option_number in _option_numbers(key_row):
            field = f"stance_opt{option_number}"
            first = relation[stance_column(option_number)]
            second = rerelations[identifier][stance_column(option_number)]
            re_stance_pairs.append((first, second))
            if first != second:
                calculated_discrepancies.add((identifier, field, first, second))
                human_disagreements.append(_disagreement_row(
                    "human_first_vs_reannotation", identifier, key_row, relation,
                    field, first, second, option_number,
                ))

    supplied_rows = read_csv(incoming / "pilot_discrepancias_entre_pasadas.csv")
    supplied_discrepancies = {
        (row["item_id"], row["campo"], row["primera"], row["segunda"])
        for row in supplied_rows
    }
    discrepancy_validation = {
        "supplied_rows": len(supplied_rows),
        "calculated_judgment_changes": len(calculated_discrepancies),
        "matches_calculated_judgment_changes": supplied_discrepancies == calculated_discrepancies,
        "missing_from_supplied": [list(row) for row in sorted(calculated_discrepancies - supplied_discrepancies)],
        "extra_in_supplied": [list(row) for row in sorted(supplied_discrepancies - calculated_discrepancies)],
        "context_reason_changes_reported_separately": sum(
            first != second for first, second in context_pairs
        ),
    }

    report = {
        "header": "Diagnóstico dirigido de seis casos; no es una estimación general de precisión o recall.",
        "input_validation": {
            "files": validation,
            "first_pass_items": len(key),
            "external_items": len(external_ids),
            "clinical_items": len(key) - len(external_ids),
            "reannotation_items": len(reautonomy),
            "supplied_discrepancy_file": discrepancy_validation,
        },
        "agent_human": {
            "comparison": "GPT-5 frente exclusivamente a la primera anotación humana",
            "applicability": {
                "agreement": _agreement(app_pairs),
                "confusion_matrix": _matrix(app_pairs, APP_LABELS),
                "one_vs_rest": {label: _binary_counts(app_pairs, label) for label in APP_LABELS},
                "human_counts": dict(Counter(h for h, _ in app_pairs)),
                "agent_counts": dict(Counter(a for _, a in app_pairs)),
            },
            "stance": {
                "agreement": _agreement(stance_pairs),
                "confusion_matrix": _matrix(stance_pairs, STANCE_LABELS),
                "one_vs_rest": {label: _binary_counts(stance_pairs, label) for label in STANCE_LABELS},
                "human_counts": dict(Counter(h for h, _ in stance_pairs)),
                "agent_counts": dict(Counter(a for _, a in stance_pairs)),
            },
            "disagreement_rows": len(agent_disagreements),
        },
        "human_reannotation": {
            "comparison": "Primera y segunda anotación humanas, mantenidas por separado",
            "autonomy": _agreement(autonomy_pairs),
            "context_reason": _agreement(context_pairs),
            "applicability": _agreement(re_app_pairs),
            "stance": _agreement(re_stance_pairs),
            "disagreement_rows_including_context_reason": len(human_disagreements),
        },
        "label_policy": "No human labels were changed or fused; GPT-5 predictions were used only for comparison.",
    }

    disagreement_headers = [
        "comparison", "item_id", "case_id", "field", "proposition_text",
        "source_passage_marked", "option_number", "option_text", "first_label",
        "second_label", "model_justification",
    ]
    metric_rows = []
    for task, pairs, labels in (
        ("applicability", app_pairs, APP_LABELS),
        ("stance", stance_pairs, STANCE_LABELS),
    ):
        for label in labels:
            metric_rows.append({"task": task, "label": label, **_binary_counts(pairs, label)})
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "analysis_report.json", report)
    (output / "analysis_report.md").write_text(
        _markdown(report, agent_disagreements, human_disagreements), encoding="utf-8", newline="\n"
    )
    write_csv(output / "agent_human_disagreements.csv", disagreement_headers, agent_disagreements)
    write_csv(output / "human_reannotation_disagreements.csv", disagreement_headers, human_disagreements)
    write_csv(
        output / "false_positive_negative_counts.csv",
        ["task", "label", "coincidencia_positiva", "falso_positivo", "falso_negativo", "coincidencia_negativa"],
        metric_rows,
    )
    write_json(output / "input_validation.json", report["input_validation"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze completed E-B pilot annotations")
    parser.add_argument("--incoming", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.incoming, args.original, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
