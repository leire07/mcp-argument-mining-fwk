from __future__ import annotations

import json
import ast
import csv
from pathlib import Path

from clinical_retrieval.config import Settings

from .agents import build_graph_construction_agent, graph_construction_message
from .models import AgenticArgumentComponent, AgenticArgumentRelation, GraphConstructionOutput, GraphEdge
from .pipeline import _run_agent


def _read_models(path: Path, model):
    return [model.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]


def _validate_edges(edges: list[GraphEdge], components: list[AgenticArgumentComponent]) -> list[GraphEdge]:
    component_ids = {component.component_id for component in components}
    seen: set[tuple[str, str, str]] = set()
    for edge in edges:
        if edge.source_component_id not in component_ids or edge.target_component_id not in component_ids:
            raise ValueError("GraphConstructionAgent returned an unknown component ID")
        if edge.source_component_id == edge.target_component_id:
            raise ValueError("GraphConstructionAgent returned a self-loop")
        key = (edge.source_component_id, edge.target_component_id, edge.relation_type)
        if key in seen:
            raise ValueError("GraphConstructionAgent returned a duplicate edge")
        seen.add(key)
    return edges


async def construct_graph(case_id: str, analysed_text: str,
                           components: list[AgenticArgumentComponent], settings: Settings,
                           demonstrations: list[dict]) -> list[GraphEdge]:
    context = {
        "case_id": case_id,
        "analysed_text": analysed_text,
        "note": "Gold component boundaries and types are supplied to isolate global graph construction; gold relations and labels are hidden.",
    }
    payload = [{
        "component_id": component.component_id,
        "component_type": component.component_type,
        "text": component.text,
    } for component in components]
    raw = await _run_agent(
        build_graph_construction_agent(settings),
        graph_construction_message(context, payload, demonstrations),
        "graph_output",
        max_llm_calls=2,
    )
    parsed = GraphConstructionOutput.model_validate_json(raw) if isinstance(raw, str) else GraphConstructionOutput.model_validate(raw)
    return _validate_edges(parsed.edges, components)


FEWSHOT_SELECTION = {
    "299_104": ("support", "Gold Support showing a reason that strengthens a diagnosis/conclusion."),
    "171_226": ("attack", "Gold Attack showing a contraindicated recommendation."),
    "320_142": ("attack", "Gold Attack showing that a proposed treatment lacks efficacy for the described condition."),
    "467_92": ("attack", "Gold Attack showing that the clinical findings are incompatible with an option."),
    "76_87": ("attack", "Gold Attack showing that the clinical picture rules out an alternative diagnosis."),
}


def load_fewshot_examples(source: Path, evaluation_ids: set[str]) -> tuple[list[dict], list[dict]]:
    if evaluation_ids & set(FEWSHOT_SELECTION):
        raise ValueError("Few-shot demonstration overlaps an evaluation case")
    examples, documentation = [], []
    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = {row["id"]: row for row in csv.DictReader(handle)}
    for case_id, (wanted_label, rationale) in FEWSHOT_SELECTION.items():
        if case_id in evaluation_ids:
            raise ValueError(f"Few-shot leakage detected: {case_id}")
        row = rows.get(case_id)
        if row is None:
            raise ValueError(f"Missing few-shot source case: {case_id}")
        context = "\n".join(" ".join(sentence) for sentence in ast.literal_eval(row["text"]))
        relations = ast.literal_eval(row["relations"])
        selected = next((relation for relation in relations if relation[2].lower() == wanted_label), None)
        if selected is None:
            raise ValueError(f"No {wanted_label} relation in selected case {case_id}")
        source_text, target_text, label = selected
        examples.append({
            "clinical_context": context,
            "argument_a": source_text.strip(),
            "argument_b": target_text.strip(),
            "annotated_relation": f"A -> B [{label.upper()}]",
        })
        documentation.append({
            "case_id": case_id,
            "source_text": source_text.strip(),
            "target_text": target_text.strip(),
            "gold_relation": label,
            "why_selected": rationale,
        })
    return examples, documentation


def _prf(tp: int, predicted: int, gold: int) -> dict:
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"true_positive": tp, "predicted": predicted, "gold": gold,
            "precision": precision, "recall": recall, "f1": f1}


def _metrics(predicted: list[GraphEdge], gold: list[AgenticArgumentRelation]) -> tuple[dict, dict]:
    predicted_keys = {(edge.source_component_id, edge.target_component_id, edge.relation_type) for edge in predicted}
    gold_keys = {(edge.source_component_id, edge.target_component_id, edge.relation_type) for edge in gold}
    by_label = {}
    for label in ("support", "attack"):
        pred = {key for key in predicted_keys if key[2] == label}
        truth = {key for key in gold_keys if key[2] == label}
        by_label[label] = _prf(len(pred & truth), len(pred), len(truth))
    edge_tp = len(predicted_keys & gold_keys)
    edge_metrics = _prf(edge_tp, len(predicted_keys), len(gold_keys))
    metrics = {
        "support": by_label["support"], "attack": by_label["attack"],
        "macro_f1": (by_label["support"]["f1"] + by_label["attack"]["f1"]) / 2,
        "directed_edge": edge_metrics,
        "predicted_edges": len(predicted_keys), "gold_edges": len(gold_keys),
        "predicted_distribution": {label: sum(edge.relation_type == label for edge in predicted) for label in ("support", "attack")},
    }
    return metrics, {
        "correct": sorted(predicted_keys & gold_keys),
        "false_positives": sorted(predicted_keys - gold_keys),
        "false_negatives": sorted(gold_keys - predicted_keys),
    }


def _edge_text(edge: tuple, components: dict[str, AgenticArgumentComponent]) -> str:
    source, target, label = edge
    return f"{source} ({components[source].text}) -> {target} ({components[target].text}) [{label.upper()}]"


def _report(case_reports: list[dict], metrics: dict, comparisons: dict) -> str:
    lines = ["# GraphConstructionAgent pilot", "", "Gold components were supplied; gold relations were hidden from the agent.",
             "This is a global graph-construction diagnostic, not an end-to-end evaluation.", ""]
    for case in case_reports:
        lines += [f"## CASE {case['case_id']}", "", "### COMPONENTS"]
        for component in case["components"]:
            lines.append(f"{component['component_id']} ({component['component_type']}): {component['text']}")
        for title, key in (("GOLD", "gold"), ("PREDICTED", "predicted"), ("FALSE POSITIVES", "false_positives"), ("FALSE NEGATIVES", "false_negatives")):
            lines += ["", f"### {title}"]
            lines += [f"{item}" for item in case[key]] or ["(none)"]
    lines += ["", "## Aggregate metrics", "", "```json", json.dumps(metrics, ensure_ascii=False, indent=2), "```", "",
              "## Comparison with existing pairwise experiments", "", "```json", json.dumps(comparisons, ensure_ascii=False, indent=2), "```"]
    return "\n".join(lines) + "\n"


async def run_graph_construction_pilot(adapted_root: Path, output: Path, settings: Settings,
                                       max_cases: int = 5, fewshot_source: Path | None = None):
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((adapted_root / "manifest.json").read_text(encoding="utf-8"))[:max_cases]
    evaluation_ids = {str(item["case_id"]) for item in manifest}
    source = fewshot_source or Path("data/external/abstrct/validation_en_all.csv")
    demonstrations, documentation = load_fewshot_examples(source, evaluation_ids)
    all_predicted, all_gold, case_reports = [], [], []
    for item in manifest:
        case_id = str(item["case_id"])
        case_dir = adapted_root / case_id
        text = (case_dir / "text.txt").read_text(encoding="utf-8")
        components = _read_models(case_dir / "gold_components.json", AgenticArgumentComponent)
        gold = _read_models(case_dir / "gold_relations.json", AgenticArgumentRelation)
        predicted = await construct_graph(case_id, text, components, settings, demonstrations)
        case_components = {component.component_id: component for component in components}
        predicted_keys = [(edge.source_component_id, edge.target_component_id, edge.relation_type) for edge in predicted]
        gold_keys = [(edge.source_component_id, edge.target_component_id, edge.relation_type) for edge in gold]
        case_metrics, differences = _metrics(predicted, gold)
        case_reports.append({
            "case_id": case_id,
            "components": [component.model_dump() for component in components],
            "gold": [_edge_text(edge, case_components) for edge in gold_keys],
            "predicted": [_edge_text(edge, case_components) for edge in predicted_keys],
            **{key: [_edge_text(edge, case_components) for edge in value] for key, value in differences.items()},
            "metrics": case_metrics,
        })
        all_predicted.extend(predicted)
        all_gold.extend(gold)
    metrics, _ = _metrics(all_predicted, all_gold)
    comparisons = {
        "pairwise_relation_agent_original": json.loads((Path("outputs/agentic_argument_construction/relation_pilot_pkg/report.json")).read_text(encoding="utf-8"))["aggregate_metrics"],
        "pairwise_relation_agent_prompt_expanded": json.loads((Path("outputs/agentic_argument_construction/relation_pilot_after_5/report.json")).read_text(encoding="utf-8"))["aggregate_metrics"],
        "graph_construction_agent": metrics,
    }
    report = {"experiment": "global_graph_construction", "gold_components_used": True,
              "gold_relations_exposed_to_agent": False, "cases": len(manifest),
              "metrics": metrics, "case_results": case_reports, "comparisons": comparisons}
    (output / "predicted_graphs.json").write_text(json.dumps(case_reports, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "report.md").write_text(_report(case_reports, metrics, comparisons), encoding="utf-8")
    (output / "fewshot_examples.json").write_text(json.dumps(documentation, ensure_ascii=False, indent=2), encoding="utf-8")
    return report