from __future__ import annotations

import json
import time
from pathlib import Path

from clinical_retrieval.config import Settings
from .agents import build_relation_agent, relation_message
from .evaluation import relation_metrics
from .models import AgenticArgumentComponent, AgenticArgumentRelation, RelationAgentOutput
from .pipeline import _run_agent
from .relations import batched_pairs, directed_pairs


def _read_models(path: Path, model):
    data = json.loads(path.read_text(encoding="utf-8"))
    return [model.model_validate(item) for item in data]


async def classify_gold_components(
    case_id: str,
    analysed_text: str,
    components: list[AgenticArgumentComponent],
    settings: Settings,
    batch_size: int = 25,
) -> list[AgenticArgumentRelation]:
    """Isolate relation classification by using human-gold components as input.

    Gold relation labels are deliberately NOT supplied to the model.
    """
    pairs = directed_pairs(components)
    if not pairs:
        return []

    component_payload = [
        {
            "component_id": c.component_id,
            "component_type": c.component_type,
            "text": c.text,
        }
        for c in components
    ]
    context = {
        "case_id": case_id,
        "analysed_text": analysed_text,
        "note": "Gold component boundaries/types are supplied only to isolate relation classification; gold relation labels are hidden.",
    }

    decisions = []
    agent = build_relation_agent(settings)
    for batch in batched_pairs(pairs, batch_size=batch_size):
        raw = await _run_agent(
            agent,
            relation_message(
                context,
                component_payload,
                [pair.model_dump() for pair in batch],
            ),
            "relation_output",
            max_llm_calls=2,
        )
        parsed = (
            RelationAgentOutput.model_validate_json(raw)
            if isinstance(raw, str)
            else RelationAgentOutput.model_validate(raw)
        )
        expected = {(p.source_component_id, p.target_component_id) for p in batch}
        seen = [(r.source_component_id, r.target_component_id) for r in parsed.relations]
        if len(seen) != len(set(seen)):
            raise ValueError(f"{case_id}: relation agent returned duplicate candidate decisions")
        if set(seen) != expected:
            raise ValueError(
                f"{case_id}: relation agent must classify every supplied candidate exactly once; "
                f"expected={len(expected)} got={len(seen)}"
            )
        decisions.extend(parsed.relations)

    return [
        AgenticArgumentRelation(
            relation_id=f"pred_rel_{case_id}_{i:04d}",
            source_component_id=d.source_component_id,
            target_component_id=d.target_component_id,
            relation_type=d.relation_type,
            input_kind="predicted",
            confidence=d.confidence,
        )
        for i, d in enumerate(decisions, 1)
    ]


async def classify_oracle_pairs(
    case_id: str,
    analysed_text: str,
    components: list[AgenticArgumentComponent],
    gold_relations: list[AgenticArgumentRelation],
    settings: Settings,
    batch_size: int = 25,
) -> list[AgenticArgumentRelation]:
    """Classify gold endpoints while withholding their Support/Attack labels."""
    component_by_id = {component.component_id: component for component in components}
    pairs = [
        {
            "source_component_id": relation.source_component_id,
            "target_component_id": relation.target_component_id,
        }
        for relation in gold_relations
    ]
    if not pairs:
        return []

    component_payload = [
        {
            "component_id": component.component_id,
            "component_type": component.component_type,
            "text": component.text,
        }
        for pair in pairs
        for component_id in (pair["source_component_id"], pair["target_component_id"])
        if (component := component_by_id[component_id])
    ]
    component_payload = list({item["component_id"]: item for item in component_payload}.values())
    context = {
        "case_id": case_id,
        "analysed_text": analysed_text,
        "note": "Oracle candidate-pair diagnostic. Gold endpoints are selected by the runner; gold relation labels are hidden from the agent.",
    }

    decisions = []
    agent = build_relation_agent(settings)
    for batch_start in range(0, len(pairs), batch_size):
        batch = pairs[batch_start:batch_start + batch_size]
        raw = await _run_agent(
            agent,
            relation_message(context, component_payload, batch),
            "relation_output",
            max_llm_calls=2,
        )
        parsed = (
            RelationAgentOutput.model_validate_json(raw)
            if isinstance(raw, str)
            else RelationAgentOutput.model_validate(raw)
        )
        expected = {(pair["source_component_id"], pair["target_component_id"]) for pair in batch}
        seen = [(item.source_component_id, item.target_component_id) for item in parsed.relations]
        if len(seen) != len(set(seen)) or set(seen) != expected:
            raise ValueError(
                f"{case_id}: oracle relation agent must classify every supplied pair exactly once; "
                f"expected={len(expected)} got={len(seen)}"
            )
        decisions.extend(parsed.relations)

    return [
        AgenticArgumentRelation(
            relation_id=f"oracle_pred_rel_{case_id}_{index:04d}",
            source_component_id=decision.source_component_id,
            target_component_id=decision.target_component_id,
            relation_type=decision.relation_type,
            input_kind="predicted",
            confidence=decision.confidence,
        )
        for index, decision in enumerate(decisions, 1)
    ]


def _oracle_metrics(predicted: list[AgenticArgumentRelation], gold: list[AgenticArgumentRelation]) -> dict:
    labels = ("support", "attack", "none")
    gold_by_pair = {(item.source_component_id, item.target_component_id): item.relation_type for item in gold}
    predicted_by_pair = {(item.source_component_id, item.target_component_id): item.relation_type for item in predicted}
    confusion = {gold_label: {predicted_label: 0 for predicted_label in labels} for gold_label in labels}
    for pair, gold_label in gold_by_pair.items():
        confusion[gold_label][predicted_by_pair.get(pair, "none")] += 1

    metrics = {}
    for label in labels[:2]:
        tp = confusion[label][label]
        predicted_count = sum(confusion[other][label] for other in labels)
        gold_count = sum(confusion[label].values())
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / gold_count if gold_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics[label] = {
            "true_positive": tp,
            "predicted": predicted_count,
            "gold": gold_count,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    metrics["accuracy"] = sum(confusion[label][label] for label in labels[:2]) / len(gold_by_pair) if gold_by_pair else 0.0
    metrics["macro_f1"] = (metrics["support"]["f1"] + metrics["attack"]["f1"]) / 2
    metrics["confusion_matrix"] = confusion
    metrics["predicted_distribution"] = {
        label: sum(confusion[gold_label][label] for gold_label in labels) for label in labels
    }
    return metrics


def _oracle_markdown(rows: list[dict], metrics: dict) -> str:
    lines = [
        "# Oracle Candidate-Pair Diagnostic",
        "",
        "Gold component boundaries and only gold relation endpoints were supplied to the RelationAgent.",
        "Gold Support/Attack labels were withheld. This is an oracle candidate-pair diagnostic, not an end-to-end evaluation.",
        "",
        "## Aggregate metrics",
        "",
        f"- Accuracy (Support/Attack): {metrics['accuracy']:.4f}",
        f"- Support: precision {metrics['support']['precision']:.4f}, recall {metrics['support']['recall']:.4f}, F1 {metrics['support']['f1']:.4f}",
        f"- Attack: precision {metrics['attack']['precision']:.4f}, recall {metrics['attack']['recall']:.4f}, F1 {metrics['attack']['f1']:.4f}",
        f"- Macro-F1: {metrics['macro_f1']:.4f}",
        "",
        "## Confusion matrix",
        "",
        "| Gold \\ Predicted | support | attack | none |",
        "|---|---:|---:|---:|",
    ]
    for label in ("support", "attack", "none"):
        lines.append(f"| {label} | {metrics['confusion_matrix'][label]['support']} | {metrics['confusion_matrix'][label]['attack']} | {metrics['confusion_matrix'][label]['none']} |")
    lines.extend(["", "## Individual predictions", "", "| Case | Source text | Target text | Gold | Predicted | Confidence |", "|---|---|---|---|---|---:|"])
    for row in rows:
        source_text = row["source_text"].replace("|", "\\|")
        target_text = row["target_text"].replace("|", "\\|")
        confidence = row["confidence"] if row["confidence"] is not None else ""
        lines.append(f"| {row['case_id']} | {source_text} | {target_text} | {row['gold_label']} | {row['predicted_label']} | {confidence} |")
    return "\n".join(lines) + "\n"


async def run_oracle_relation_pilot(
    adapted_root: Path,
    output: Path,
    settings: Settings,
    max_cases: int = 5,
    batch_size: int = 25,
):
    """Run the RelationAgent only on gold relation endpoints, hiding labels."""
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((adapted_root / "manifest.json").read_text(encoding="utf-8"))
    selected = manifest[:max_cases]
    all_rows, all_predicted, all_gold = [], [], []

    for item in selected:
        case_id = str(item["case_id"])
        source_dir = adapted_root / case_id
        text = (source_dir / "text.txt").read_text(encoding="utf-8")
        components = _read_models(source_dir / "gold_components.json", AgenticArgumentComponent)
        gold_relations = _read_models(source_dir / "gold_relations.json", AgenticArgumentRelation)
        predicted = await classify_oracle_pairs(case_id, text, components, gold_relations, settings, batch_size)
        component_by_id = {component.component_id: component for component in components}
        predicted_by_pair = {(item.source_component_id, item.target_component_id): item for item in predicted}
        for gold in gold_relations:
            key = (gold.source_component_id, gold.target_component_id)
            prediction = predicted_by_pair[key]
            all_rows.append({
                "case_id": case_id,
                "source_text": component_by_id[key[0]].text,
                "target_text": component_by_id[key[1]].text,
                "gold_label": gold.relation_type,
                "predicted_label": prediction.relation_type,
                "confidence": prediction.confidence,
                "source_component_id": key[0],
                "target_component_id": key[1],
            })
        all_predicted.extend(predicted)
        all_gold.extend(gold_relations)

    metrics = _oracle_metrics(all_predicted, all_gold)
    report = {
        "experiment": "oracle_candidate_pair_diagnostic",
        "purpose": "Diagnose RelationAgent classification when gold relation endpoints are supplied.",
        "gold_components_used_as_input": True,
        "gold_relation_endpoints_used_as_input": True,
        "gold_relation_labels_exposed_to_agent": False,
        "end_to_end_evaluation": False,
        "cases": len(selected),
        "relations": len(all_rows),
        "metrics": metrics,
    }
    (output / "predictions.json").write_text(json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "report.md").write_text(_oracle_markdown(all_rows, metrics), encoding="utf-8")
    return report


async def run_gold_relation_pilot(
    adapted_root: Path,
    output: Path,
    settings: Settings,
    max_cases: int = 5,
    batch_size: int = 25,
):
    """Run RelationAgent on gold components and evaluate against hidden gold relations."""
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((adapted_root / "manifest.json").read_text(encoding="utf-8"))
    selected = manifest[:max_cases]

    all_predicted: list[AgenticArgumentRelation] = []
    all_gold: list[AgenticArgumentRelation] = []
    case_reports = []

    for item in selected:
        case_id = str(item["case_id"])
        source_dir = adapted_root / case_id
        case_out = output / case_id
        case_out.mkdir()

        text = (source_dir / "text.txt").read_text(encoding="utf-8")
        components = _read_models(source_dir / "gold_components.json", AgenticArgumentComponent)
        gold_relations = _read_models(source_dir / "gold_relations.json", AgenticArgumentRelation)

        start = time.perf_counter()
        predicted = await classify_gold_components(
            case_id=case_id,
            analysed_text=text,
            components=components,
            settings=settings,
            batch_size=batch_size,
        )
        elapsed = time.perf_counter() - start
        metrics = relation_metrics(predicted, gold_relations)

        (case_out / "predicted_relations.json").write_text(
            json.dumps([x.model_dump() for x in predicted], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (case_out / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        case_reports.append({
            "case_id": case_id,
            "gold_components": len(components),
            "candidate_pairs": len(predicted),
            "gold_relations": len(gold_relations),
            "predicted_support": sum(x.relation_type == "support" for x in predicted),
            "predicted_attack": sum(x.relation_type == "attack" for x in predicted),
            "predicted_none": sum(x.relation_type == "none" for x in predicted),
            "macro_f1": metrics["macro_f1"],
            "seconds": elapsed,
        })
        all_predicted.extend(predicted)
        all_gold.extend(gold_relations)

    aggregate = relation_metrics(all_predicted, all_gold)
    report = {
        "experiment": "gold_components_relation_agent",
        "purpose": "Isolate relation classification from component extraction.",
        "gold_components_used_as_input": True,
        "gold_relations_exposed_to_agent": False,
        "cases": len(selected),
        "case_results": case_reports,
        "aggregate_metrics": aggregate,
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report