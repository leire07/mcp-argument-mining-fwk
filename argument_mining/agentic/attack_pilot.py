from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from clinical_retrieval.config import Settings

from .agents import attack_message, build_attack_agent
from .models import AgenticArgumentComponent, AgenticArgumentRelation, AttackAgentOutput
from .pipeline import _run_agent
from .prompts import ATTACK_AGENT_PROMPT
from .relations import directed_pairs


def _read_models(path: Path, model):
    return [model.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]


def _binary_metrics(rows: list[dict]) -> dict:
    tp = sum(row["gold_attack"] and row["predicted_attack"] for row in rows)
    fp = sum(not row["gold_attack"] and row["predicted_attack"] for row in rows)
    fn = sum(row["gold_attack"] and not row["predicted_attack"] for row in rows)
    tn = sum(not row["gold_attack"] and not row["predicted_attack"] for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "specificity": specificity, "balanced_accuracy": (recall + specificity) / 2,
        "confusion_matrix": {
            "gold_attack": {"predicted_attack": tp, "predicted_no_attack": fn},
            "gold_no_attack": {"predicted_attack": fp, "predicted_no_attack": tn},
        },
    }


async def run_attack_oracle(adapted_root: Path, output: Path, settings: Settings, max_cases: int = 5):
    """Run AttackAgent on exactly the gold relation endpoints, hiding labels."""
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((adapted_root / "manifest.json").read_text(encoding="utf-8"))[:max_cases]
    agent = build_attack_agent(settings)
    rows: list[dict] = []
    raw_outputs: list[dict] = []

    for item in manifest:
        case_id = str(item["case_id"])
        case_dir = adapted_root / case_id
        context_text = (case_dir / "text.txt").read_text(encoding="utf-8")
        components = _read_models(case_dir / "gold_components.json", AgenticArgumentComponent)
        gold_relations = _read_models(case_dir / "gold_relations.json", AgenticArgumentRelation)
        components_by_id = {component.component_id: component for component in components}
        for relation in gold_relations:
            source = components_by_id[relation.source_component_id]
            target = components_by_id[relation.target_component_id]
            context = {
                "case_id": case_id,
                "analysed_text": context_text,
                "note": "Attack-only oracle diagnostic. The relation label is hidden; classify only the directed source-to-target attack question.",
            }
            source_payload = {"component_type": source.component_type, "text": source.text}
            target_payload = {"component_type": target.component_type, "text": target.text}
            started = time.perf_counter()
            raw = await _run_agent(agent, attack_message(context, source_payload, target_payload), "attack_output", max_llm_calls=2)
            elapsed = time.perf_counter() - started
            parsed = AttackAgentOutput.model_validate_json(raw) if isinstance(raw, str) else AttackAgentOutput.model_validate(raw)
            mechanisms = parsed.mechanisms.model_dump(mode="json")
            rows.append({
                "case_id": case_id,
                "source_component_id": source.component_id,
                "target_component_id": target.component_id,
                "source_text": source.text,
                "target_text": target.text,
                "source_component_type": source.component_type,
                "target_component_type": target.component_type,
                "gold_relation": relation.relation_type,
                "gold_attack": relation.relation_type == "attack",
                "predicted_attack": parsed.attack,
                "attack_prediction": "ATTACK" if parsed.attack else "NO_ATTACK",
                "mechanisms": mechanisms,
                "primary_mechanism": parsed.primary_mechanism,
                "justification": parsed.justification,
                "confidence": parsed.confidence,
                "seconds": elapsed,
            })
            raw_outputs.append({
                "case_id": case_id,
                "source_component_id": source.component_id,
                "target_component_id": target.component_id,
                "raw_output": raw if isinstance(raw, str) else parsed.model_dump(mode="json"),
                "seconds": elapsed,
            })

    metrics = _binary_metrics(rows)
    config = {
        "experiment": "attack_agent_oracle_diagnostic",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": settings.model, "temperature": 1,
        "cases": [str(item["case_id"]) for item in manifest], "pairs": len(rows),
        "gold_labels_exposed_to_agent": False, "all_pairs_experiment_executed": False,
    }
    (output / "predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "raw_outputs.json").write_text(json.dumps(raw_outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "report.md").write_text(_markdown_report(rows, metrics), encoding="utf-8")
    (output / "prompt.txt").write_text(ATTACK_AGENT_PROMPT + "\n", encoding="utf-8")
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


async def run_attack_all_pairs(adapted_root: Path, output: Path, settings: Settings, max_cases: int = 5):
    """Run AttackAgent on every directed component pair; do not classify Support/None."""
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((adapted_root / "manifest.json").read_text(encoding="utf-8"))[:max_cases]
    agent = build_attack_agent(settings)
    rows: list[dict] = []
    raw_outputs: list[dict] = []
    gold_attack_pairs: set[tuple[str, str]] = set()

    for item in manifest:
        case_id = str(item["case_id"])
        case_dir = adapted_root / case_id
        context_text = (case_dir / "text.txt").read_text(encoding="utf-8")
        components = _read_models(case_dir / "gold_components.json", AgenticArgumentComponent)
        gold_relations = _read_models(case_dir / "gold_relations.json", AgenticArgumentRelation)
        gold_attack_pairs.update(
            (relation.source_component_id, relation.target_component_id)
            for relation in gold_relations if relation.relation_type == "attack"
        )
        components_by_id = {component.component_id: component for component in components}
        context = {
            "case_id": case_id,
            "analysed_text": context_text,
            "note": "Attack-only all-pairs diagnostic. Decide only whether the directed source weakens or attacks the target.",
        }
        for pair in directed_pairs(components):
            source = components_by_id[pair.source_component_id]
            target = components_by_id[pair.target_component_id]
            started = time.perf_counter()
            raw = await _run_agent(
                agent,
                attack_message(
                    context,
                    {"component_type": source.component_type, "text": source.text},
                    {"component_type": target.component_type, "text": target.text},
                ),
                "attack_output",
                max_llm_calls=2,
            )
            elapsed = time.perf_counter() - started
            parsed = AttackAgentOutput.model_validate_json(raw) if isinstance(raw, str) else AttackAgentOutput.model_validate(raw)
            rows.append({
                "case_id": case_id,
                "source_component_id": source.component_id,
                "target_component_id": target.component_id,
                "predicted_attack": parsed.attack,
                "attack_prediction": "ATTACK" if parsed.attack else "NO_ATTACK",
                "mechanisms": parsed.mechanisms.model_dump(mode="json"),
                "primary_mechanism": parsed.primary_mechanism,
                "justification": parsed.justification,
                "confidence": parsed.confidence,
                "seconds": elapsed,
            })
            raw_outputs.append({
                "case_id": case_id,
                "source_component_id": source.component_id,
                "target_component_id": target.component_id,
                "raw_output": raw if isinstance(raw, str) else parsed.model_dump(mode="json"),
                "seconds": elapsed,
            })

    for row in rows:
        row["gold_attack"] = (row["source_component_id"], row["target_component_id"]) in gold_attack_pairs
    metrics = _binary_metrics(rows)
    config = {
        "experiment": "attack_agent_all_pairs_diagnostic",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": settings.model, "temperature": 1,
        "cases": [str(item["case_id"]) for item in manifest], "pairs": len(rows),
        "gold_labels_exposed_to_agent": False, "support_not_classified": True,
    }
    (output / "predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "raw_outputs.json").write_text(json.dumps(raw_outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "prompt.txt").write_text(ATTACK_AGENT_PROMPT + "\n", encoding="utf-8")
    (output / "report.md").write_text(
        "# AttackAgent all-pairs diagnostic\n\n"
        "AttackAgent classified the same directed component pairs as the previous all-pairs experiment. "
        "It made no Support/None decision; `NO_ATTACK` is only the negative class for this detector.\n\n"
        "```json\n" + json.dumps(metrics, ensure_ascii=False, indent=2) + "\n```\n",
        encoding="utf-8",
    )
    return metrics


def _markdown_report(rows: list[dict], metrics: dict) -> str:
    lines = ["# AttackAgent oracle diagnostic", "",
              "Exactly the 12 gold relation endpoints were used; gold labels were hidden from the agent.",
              "This attack-only diagnostic did not execute all-pairs.", "", "## Individual predictions", "",
              "| Case | Source | Target | Gold | Prediction | Mechanisms | Primary | Justification |",
              "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        mechanisms = ", ".join(key for key, value in row["mechanisms"].items() if value) or "none"
        source = row["source_text"].replace("|", "\\|")
        target = row["target_text"].replace("|", "\\|")
        justification = row["justification"].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {row['case_id']} | {source} | {target} | {row['gold_relation'].upper()} | {row['attack_prediction']} | {mechanisms} | {row['primary_mechanism'] or ''} | {justification} |")
    lines += ["", "## Attack metrics", "", "```json", json.dumps(metrics, ensure_ascii=False, indent=2), "```", "", "## Decision"]
    if metrics["true_positive"] == 0:
        lines.append("AttackAgent detected 0 of 3 gold Attack relations. Stop: no all-pairs run or further prompt engineering.")
    elif metrics["false_positive"] > metrics["true_positive"]:
        lines.append("AttackAgent recovered some Attacks but produced more false positives on Support examples than true positives. Stop.")
    else:
        lines.append("AttackAgent recovered Attacks without more false positives than true positives; a later all-pairs experiment may be considered separately.")
    return "\n".join(lines) + "\n"
