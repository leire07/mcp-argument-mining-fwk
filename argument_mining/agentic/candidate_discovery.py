from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from google.adk.agents import LlmAgent
from google.genai import types
from pydantic import BaseModel, Field

from clinical_retrieval.agents import make_model
from clinical_retrieval.config import Settings
from .models import AgenticArgumentComponent, AgenticArgumentRelation
from .pipeline import _run_agent
from .relations import directed_pairs


CANDIDATE_RELATION_PROMPT = """
You are CandidateRelationAgent. Discover only directed pairs of argumentative
components that have a plausible argumentative dependency.

A source component is related to a target component when it provides a reason that
bears on accepting, rejecting, justifying, strengthening, weakening, questioning,
or evaluating the target. Discover both support-like and attack-like dependencies,
but do NOT classify the relation type. Do not output SUPPORT, ATTACK, NONE, or any
other relation label.

Return only pairs that are clearly argumentatively related. The absence of a pair
means not related. Topical similarity alone is not a relation. Sharing a medical
entity, belonging to the same case, being different answer options, or being two
independent clinical facts is not enough. Be conservative, but preserve recall:
do not omit a clear argumentative dependency. Relations are directed, so A -> B
and B -> A are different. Do not assume a relation is reciprocal. Do not apply
transitivity. Do not create self-loops, duplicate pairs, unknown component IDs, or
new components. Use only the supplied component IDs and preserve source-to-target
direction.

The task ends at candidate discovery. Do not decide whether a discovered pair is
Support or Attack.
""".strip()


class CandidatePair(BaseModel):
    source_component_id: str
    target_component_id: str


class CandidateRelationOutput(BaseModel):
    candidates: list[CandidatePair] = Field(default_factory=list)


def build_candidate_relation_agent(settings: Settings) -> LlmAgent:
    return LlmAgent(
        name="candidate_relation_agent",
        model=make_model(settings),
        instruction=CANDIDATE_RELATION_PROMPT,
        output_schema=CandidateRelationOutput,
        output_key="candidate_output",
        include_contents="none",
        generate_content_config=types.GenerateContentConfig(temperature=1),
    )


def candidate_message(context: dict, components: list[dict]) -> str:
    return (
        "CLINICAL_CONTEXT:\n" + json.dumps(context, ensure_ascii=False) +
        "\n\nCOMPONENTS:\n" + json.dumps(components, ensure_ascii=False) +
        "\n\nTASK:\nReturn only the directed argumentative candidate pairs."
    )


def _read_models(path: Path, model):
    return [model.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]


def _validate_candidates(candidates: list[CandidatePair], components: list[AgenticArgumentComponent]) -> list[CandidatePair]:
    component_ids = {component.component_id for component in components}
    seen: set[tuple[str, str]] = set()
    for candidate in candidates:
        pair = (candidate.source_component_id, candidate.target_component_id)
        if candidate.source_component_id not in component_ids or candidate.target_component_id not in component_ids:
            raise ValueError("CandidateRelationAgent returned an unknown component ID")
        if candidate.source_component_id == candidate.target_component_id:
            raise ValueError("CandidateRelationAgent returned a self-loop")
        if pair in seen:
            raise ValueError("CandidateRelationAgent returned a duplicate candidate pair")
        seen.add(pair)
    return candidates


def _prf(tp: int, predicted: int, gold: int) -> dict:
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"true_positive": tp, "false_positive": predicted - tp,
            "false_negative": gold - tp, "precision": precision,
            "recall": recall, "f1": f1}


def _evaluate(predicted: list[CandidatePair], gold: list[AgenticArgumentRelation], possible: int) -> dict:
    predicted_directed = {(item.source_component_id, item.target_component_id) for item in predicted}
    gold_directed = {(item.source_component_id, item.target_component_id) for item in gold}
    predicted_undirected = {frozenset(pair) for pair in predicted_directed}
    gold_undirected = {frozenset(pair) for pair in gold_directed}
    undirected_tp = len(predicted_undirected & gold_undirected)
    directed_tp = len(predicted_directed & gold_directed)
    direction_errors = sum(
        1 for source, target in gold_directed
        if (source, target) not in predicted_directed and (target, source) in predicted_directed
    )
    support_gold = {(item.source_component_id, item.target_component_id) for item in gold if item.relation_type == "support"}
    attack_gold = {(item.source_component_id, item.target_component_id) for item in gold if item.relation_type == "attack"}
    support_undirected = {frozenset(pair) for pair in support_gold}
    attack_undirected = {frozenset(pair) for pair in attack_gold}
    return {
        "possible_directed_pairs": possible,
        "predicted_candidates": len(predicted_directed),
        "reduction_rate": 1 - len(predicted_directed) / possible if possible else 0.0,
        "undirected": _prf(undirected_tp, len(predicted_undirected), len(gold_undirected)),
        "directed": _prf(directed_tp, len(predicted_directed), len(gold_directed)),
        "support_pair_recall": {
            "undirected": len(predicted_undirected & support_undirected) / len(support_undirected) if support_undirected else 0.0,
            "directed": len(predicted_directed & support_gold) / len(support_gold) if support_gold else 0.0,
            "recovered_undirected": len(predicted_undirected & support_undirected), "gold": len(support_gold),
        },
        "attack_pair_recall": {
            "undirected": len(predicted_undirected & attack_undirected) / len(attack_undirected) if attack_undirected else 0.0,
            "directed": len(predicted_directed & attack_gold) / len(attack_gold) if attack_gold else 0.0,
            "recovered_undirected": len(predicted_undirected & attack_undirected), "gold": len(attack_gold),
        },
        "direction_errors": direction_errors,
    }


def _pair_text(pair: tuple[str, str], components: dict[str, AgenticArgumentComponent]) -> str:
    source, target = tuple(pair)
    return f"{source} -> {target}: {components[source].text} -> {components[target].text}"


async def run_candidate_relation_pilot(adapted_root: Path, output: Path, settings: Settings, max_cases: int = 5):
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((adapted_root / "manifest.json").read_text(encoding="utf-8"))[:max_cases]
    agent = build_candidate_relation_agent(settings)
    case_reports = []
    all_predictions: list[dict] = []
    all_predicted: list[CandidatePair] = []
    all_gold: list[AgenticArgumentRelation] = []
    total_possible = 0

    for item in manifest:
        case_id = str(item["case_id"])
        case_dir = adapted_root / case_id
        text = (case_dir / "text.txt").read_text(encoding="utf-8")
        components = _read_models(case_dir / "gold_components.json", AgenticArgumentComponent)
        component_payload = [{"component_id": c.component_id, "component_type": c.component_type, "text": c.text} for c in components]
        context = {
            "case_id": case_id,
            "analysed_text": text,
            "note": "Candidate discovery only. Gold relations and relation labels are hidden from the agent.",
        }
        started = time.perf_counter()
        raw = await _run_agent(
            agent, candidate_message(context, component_payload), "candidate_output", max_llm_calls=2
        )
        elapsed = time.perf_counter() - started
        parsed = CandidateRelationOutput.model_validate_json(raw) if isinstance(raw, str) else CandidateRelationOutput.model_validate(raw)
        predicted = _validate_candidates(parsed.candidates, components)
        # Gold is loaded only after candidate discovery has returned.
        gold = _read_models(case_dir / "gold_relations.json", AgenticArgumentRelation)
        possible = len(directed_pairs(components))
        metrics, differences = _case_details(predicted, gold, possible)
        component_map = {c.component_id: c for c in components}
        case_reports.append({
            "case_id": case_id, "components": len(components), "possible_directed_pairs": possible,
            "predicted_candidates": len(predicted), "gold_related_pairs": len(gold),
            "gold_pairs": [_pair_text(pair, component_map) for pair in differences["gold_pairs"]],
            "predicted_candidates_detail": [_pair_text(pair, component_map) for pair in differences["predicted_pairs"]],
            "correct_directed": [_pair_text(pair, component_map) for pair in differences["correct_directed"]],
            "correct_endpoints_wrong_direction": [_pair_text(pair, component_map) for pair in differences["direction_pairs"]],
            "false_positives": [_pair_text(pair, component_map) for pair in differences["false_positives"]],
            "missed_gold_pairs": [_pair_text(pair, component_map) for pair in differences["missed_gold"]],
            "metrics": metrics, "seconds": elapsed,
        })
        for candidate in predicted:
            record = {"case_id": case_id, **candidate.model_dump()}
            all_predictions.append(record)
        all_predicted.extend(predicted)
        all_gold.extend(gold)
        total_possible += possible

    aggregate = _evaluate(all_predicted, all_gold, total_possible)
    config = {
        "experiment": "candidate_relation_discovery",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": settings.model, "temperature": 1,
        "cases": [str(item["case_id"]) for item in manifest], "gold_labels_exposed_to_agent": False,
        "relation_typing_executed": False,
    }
    report = {"experiment": "candidate_relation_discovery", "cases": len(manifest), "metrics": aggregate,
              "case_results": case_reports}
    (output / "predicted_candidates.json").write_text(json.dumps(all_predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "report.md").write_text(_report(case_reports, aggregate), encoding="utf-8")
    (output / "prompt.txt").write_text(CANDIDATE_RELATION_PROMPT + "\n", encoding="utf-8")
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return aggregate


def _case_details(predicted: list[CandidatePair], gold: list[AgenticArgumentRelation], possible: int):
    predicted_directed = {(item.source_component_id, item.target_component_id) for item in predicted}
    gold_directed = {(item.source_component_id, item.target_component_id) for item in gold}
    predicted_undirected = {frozenset(pair) for pair in predicted_directed}
    gold_undirected = {frozenset(pair) for pair in gold_directed}
    direction_pairs = {(source, target) for source, target in gold_directed if (source, target) not in predicted_directed and (target, source) in predicted_directed}
    metrics = _evaluate(predicted, gold, possible)
    return metrics, {
        "gold_pairs": gold_directed, "predicted_pairs": predicted_directed,
        "correct_directed": predicted_directed & gold_directed,
        "direction_pairs": direction_pairs,
        "false_positives": {tuple(sorted(pair)) for pair in predicted_undirected - gold_undirected},
        "missed_gold": {tuple(sorted(pair)) for pair in gold_undirected - predicted_undirected},
    }


def _report(case_reports: list[dict], aggregate: dict) -> str:
    lines = ["# CandidateRelationAgent pilot", "", "Gold components were supplied; gold relations and Support/Attack labels were hidden during prediction.", "Relation typing was not executed.", ""]
    for case in case_reports:
        lines += [f"## CASE {case['case_id']}", f"Components: {case['components']}", f"Possible directed pairs: {case['possible_directed_pairs']}", f"Gold related pairs: {case['gold_related_pairs']}", f"Predicted candidates: {case['predicted_candidates']}"]
        for title, key in (("GOLD PAIRS", "gold_pairs"), ("PREDICTED CANDIDATES", "predicted_candidates_detail"), ("CORRECT DIRECTED", "correct_directed"), ("CORRECT ENDPOINTS / WRONG DIRECTION", "correct_endpoints_wrong_direction"), ("FALSE POSITIVES", "false_positives"), ("MISSED GOLD PAIRS", "missed_gold_pairs")):
            lines += ["", f"### {title}"] + (case[key] or ["(none)"])
    lines += ["", "## Aggregate metrics", "", "```json", json.dumps(aggregate, ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)
