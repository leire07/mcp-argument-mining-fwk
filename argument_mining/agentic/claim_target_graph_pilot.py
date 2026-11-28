from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from google.adk.agents import LlmAgent
from google.genai import types

from clinical_retrieval.agents import make_model
from clinical_retrieval.config import Settings
from .graph_pilot import _edge_text, _metrics, _read_models
from .models import AgenticArgumentComponent, AgenticArgumentRelation, GraphConstructionOutput, GraphEdge
from .pipeline import _run_agent


CLAIM_TARGET_GRAPH_PROMPT = """
You are a global clinical argumentative graph constructor. Given the complete
clinical context and all supplied argumentative components, return only direct
existing argumentative edges.

An edge is SUPPORT when the source provides a reason that increases the target's
acceptability, plausibility, justification, or applicability. An edge is ATTACK
when the source provides a reason that decreases the target's acceptability,
plausibility, justification, or applicability. Attack is not limited to textual
contradiction: it may involve incompatibility with the case, a missing clinical
criterion, a contraindication or exception, an inappropriate intervention or
diagnosis, a negative consequence, or a reason weakening an alternative.

The target of every returned edge MUST be a component of type claim. The source
may be a premise or a claim. This target=claim restriction is a development
heuristic derived from descriptive analysis of the validation split, not a general
argumentation law. Do not use answer-position or CORRECT ANSWER location as a
filter.

Different alternatives do not automatically attack each other. Topical similarity
is not an edge. Do not infer transitive attacks. Return an edge only when there is
a clear direct argumentative dependency. Preserve source-to-target direction.
Return only support or attack edges, with existing component IDs. Do not return
NONE, unknown IDs, self-loops, duplicate edges, rewritten text, or new components.
""".strip()


def build_claim_target_agent(settings: Settings) -> LlmAgent:
    return LlmAgent(
        name="claim_target_graph_construction_agent",
        model=make_model(settings),
        instruction=CLAIM_TARGET_GRAPH_PROMPT,
        output_schema=GraphConstructionOutput,
        output_key="graph_output",
        include_contents="none",
        generate_content_config=types.GenerateContentConfig(temperature=1),
    )


def _message(context: dict, components: list[dict]) -> str:
    return (
        "CLINICAL_CONTEXT:\n" + json.dumps(context, ensure_ascii=False) +
        "\n\nCOMPONENTS:\n" + json.dumps(components, ensure_ascii=False) +
        "\n\nTASK:\nConstruct the directed graph under the target=Claim development restriction."
    )


def _validate(edges: list[GraphEdge], components: list[AgenticArgumentComponent]) -> list[GraphEdge]:
    by_id = {component.component_id: component for component in components}
    seen: set[tuple[str, str, str]] = set()
    for edge in edges:
        if edge.source_component_id not in by_id or edge.target_component_id not in by_id:
            raise ValueError("Returned edge uses an unknown component ID")
        if by_id[edge.target_component_id].component_type != "claim":
            raise ValueError("Returned edge target is not a claim")
        if edge.source_component_id == edge.target_component_id:
            raise ValueError("Returned edge is a self-loop")
        key = (edge.source_component_id, edge.target_component_id, edge.relation_type)
        if key in seen:
            raise ValueError("Returned edge is duplicated")
        seen.add(key)
    return edges


def _report(case_reports: list[dict], metrics: dict, previous: dict) -> str:
    lines = [
        "# GraphConstructionAgent target=Claim diagnostic",
        "",
        "This is a development diagnostic. The target=Claim restriction was derived from descriptive analysis of the validation split and is not an independent final evaluation assumption.",
        "Gold relations were hidden from the agent and used only after prediction.",
    ]
    for case in case_reports:
        lines += [f"\n## CASE {case['case_id']}", f"Components: {case['components']}", "\n### GOLD"] + (case["gold"] or ["(none)"])
        lines += ["\n### PREDICTED"] + (case["predicted"] or ["(none)"])
        lines += ["\n### FALSE POSITIVES"] + (case["false_positives"] or ["(none)"])
        lines += ["\n### FALSE NEGATIVES"] + (case["false_negatives"] or ["(none)"])
    lines += ["\n## Metrics", "```json", json.dumps(metrics, ensure_ascii=False, indent=2), "```", "\n## Previous versus new", "```json", json.dumps({"previous": previous, "new": metrics}, ensure_ascii=False, indent=2), "```"]
    return "\n".join(lines) + "\n"


async def run_claim_target_graph_pilot(adapted_root: Path, output: Path, settings: Settings, max_cases: int = 5):
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((adapted_root / "manifest.json").read_text(encoding="utf-8"))[:max_cases]
    agent = build_claim_target_agent(settings)
    all_predicted: list[GraphEdge] = []
    all_gold: list[AgenticArgumentRelation] = []
    case_reports = []
    for item in manifest:
        case_id = str(item["case_id"])
        case_dir = adapted_root / case_id
        text = (case_dir / "text.txt").read_text(encoding="utf-8")
        components = _read_models(case_dir / "gold_components.json", AgenticArgumentComponent)
        context = {"case_id": case_id, "analysed_text": text, "note": "Gold components supplied; gold relations and labels hidden."}
        payload = [{"component_id": c.component_id, "component_type": c.component_type, "text": c.text} for c in components]
        started = time.perf_counter()
        raw = await _run_agent(agent, _message(context, payload), "graph_output", max_llm_calls=2)
        elapsed = time.perf_counter() - started
        parsed = GraphConstructionOutput.model_validate_json(raw) if isinstance(raw, str) else GraphConstructionOutput.model_validate(raw)
        predicted = _validate(parsed.edges, components)
        gold = _read_models(case_dir / "gold_relations.json", AgenticArgumentRelation)
        case_metrics, differences = _metrics(predicted, gold)
        component_map = {c.component_id: c for c in components}
        case_reports.append({
            "case_id": case_id, "components": len(components), "seconds": elapsed,
            "gold": [_edge_text(edge, component_map) for edge in [(x.source_component_id, x.target_component_id, x.relation_type) for x in gold]],
            "predicted": [_edge_text(edge, component_map) for edge in [(x.source_component_id, x.target_component_id, x.relation_type) for x in predicted]],
            **{key: [_edge_text(edge, component_map) for edge in value] for key, value in differences.items()},
        })
        all_predicted.extend(predicted)
        all_gold.extend(gold)
    metrics, _ = _metrics(all_predicted, all_gold)
    previous_report = Path("outputs/agentic_argument_construction/graph_construction_pilot_5/metrics.json")
    previous = json.loads(previous_report.read_text(encoding="utf-8"))["metrics"]
    report = {"experiment": "claim_target_graph_diagnostic", "gold_components_used": True,
              "gold_relations_exposed_to_agent": False, "target_claim_restriction": True,
              "target_claim_limit_methodological_note": "Derived from descriptive validation-split analysis; development diagnostic, not final independent evaluation.",
              "cases": len(manifest), "metrics": metrics, "previous_metrics": previous, "case_results": case_reports}
    config = {"model": settings.model, "temperature": 1, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "cases": [str(x["case_id"]) for x in manifest], "target_claim_restriction": True,
              "gold_relations_exposed_to_agent": False}
    (output / "predicted_graphs.json").write_text(json.dumps(case_reports, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "report.md").write_text(_report(case_reports, metrics, previous), encoding="utf-8")
    (output / "prompt.txt").write_text(CLAIM_TARGET_GRAPH_PROMPT + "\n", encoding="utf-8")
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics
