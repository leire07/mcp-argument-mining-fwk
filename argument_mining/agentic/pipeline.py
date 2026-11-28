from __future__ import annotations

import json
import re
from pathlib import Path

from google.adk.agents.run_config import RunConfig
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from clinical_retrieval.config import Settings
from .agents import build_component_agent, build_relation_agent, component_message, relation_message
from .candidates import all_directed_pairs
from .models import (AgenticArgumentComponent, AgenticArgumentRelation, ComponentAgentOutput,
                     RelationAgentOutput)


def _safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", text)


async def _run_agent(agent, message: str, output_key: str, max_llm_calls: int = 2):
    sessions = InMemorySessionService()
    session = await sessions.create_session(app_name="agentic_argument_construction", user_id="local")
    runner = Runner(agent=agent, app_name="agentic_argument_construction", session_service=sessions)
    content = types.Content(role="user", parts=[types.Part(text=message)])
    async for _ in runner.run_async(user_id="local", session_id=session.id, new_message=content,
                                    run_config=RunConfig(max_llm_calls=max_llm_calls)):
        pass
    current = await sessions.get_session(app_name="agentic_argument_construction", user_id="local",
                                         session_id=session.id)
    if current is None or output_key not in current.state:
        raise RuntimeError(f"Agent did not produce state[{output_key!r}]")
    return current.state[output_key]


async def extract_components(case_id: str, case_context: dict, analysed_text: str,
                             source_kind: str, settings: Settings,
                             evidence_id: str | None = None) -> list[AgenticArgumentComponent]:
    raw = await _run_agent(build_component_agent(settings), component_message(case_context, analysed_text),
                           "component_output")
    parsed = ComponentAgentOutput.model_validate_json(raw) if isinstance(raw, str) else ComponentAgentOutput.model_validate(raw)
    result = []
    for i, item in enumerate(parsed.components, 1):
        if analysed_text[item.start_char:item.end_char] != item.text:
            raise ValueError(f"Component {i} violates extractive offset contract")
        result.append(AgenticArgumentComponent(
            component_id=f"pred_{_safe_id(case_id)}_{i:03d}", case_id=case_id,
            component_type=item.component_type, text=item.text, start_char=item.start_char,
            end_char=item.end_char, source_kind=source_kind, evidence_id=evidence_id,
            input_kind="predicted"))
    return result


async def classify_relations(case_context: dict, components: list[AgenticArgumentComponent],
                             settings: Settings) -> list[AgenticArgumentRelation]:
    pairs = all_directed_pairs(components)
    if not pairs:
        return []
    raw = await _run_agent(build_relation_agent(settings),
                           relation_message(case_context,
                                            [x.model_dump() for x in components],
                                            [x.model_dump() for x in pairs]),
                           "relation_output")
    parsed = RelationAgentOutput.model_validate_json(raw) if isinstance(raw, str) else RelationAgentOutput.model_validate(raw)
    expected = {(x.source_component_id, x.target_component_id) for x in pairs}
    seen = {(x.source_component_id, x.target_component_id) for x in parsed.relations}
    if seen != expected or len(parsed.relations) != len(expected):
        raise ValueError(f"Relation agent must classify every candidate exactly once; expected={len(expected)} got={len(parsed.relations)}")
    return [AgenticArgumentRelation(
        relation_id=f"pred_rel_{i:04d}", source_component_id=x.source_component_id,
        target_component_id=x.target_component_id, relation_type=x.relation_type,
        input_kind="predicted", confidence=x.confidence)
        for i, x in enumerate(parsed.relations, 1)]
