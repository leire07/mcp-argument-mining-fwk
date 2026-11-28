from __future__ import annotations

import json
from google.adk.agents import LlmAgent
from google.genai import types

from clinical_retrieval.agents import make_model
from clinical_retrieval.config import Settings
from .models import AttackAgentOutput, ComponentAgentOutput, GraphConstructionOutput, RelationAgentOutput
from .prompts import (ATTACK_AGENT_PROMPT, COMPONENT_PROMPT, GRAPH_CONSTRUCTION_PROMPT,
                      RELATION_PROMPT)


def build_component_agent(settings: Settings) -> LlmAgent:
    return LlmAgent(name="argument_component_agent", model=make_model(settings),
                    instruction=COMPONENT_PROMPT, output_schema=ComponentAgentOutput,
                    output_key="component_output", include_contents="none",
                    generate_content_config=types.GenerateContentConfig(temperature=0))


def build_relation_agent(settings: Settings) -> LlmAgent:
    return LlmAgent(name="argument_relation_agent", model=make_model(settings),
                    instruction=RELATION_PROMPT, output_schema=RelationAgentOutput,
                    output_key="relation_output", include_contents="none",
                    generate_content_config=types.GenerateContentConfig(temperature=0))


def build_graph_construction_agent(settings: Settings) -> LlmAgent:
    return LlmAgent(name="argument_graph_construction_agent", model=make_model(settings),
                    instruction=GRAPH_CONSTRUCTION_PROMPT, output_schema=GraphConstructionOutput,
                    output_key="graph_output", include_contents="none",
                    generate_content_config=types.GenerateContentConfig(temperature=0))


def build_attack_agent(settings: Settings) -> LlmAgent:
    return LlmAgent(name="argument_attack_agent", model=make_model(settings),
                    instruction=ATTACK_AGENT_PROMPT, output_schema=AttackAgentOutput,
                    output_key="attack_output", include_contents="none",
                    generate_content_config=types.GenerateContentConfig(temperature=1))


def component_message(case_context: dict, analysed_text: str) -> str:
    return "CLINICAL_CONTEXT:\n" + json.dumps(case_context, ensure_ascii=False) + "\n\nANALYSED_TEXT:\n" + analysed_text


def relation_message(case_context: dict, components: list[dict], candidate_pairs: list[dict]) -> str:
    return ("CLINICAL_CONTEXT:\n" + json.dumps(case_context, ensure_ascii=False) +
            "\n\nCOMPONENTS:\n" + json.dumps(components, ensure_ascii=False) +
            "\n\nCANDIDATE_PAIRS:\n" + json.dumps(candidate_pairs, ensure_ascii=False))


def graph_construction_message(case_context: dict, components: list[dict], demonstrations: list[dict] | None = None) -> str:
    demonstrations = demonstrations or []
    return ("CLINICAL_CONTEXT:\n" + json.dumps(case_context, ensure_ascii=False) +
            "\n\nFEW_SHOT_DEMONSTRATIONS:\n" + json.dumps(demonstrations, ensure_ascii=False) +
            "\n\nCOMPONENTS:\n" + json.dumps(components, ensure_ascii=False) +
            "\n\nTASK:\nConstruct the complete directed argumentative graph. Return only direct existing edges.")


def attack_message(case_context: dict, source: dict, target: dict) -> str:
    return ("CLINICAL_CONTEXT:\n" + json.dumps(case_context, ensure_ascii=False) +
            "\n\nSOURCE_ARGUMENT:\n" + json.dumps(source, ensure_ascii=False) +
            "\n\nTARGET_ARGUMENT:\n" + json.dumps(target, ensure_ascii=False) +
            "\n\nTASK:\nAnalyse the directed source-to-target relation for argumentative attack.")
