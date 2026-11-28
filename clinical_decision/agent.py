from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

from openai import OpenAI

from .models import Condition, DecisionPrediction, PredictionInput, PromptAudit


FORBIDDEN_FIELDS = {"gold", "gold_answer", "gold_option", "gold_label", "correct_answer", "answer_key"}
FORBIDDEN_MARKERS = {
    "correct answer marker": re.compile(r"\bCORRECT\s+ANSWER\s*:", re.IGNORECASE),
    "gold field marker": re.compile(r"\bGOLD(?:[_ -](?:ANSWER|OPTION|LABEL))?\s*:", re.IGNORECASE),
    "answer key marker": re.compile(r"\bANSWER[_ ]KEY\s*:", re.IGNORECASE),
}


def option_id(option: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9]+)\s*[-.) :]", option)
    if not match:
        raise ValueError(f"Option has no parseable identifier: {option!r}")
    return match.group(1)


def find_forbidden_fields(value: Any, prefix: str = "") -> list[str]:
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}/{key}"
            if key.casefold() in FORBIDDEN_FIELDS:
                found.append(path)
            found.extend(find_forbidden_fields(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(find_forbidden_fields(child, f"{prefix}/{index}"))
    return found


def build_prompt(value: PredictionInput) -> str:
    fields = find_forbidden_fields(value.model_dump(mode="json"))
    if fields:
        raise ValueError(f"Forbidden evaluation fields in prediction input: {fields}")
    options = "\n".join(value.options)
    context = value.condition_context or "(No additional material in this condition.)"
    prompt = f"""CLINICAL CASE:
{value.clinical_case}

QUESTION:
{value.question}

OPTIONS:
{options}

CONDITION: {value.condition.value}
ADDITIONAL MATERIAL:
{context}

Select the single best option. Return only a JSON object with predicted_option set to one of: {', '.join(option_id(item) for item in value.options)}.
"""
    markers = [name for name, pattern in FORBIDDEN_MARKERS.items() if pattern.search(prompt)]
    if markers:
        raise ValueError(f"Forbidden evaluation markers in prompt: {markers}")
    return prompt


def audit_prompt(value: PredictionInput, prompt: str) -> PromptAudit:
    fields = find_forbidden_fields(value.model_dump(mode="json"))
    markers = [name for name, pattern in FORBIDDEN_MARKERS.items() if pattern.search(prompt)]
    evidence_present = "EXTERNAL EVIDENCE:" in prompt
    propositions_present = "PROPOSITIONS:" in prompt
    graph_present = "ARGUMENTS:" in prompt and "RELATIONS:" in prompt and "SOURCES:" in prompt
    expected_evidence = value.condition is Condition.CASE_EVIDENCE
    expected_propositions = value.condition is Condition.CASE_PROPOSITIONS
    expected_graph = value.condition is Condition.CASE_XAIF
    options_present = all(option in prompt for option in value.options)
    passed = (not fields and not markers and options_present
              and evidence_present == expected_evidence
              and propositions_present == expected_propositions
              and graph_present == expected_graph)
    return PromptAudit(
        case_id=value.case_id, condition=value.condition, forbidden_fields_found=fields,
        forbidden_markers_found=markers, options_present=options_present,
        evidence_present=evidence_present, propositions_present=propositions_present,
        argument_graph_present=graph_present, passed=passed,
        details={"expected_evidence": expected_evidence,
                 "expected_propositions": expected_propositions,
                 "expected_argument_graph": expected_graph},
    )


class ClinicalDecisionAgent:
    SYSTEM_PROMPT = (
        "You are a clinical multiple-choice decision component. Use only the supplied material. "
        "Choose exactly one listed option. Do not provide hidden reasoning or additional prose."
    )

    def __init__(self, client: OpenAI, model: str, *, temperature: float = 0.0):
        self.client = client
        self.model = model
        self.temperature = temperature

    def predict(self, value: PredictionInput, *, run_id: str) -> tuple[DecisionPrediction, str, PromptAudit]:
        prompt = build_prompt(value)
        audit = audit_prompt(value, prompt)
        if not audit.passed:
            raise ValueError(f"Prompt audit failed: {audit.model_dump(mode='json')}")
        allowed = [option_id(item) for item in value.options]
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "system", "content": self.SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "ClinicalDecisionChoice",
                    "strict": True,
                    "schema": {
                        "type": "object", "additionalProperties": False,
                        "properties": {"predicted_option": {"type": "string", "enum": allowed}},
                        "required": ["predicted_option"],
                    },
                },
            },
        )
        content = response.choices[0].message.content or ""
        parsed = json.loads(content)
        predicted = str(parsed["predicted_option"])
        if predicted not in allowed:
            raise ValueError(f"Model returned option {predicted!r}; allowed={allowed}")
        answer = next(option for option in value.options if option_id(option) == predicted)
        timestamp = datetime.now(timezone.utc).isoformat()
        result = DecisionPrediction(
            case_id=value.case_id, condition=value.condition, predicted_answer=answer,
            predicted_option=predicted, reasoning_source=value.condition.value,
            model=self.model, run_id=run_id, timestamp=timestamp,
            prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            input_hashes=value.input_artifacts,
            provider_response_id=getattr(response, "id", None),
        )
        return result, prompt, audit
