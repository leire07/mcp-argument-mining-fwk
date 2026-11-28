from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Condition(str, Enum):
    CASE_ONLY = "CASE_ONLY"
    CASE_EVIDENCE = "CASE_EVIDENCE"
    CASE_PROPOSITIONS = "CASE_PROPOSITIONS"
    CASE_XAIF = "CASE_XAIF"


class PredictionInput(StrictModel):
    case_id: str
    clinical_case: str
    question: str
    options: list[str] = Field(min_length=2)
    condition: Condition
    condition_context: str | None = None
    input_artifacts: dict[str, str]


class DecisionPrediction(StrictModel):
    case_id: str
    condition: Condition
    predicted_answer: str
    predicted_option: str
    reasoning_source: str
    model: str
    run_id: str
    timestamp: str
    prompt_sha256: str
    input_hashes: dict[str, str]
    provider_response_id: str | None = None


class EvaluationRow(StrictModel):
    case_id: str
    condition: Condition
    predicted_option: str
    gold_option: str
    correct: bool
    model: str
    run_id: str


class ConditionSummary(StrictModel):
    condition: Condition
    n: int
    correct: int
    incorrect: int
    accuracy: float


class PromptAudit(StrictModel):
    case_id: str
    condition: Condition
    forbidden_fields_found: list[str]
    forbidden_markers_found: list[str]
    options_present: bool
    evidence_present: bool
    propositions_present: bool
    argument_graph_present: bool
    passed: bool
    details: dict[str, Any] = Field(default_factory=dict)
