from __future__ import annotations

from typing import Literal
from pydantic import Field, model_validator
from ..models.common import StrictModel


class ExtractedComponent(StrictModel):
    component_type: Literal["premise", "claim"]
    text: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @model_validator(mode="after")
    def valid_range(self):
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        return self


class ComponentAgentOutput(StrictModel):
    components: list[ExtractedComponent] = Field(default_factory=list)


class AgenticArgumentComponent(StrictModel):
    component_id: str
    case_id: str
    component_type: Literal["premise", "claim"]
    text: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    source_kind: Literal["casimedicos", "external_evidence"]
    evidence_id: str | None = None
    input_kind: Literal["gold", "predicted"] = "predicted"
    confidence: float | None = Field(default=None, ge=0, le=1)


class CandidatePair(StrictModel):
    source_component_id: str
    target_component_id: str


class RelationDecision(StrictModel):
    source_component_id: str
    target_component_id: str
    relation_type: Literal["support", "attack", "none"]
    confidence: float | None = Field(default=None, ge=0, le=1)


class RelationAgentOutput(StrictModel):
    relations: list[RelationDecision] = Field(default_factory=list)


class GraphEdge(StrictModel):
    source_component_id: str
    target_component_id: str
    relation_type: Literal["support", "attack"]


class GraphConstructionOutput(StrictModel):
    edges: list[GraphEdge] = Field(default_factory=list)


class AttackMechanisms(StrictModel):
    factual_conflict: bool = False
    causal_obstruction_or_exception: bool = False
    refuting_consequence: bool = False
    normative_or_practical_conflict: bool = False
    undercut: bool = False


class AttackAgentOutput(StrictModel):
    attack: bool
    mechanisms: AttackMechanisms
    primary_mechanism: str | None = None
    justification: str
    confidence: float | None = None


class AgenticArgumentRelation(StrictModel):
    relation_id: str
    source_component_id: str
    target_component_id: str
    relation_type: Literal["support", "attack", "none"]
    input_kind: Literal["gold", "predicted"] = "predicted"
    confidence: float | None = Field(default=None, ge=0, le=1)
