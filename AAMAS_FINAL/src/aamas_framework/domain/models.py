from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClinicalCase(Model):
    case_id: str = Field(min_length=1)
    clinical_case: str = Field(min_length=1)
    question: str = Field(min_length=1)
    options: list[str] = Field(default_factory=list)


class RetrievalTask(Model):
    agent: str
    objective: str
    queries: list[str]


class RetrievalPlan(Model):
    clinical_aspects: list[str] = Field(default_factory=list)
    rationale: str = ""
    tasks: list[RetrievalTask] = Field(default_factory=list)


class EvidenceRecord(BaseModel):
    """Canonical retrieval result. Extra source metadata is preserved."""

    model_config = ConfigDict(extra="allow")
    evidence_id: str = Field(min_length=1)
    passage_text: str = Field(min_length=1)
    document_id: str = ""
    title: str = ""
    source: str | None = None
    source_type: str | None = None
    url: str | None = None
    retrieval_query: str | None = None
    raw_file: str | None = None
    provenance: list[dict[str, Any]] = Field(default_factory=list)
    assessments: list[dict[str, Any]] = Field(default_factory=list)


class SourceSpan(Model):
    span_id: str
    text: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    origin_type: Literal["external", "external_evidence", "clinical_case"]
    evidence_id: str | None = None
    clinical_case_id: str | None = None
    generated_by: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_origin(self):
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        if self.origin_type in {"external", "external_evidence"} and not self.evidence_id:
            raise ValueError("external spans require evidence_id")
        if self.origin_type == "clinical_case" and not self.clinical_case_id:
            raise ValueError("clinical_case spans require clinical_case_id")
        return self


class Proposition(Model):
    proposition_id: str
    text: str = Field(min_length=1)
    source_span: SourceSpan
    l_node_id: str | int | None = None
    i_node_id: str | int | None = None
    generated_by: dict[str, Any] | None = None
    confidence: float | None = None
    quality_flags: list[str] = Field(default_factory=list)


class ArgumentRelation(Model):
    relation_id: str
    source_proposition_id: str
    target_proposition_id: str
    relation_type: Literal["support", "attack", "rephrase", "none"]
    generated_by: dict[str, Any] | None = None
    run_id: str | None = None
    confidence: float | None = None


class ArgumentGraph(Model):
    graph_id: str
    format: str
    payload: dict[str, Any]
    proposition_node_map: dict[str, str | int]
    relation_node_map: dict[str, str | int] = Field(default_factory=dict)


class AdapterDescriptor(Model):
    adapter: str
    backend: str
    version: str | None = None
    model: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    experimental: bool = False


class ArtifactRecord(Model):
    role: str
    path: str
    sha256: str
    producer_stage: str


class StageManifest(Model):
    port: str
    adapter: str
    backend: str
    version: str | None = None
    model: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    experimental: bool = False
    artifacts: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class RunManifest(Model):
    schema_version: str = "1.0"
    run_id: str
    case_id: str
    started_at: str = Field(default_factory=utc_now)
    completed_at: str | None = None
    status: Literal["running", "completed", "failed"] = "running"
    stages: dict[str, StageManifest] = Field(default_factory=dict)
    artifacts: list[ArtifactRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class TraceabilityIndex(Model):
    schema_version: str = "1.0"
    case_id: str
    run_id: str
    propositions: list[dict[str, Any]] = Field(default_factory=list)
    relations: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: list[dict[str, Any]] = Field(default_factory=list)


class PipelineResult(Model):
    case: ClinicalCase
    plan: RetrievalPlan
    evidence: list[EvidenceRecord]
    spans: list[SourceSpan]
    propositions: list[Proposition]
    relations: list[ArgumentRelation]
    graph: ArgumentGraph
    traceability: TraceabilityIndex
    traceability_metrics: dict[str, int | float]
    manifest: RunManifest
