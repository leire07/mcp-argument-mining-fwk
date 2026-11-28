from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..domain.models import (
    AdapterDescriptor, ArgumentGraph, ArgumentRelation, ClinicalCase,
    EvidenceRecord, Proposition, RetrievalPlan, SourceSpan,
)


class DescribedPort(Protocol):
    descriptor: AdapterDescriptor


@runtime_checkable
class RetrievalPlanningPort(DescribedPort, Protocol):
    def plan(self, case: ClinicalCase) -> RetrievalPlan: ...


@runtime_checkable
class RetrievalPort(DescribedPort, Protocol):
    def retrieve(self, case: ClinicalCase, plan: RetrievalPlan) -> list[EvidenceRecord]: ...


@runtime_checkable
class SegmentationPort(DescribedPort, Protocol):
    def segment(self, case: ClinicalCase, evidence: list[EvidenceRecord]) -> list[SourceSpan]: ...


@runtime_checkable
class PropositionConstructionPort(DescribedPort, Protocol):
    def construct(
        self, case: ClinicalCase, evidence: list[EvidenceRecord], spans: list[SourceSpan]
    ) -> list[Proposition]: ...


@runtime_checkable
class RelationIdentificationPort(DescribedPort, Protocol):
    def identify(self, propositions: list[Proposition]) -> list[ArgumentRelation]: ...


@runtime_checkable
class ArgumentGraphPort(DescribedPort, Protocol):
    def build(
        self,
        case: ClinicalCase,
        propositions: list[Proposition],
        relations: list[ArgumentRelation],
        run_id: str,
    ) -> ArgumentGraph: ...
