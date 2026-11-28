from dataclasses import dataclass

from ..domain.models import ClinicalCase, EvidenceRecord, Proposition, RetrievalPlan, SourceSpan
from ..ports.contracts import (
    PropositionConstructionPort, RelationIdentificationPort, RetrievalPlanningPort,
    RetrievalPort, SegmentationPort,
)


@dataclass
class CoordinatorAgent:
    backend: RetrievalPlanningPort

    def run(self, case: ClinicalCase) -> RetrievalPlan:
        return self.backend.plan(case)


@dataclass
class RetrievalAgent:
    backend: RetrievalPort

    def run(self, case: ClinicalCase, plan: RetrievalPlan) -> list[EvidenceRecord]:
        return self.backend.retrieve(case, plan)


@dataclass
class SegmentationAgent:
    backend: SegmentationPort

    def run(self, case: ClinicalCase, evidence: list[EvidenceRecord]) -> list[SourceSpan]:
        return self.backend.segment(case, evidence)


@dataclass
class PropositionAgent:
    backend: PropositionConstructionPort

    def run(self, case: ClinicalCase, evidence: list[EvidenceRecord], spans: list[SourceSpan]) -> list[Proposition]:
        return self.backend.construct(case, evidence, spans)


@dataclass
class RelationAgent:
    backend: RelationIdentificationPort | None

    def run(self, propositions: list[Proposition]):
        return [] if self.backend is None else self.backend.identify(propositions)

