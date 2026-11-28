from __future__ import annotations

from dataclasses import dataclass

from ..contracts import PropositionBackend, RelationBackend, SegmentationBackend
from ..models import ArgumentSpan, Claim, EvidenceRecord, ModuleSpec
from ..propositionalisation.base import PropositionalisationOutput
from ..relations.base import RelationIdentificationOutput
from ..segmentation.base import SegmentationOutput


@dataclass(frozen=True)
class SegmentationAgent:
    """MAS responsibility that delegates segmentation to a backend."""

    backend: SegmentationBackend

    @property
    def backend_spec(self) -> ModuleSpec:
        return self.backend.spec

    def run(self, evidence: EvidenceRecord, experiment_id: str) -> SegmentationOutput:
        return self.backend.run(evidence, experiment_id)


@dataclass(frozen=True)
class PropositionAgent:
    """MAS responsibility that delegates proposition construction to a backend."""

    backend: PropositionBackend

    @property
    def backend_spec(self) -> ModuleSpec:
        return self.backend.spec

    def run(
        self,
        evidence: EvidenceRecord,
        spans: list[ArgumentSpan],
        experiment_id: str,
        input_kind: str,
    ) -> PropositionalisationOutput:
        return self.backend.run(evidence, spans, experiment_id, input_kind)


@dataclass(frozen=True)
class RelationAgent:
    """MAS relation responsibility with an interchangeable or disabled backend."""

    backend: RelationBackend | None = None

    @classmethod
    def disabled(cls) -> RelationAgent:
        return cls(backend=None)

    @property
    def enabled(self) -> bool:
        return self.backend is not None

    @property
    def backend_spec(self) -> ModuleSpec | None:
        return self.backend.spec if self.backend is not None else None

    def run(
        self,
        claims: list[Claim],
        experiment_id: str,
        input_kind: str,
    ) -> RelationIdentificationOutput | None:
        if self.backend is None:
            return None
        return self.backend.run(claims, experiment_id, input_kind)
