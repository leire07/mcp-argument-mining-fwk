from __future__ import annotations

from typing import Protocol, TYPE_CHECKING, runtime_checkable

from ..models import ArgumentSpan, Claim, EvidenceRecord, ModuleSpec

if TYPE_CHECKING:
    from ..propositionalisation.base import PropositionalisationOutput
    from ..relations.base import RelationIdentificationOutput
    from ..segmentation.base import SegmentationOutput


@runtime_checkable
class SegmentationBackend(Protocol):
    """Technical implementation used by ``SegmentationAgent``."""

    spec: ModuleSpec

    def run(self, evidence: EvidenceRecord, experiment_id: str) -> SegmentationOutput:
        ...


@runtime_checkable
class PropositionBackend(Protocol):
    """Technical implementation used by ``PropositionAgent``."""

    spec: ModuleSpec

    def run(
        self,
        evidence: EvidenceRecord,
        spans: list[ArgumentSpan],
        experiment_id: str,
        input_kind: str,
    ) -> PropositionalisationOutput:
        ...


@runtime_checkable
class RelationBackend(Protocol):
    """Interchangeable technical implementation used by ``RelationAgent``."""

    spec: ModuleSpec

    def run(
        self,
        claims: list[Claim],
        experiment_id: str,
        input_kind: str,
    ) -> RelationIdentificationOutput:
        ...
