"""Public contracts and compatibility imports for argument mining."""

from .agents import PropositionAgent, RelationAgent, SegmentationAgent
from .contracts import PropositionBackend, RelationBackend, SegmentationBackend
from .models import (ArgumentRelation, ArgumentSpan, ArgumentUnit, Claim, ClaimSource, EndToEndConfig,
                     EvidenceRecord, ExperimentManifest, FrozenOAMFConfiguration, ModuleRun, ModuleSpec,
                     PairGeneration, SourceSpan, StageSelection, utc_now)
from .pipeline import ArgumentMiningPipeline

__all__ = [
    "ArgumentMiningPipeline", "ArgumentRelation", "ArgumentSpan", "ArgumentUnit", "Claim", "ClaimSource",
    "EndToEndConfig", "PropositionAgent", "PropositionBackend", "RelationAgent", "RelationBackend",
    "SegmentationAgent", "SegmentationBackend",
    "EvidenceRecord", "ExperimentManifest", "FrozenOAMFConfiguration", "ModuleRun", "ModuleSpec", "PairGeneration",
    "SourceSpan", "StageSelection", "utc_now",
]
