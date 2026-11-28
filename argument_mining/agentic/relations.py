from __future__ import annotations

from .models import AgenticArgumentComponent, CandidatePair


def directed_pairs(components: list[AgenticArgumentComponent]) -> list[CandidatePair]:
    """Generate every ordered pair once, excluding self-relations."""
    return [
        CandidatePair(source_component_id=source.component_id, target_component_id=target.component_id)
        for source in components
        for target in components
        if source.component_id != target.component_id
    ]


def batched_pairs(pairs: list[CandidatePair], batch_size: int = 25):
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    for start in range(0, len(pairs), batch_size):
        yield pairs[start:start + batch_size]
