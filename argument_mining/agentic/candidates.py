from .models import AgenticArgumentComponent, CandidatePair
from .relations import directed_pairs


def all_directed_pairs(components: list[AgenticArgumentComponent]) -> list[CandidatePair]:
    """Return every ordered non-self candidate pair."""
    return directed_pairs(components)