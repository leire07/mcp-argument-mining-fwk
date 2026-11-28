import json
from pathlib import Path

from ...domain.models import AdapterDescriptor, EvidenceRecord


class FrozenEvidenceAdapter:
    """Offline adapter for replaying already retrieved, immutable evidence."""

    descriptor = AdapterDescriptor(adapter="FrozenEvidenceAdapter", backend="frozen JSON")

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.descriptor = self.descriptor.model_copy(update={"config": {"path": self.path.as_posix()}})

    def retrieve(self, case, plan):
        return [EvidenceRecord.model_validate(x) for x in json.loads(self.path.read_text(encoding="utf-8-sig"))]

