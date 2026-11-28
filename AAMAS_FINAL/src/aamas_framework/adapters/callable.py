"""Small facades for integrating existing services without leaking them into core."""

from __future__ import annotations

from collections.abc import Callable

from ..domain.models import *


class CallablePlanningAdapter:
    def __init__(self, fn: Callable[[ClinicalCase], RetrievalPlan], descriptor: AdapterDescriptor):
        self.fn, self.descriptor = fn, descriptor

    def plan(self, case): return self.fn(case)


class CallableRetrievalAdapter:
    def __init__(self, fn: Callable[[ClinicalCase, RetrievalPlan], list[EvidenceRecord]], descriptor: AdapterDescriptor):
        self.fn, self.descriptor = fn, descriptor

    def retrieve(self, case, plan): return self.fn(case, plan)


class CallableSegmentationAdapter:
    def __init__(self, fn, descriptor: AdapterDescriptor): self.fn, self.descriptor = fn, descriptor
    def segment(self, case, evidence): return self.fn(case, evidence)


class CallablePropositionAdapter:
    def __init__(self, fn, descriptor: AdapterDescriptor): self.fn, self.descriptor = fn, descriptor
    def construct(self, case, evidence, spans): return self.fn(case, evidence, spans)


class CallableRelationAdapter:
    def __init__(self, fn, descriptor: AdapterDescriptor): self.fn, self.descriptor = fn, descriptor
    def identify(self, propositions): return self.fn(propositions)

