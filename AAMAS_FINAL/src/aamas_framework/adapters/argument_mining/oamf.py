from ..callable import CallablePropositionAdapter, CallableRelationAdapter, CallableSegmentationAdapter
from ...domain.models import AdapterDescriptor


class DSGAdapter(CallableSegmentationAdapter):
    def __init__(self, runner, *, model="spacy/en_core_web_sm@3.7.1", config=None):
        super().__init__(runner, AdapterDescriptor(
            adapter="DSGAdapter", backend="oAMF DSG", model=model, config=config or {},
        ))


class SPGAdapter(CallablePropositionAdapter):
    def __init__(self, runner, *, config=None):
        super().__init__(runner, AdapterDescriptor(
            adapter="SPGAdapter", backend="oAMF SPG", config=config or {},
        ))


class SARIMAdapter(CallableRelationAdapter):
    """Experimental adapter used by the current frozen configuration only."""

    def __init__(self, runner, *, model="app/svm_pipeline.joblib", config=None):
        super().__init__(runner, AdapterDescriptor(
            adapter="SARIMAdapter", backend="oAMF SARIM", model=model,
            config=config or {}, experimental=True,
        ))

