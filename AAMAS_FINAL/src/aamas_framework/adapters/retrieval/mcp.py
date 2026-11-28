from ..callable import CallableRetrievalAdapter
from ...domain.models import AdapterDescriptor


class MCPRetrievalAdapter(CallableRetrievalAdapter):
    """Adapter for the current MCP tools backed by PubMed and Europe PMC."""

    def __init__(self, retriever, *, config=None):
        super().__init__(retriever, AdapterDescriptor(
            adapter="MCPRetrievalAdapter", backend="PubMed + Europe PMC via MCP",
            config=config or {},
        ))

