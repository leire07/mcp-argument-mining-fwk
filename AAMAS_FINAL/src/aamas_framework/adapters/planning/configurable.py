from ..callable import CallablePlanningAdapter
from ...domain.models import AdapterDescriptor


class ConfigurablePlanningAdapter(CallablePlanningAdapter):
    """Planning boundary for a user-supplied backend.

    The callable and its backend metadata are supplied by the composition
    root, so the framework does not require a particular planning provider.
    """

    def __init__(self, planner, *, backend: str, model: str | None = None, config=None):
        super().__init__(planner, AdapterDescriptor(
            adapter="ConfigurablePlanningAdapter",
            backend=backend,
            model=model,
            config=config or {},
        ))
