from .base import PropositionalisationModule, PropositionalisationOutput
from .cpj import CPJPropositionaliser
from .spg import SPGPropositionaliser


PROPOSITIONALISERS = {cls.module_id: cls for cls in (SPGPropositionaliser, CPJPropositionaliser)}

# Architectural name used by the MAS. The legacy class name remains public.
SPGBackend = SPGPropositionaliser


def create_propositionaliser(spec, client) -> PropositionalisationModule:
    try:
        return PROPOSITIONALISERS[spec.module_id.upper()](spec, client)
    except KeyError as exc:
        raise ValueError(f"Proposicionador sin adaptador: {spec.module_id}") from exc


__all__ = ["SPGBackend", "SPGPropositionaliser", "PropositionalisationModule",
           "PropositionalisationOutput", "create_propositionaliser"]
