from .oamf import OAMFRelationIdentificationModule


class SARIMRelations(OAMFRelationIdentificationModule):
    """Experimental oAMF backend; not a definitive clinical relation solution."""

    module_id = "SARIM"
    experimental_for_clinical_domain = True
