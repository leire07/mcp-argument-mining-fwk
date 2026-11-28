# Framework architecture

Editable figure: [architecture-paper.excalidraw](architecture-paper.excalidraw). Publication exports: [SVG](architecture-paper.svg) and [PNG](architecture-paper-preview.png).

The implementation follows `CORE -> PORTS <- ADAPTERS`.

The core contains domain models, responsibility-oriented agents, orchestration, traceability-index construction, and deterministic validation. It imports only `domain`, `ports`, `agents`, `pipeline`, and `provenance`; it does not import concrete technologies.

The current ports are `RetrievalPlanningPort`, `RetrievalPort`, `SegmentationPort`, `PropositionConstructionPort`, `RelationIdentificationPort`, and `ArgumentGraphPort`. They exchange `ClinicalCase`, `RetrievalPlan`, `EvidenceRecord`, `SourceSpan`, `Proposition`, `ArgumentRelation`, and `ArgumentGraph` objects.

The frozen configuration uses the following adapters:

| Port | Current adapter | Status |
|---|---|---|
| Retrieval planning | User-supplied planning adapter | Replaceable |
| Retrieval | PubMed and Europe PMC through MCP | Replaceable |
| Segmentation | oAMF DSG | Frozen configuration |
| Proposition construction | oAMF SPG | Frozen configuration |
| Relation identification | oAMF SARIM | Experimental |
| Argument graph | xAIF serializer | Replaceable |

SARIM is not an intrinsic component of the framework. Replacing it with ARIES or another classifier requires an implementation of `RelationIdentificationPort` and a dependency change in the composition factory. The pipeline, provenance service, graph port, and evaluation remain unchanged. The same procedure applies to DSG, SPG, retrieval, and xAIF.

`Callable*Adapter` wraps existing implementations while preserving the architectural boundary. Optional planning-provider, MCP, and oAMF imports belong in the corresponding adapter or composition factory. Reviewers can supply any planning callable through `ConfigurablePlanningAdapter` and record its backend, model, and configuration in the run manifest.

