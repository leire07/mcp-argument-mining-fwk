# Architecture overview

FWK-MAS separates the responsibility of each agent from the technical system
that performs it. Retrieval and argument mining remain independent boundaries,
connected by the existing `EvidenceRecord` contract.

```text
ClinicalCase
    -> CoordinatorAgent
    -> Specialized Evidence Agents
    -> MCP / RAG / external medical sources
    -> EvidenceRecord[]
    -> SegmentationAgent
         -> SegmentationBackend
              -> oAMF DSG (initial adapter)
    -> PropositionAgent
         -> PropositionBackend
              -> oAMF SPG (initial adapter)
    -> RelationAgent
         -> RelationBackend
              -> interchangeable implementation
              -> oAMF SARIM (available experimental backend)
         -> disabled (valid configuration; produces no relations)
    -> traceable xAIF
    -> downstream argumentation / reasoning
```

## Agent and backend boundary

An **agent** represents a responsibility and the orchestration needed by the
MAS. It receives domain objects, delegates the technical operation, and returns
the existing stage output. These facades are deterministic Python objects; a
backend is not converted into an LLM agent.

A **backend** is an interchangeable model, tool, or service implementation. The
protocols `SegmentationBackend`, `PropositionBackend`, and `RelationBackend`
define only the corresponding `run(...)` operation and `ModuleSpec`. They reuse
the existing `EvidenceRecord`, `ArgumentSpan`, `Claim`, `ArgumentRelation`,
stage-output, provenance, and xAIF contracts.

The current mapping is:

| MAS responsibility | Backend contract | Initial adapter |
|---|---|---|
| `SegmentationAgent` | `SegmentationBackend` | `DSGSegmenter` / `DSGBackend` |
| `PropositionAgent` | `PropositionBackend` | `SPGPropositionaliser` / `SPGBackend` |
| `RelationAgent` | `RelationBackend` | Configurable; SARIM remains available as `SARIMBackend` |

DSG, SPG, and SARIM remain the existing oAMF adapters and keep their legacy
imports. The aliases ending in `Backend` make their architectural role explicit
without rewriting or moving their implementations.

## Relation status

`RelationAgent` does not select SARIM or depend on its class. It accepts any
object implementing `RelationBackend`. It can also be explicitly disabled; in
that mode the pipeline writes an empty relation set and exports the claims as a
structurally valid xAIF graph without relation nodes.

SARIM is retained for reproducibility as an experimental oAMF backend. Its
current clinical-domain results, especially for Attack, do not justify treating
it as the definitive relation implementation.

The experimental `argument_mining/agentic/` package remains separate. Its
`AttackAgent`, `GraphConstructionAgent`, `CandidateRelationAgent`, relation
pilots, metrics, experiments, and generated outputs are not promoted into the
main pipeline by this refactor.

## Package ownership

`clinical_retrieval/` owns case handling, coordination, specialized retrieval,
MCP tools, source clients, evidence validation, and retrieval provenance. Its
boundary ends at `EvidenceRecord[]`.

`argument_mining/contracts/` owns the backend protocols.
`argument_mining/agents/` owns the three minimal MAS stage facades.
The existing `segmentation/`, `propositionalisation/`, and `relations/` packages
remain the backend implementation locations during this incremental migration.
`argument_mining/pipeline.py` preserves the previous factory-based behavior by
default and accepts injected agents for backend substitution or disabled
relation construction.

No downstream AF/QBAF reasoning is implemented here. The output boundary is a
traceable xAIF graph plus its existing provenance artifacts.
