# Repository refactor plan

## Scope and current state

This document describes a minimal, staged reorganization for the current
worktree. It does not move or delete code or generated outputs by itself.
The repository is currently dirty: the oAMF backend packages and several legacy
tests appear as tracked deletions, while the agentic experimental package and
its tests are untracked. Those changes must be resolved before physical moves.

The current agentic namespace is the package `argument_mining/agentic/`. There
must not be a sibling `argument_mining/agentic.py`; that file previously created
a package/module collision and hid the package entry point.

## Relevant current tree

```text
argument_mining/
  __main__.py                 modular CLI
  pipeline.py                 stage orchestration, provenance, xAIF
  client.py                   oAMF HTTP client
  registry.py                 module registry
  deployment.py               repository deployment planning
  models/                     shared data contracts
  evaluation/                 segmentation, proposition, relation, application metrics
  datasets/                   AbstRCT adapter
  provenance/                 evidence/span/claim provenance
  xaif/                       xAIF input, parsing, and export
  experiments/                benchmark and selection/reporting workflows
  agentic/                    experimental CasiMedicos agents and pilots
  segmentation/               currently deleted in worktree; expected oAMF backends
  propositionalisation/       currently deleted in worktree; expected oAMF backends
  relations/                  currently deleted in worktree; expected oAMF backends
clinical_retrieval/
  models.py                   ClinicalCase, retrieval and evidence contracts
  agents.py                   Coordinator and specialised evidence agents
  evidence.py                 EvidenceStore and provenance handling
  mcp_server.py               MCP tools for retrieval
  sources.py                  PubMed/Europe PMC clients
  __main__.py                 retrieval CLI
configs/                      oAMF registries and frozen selection metadata
data/                         external AbstRCT and validation CSV inputs
docs/                         technical, architecture, and experiment documentation
outputs/agentic_argument_construction/
                               generated agentic experiment artifacts
tests/
  test_agentic_argument_construction.py
                               current active agentic tests
```

## Main pipeline ownership

The principal runtime architecture is split into two stable domains:

1. `clinical_retrieval/` owns `ClinicalCase -> CoordinatorAgent -> specialised
   evidence agents -> MCP/RAG -> EvidenceRecord[]`.
2. `argument_mining/` owns `EvidenceRecord[] -> segmentation -> proposition
   construction -> relation identification -> provenance/xAIF`.

The current `argument_mining/pipeline.py` is the main stage orchestrator. It
currently imports concrete factories from the legacy package locations, so it
must not be moved until those imports have an importable implementation again.

The intended stable contracts are the existing model contracts in
`argument_mining/models/` plus backend protocols/factories to be introduced in
a later, separately validated change:

```text
SegmentationAgent  -> SegmentationBackend
PropositionAgent   -> PropositionBackend
RelationAgent      -> RelationBackend
```

Those interfaces should be the ownership boundary; oAMF implementations should
be adapters behind them, not public architecture decisions.

## oAMF backends

The intended oAMF implementations are currently represented by the deleted
legacy package paths:

- `argument_mining/segmentation/`: DSG, DSS, TARGER, and oAMF adapters.
- `argument_mining/propositionalisation/`: SPG, CPJ, and oAMF adapters.
- `argument_mining/relations/`: SARIM, DAMG, ARIR, DRIG, DSRM, DTERG,
  TARGER-AM, and oAMF adapters.

Configuration and selection metadata live in:

- `configs/oamf_public_modules.yaml`
- `configs/oamf_local_repo_modules.yaml`
- `configs/oamf_module_resources.yaml`
- `configs/oamf_repo_plan.lock.json`
- `configs/selected_oamf_configuration.yaml`

`selected_oamf_configuration.yaml` records DSG/SPG/SARIM as the current frozen
selection metadata, but SARIM must remain described as experimental/legacy for
relation extraction. The observed Attack transfer failures are evidence against
presenting SARIM as a definitive selected relation backend.

## Experimental code

The following code is experimental and should remain separate from the main
pipeline until a backend contract is proven:

- `argument_mining/agentic/`: CasiMedicos adaptation, RelationAgent pilots,
  oracle diagnostics, GraphConstructionAgent pilots, AttackAgent diagnostics,
  CandidateRelationAgent diagnostics, and target=Claim diagnostics.
- `argument_mining/experiments/casimedicos_pilot.py`: frozen-retrieval
  CasiMedicos packaging/reporting.
- `argument_mining/experiments/gold_benchmark.py` and
  `argument_mining/experiments/benchmark.py`: AbstRCT/oAMF benchmark workflows.
- `docs/agentic_argument_construction_plan.md` and
  `docs/attack_failure_analysis.md`: experimental design and analysis.
- `outputs/agentic_argument_construction/`: generated results; preserve as-is.

No experimental agent should be silently substituted into the production
pipeline by this refactor.

## Evaluation ownership

Keep evaluation close to its dataset or contract, but do not duplicate metric
implementations without a later migration plan:

- `argument_mining/evaluation/segmentation.py`: span metrics.
- `argument_mining/evaluation/propositions.py`: proposition matching; currently
  deleted in the worktree and required by `argument_mining/evaluation/__init__.py`.
- `argument_mining/evaluation/relations.py`: directed Support/Attack/relation
  metrics.
- `argument_mining/evaluation/end_to_end.py`: combined modular evaluation.
- `argument_mining/evaluation/application.py`: unannotated application integrity
  and provenance metrics.
- `argument_mining/agentic/evaluation.py`: experimental agentic component and
  relation metrics.
- `argument_mining/datasets/abstrct.py`: AbstRCT gold adapter and artifacts.

A later reorganization may expose dataset-specific facades under
`evaluation/abstrct/` and `evaluation/casimedicos/`, but moving these now would
increase risk while the modular backend imports are already broken.

## Duplicate and legacy surfaces

1. `argument_mining/agentic/candidates.py` and
   `argument_mining/agentic/relations.py` expose overlapping directed-pair
   helpers. Keep `relations.py` as the canonical implementation temporarily and
   make `candidates.py` an explicit compatibility alias, or consolidate only in
   a tested follow-up.
2. `argument_mining/agentic/` is the authoritative agentic package. A sibling
   `argument_mining/agentic.py` must not be reintroduced.
3. `argument_mining/experiments/runner.py` is a thin compatibility wrapper around
   `argument_mining/pipeline.py`; it may be legacy but should not be removed
   until external imports are checked.
4. `conn.py` is shared by retrieval configuration and should not move during
   this reorganization.
5. `outputs/doc-preview/` is generated browser/documentation data, not source
   architecture; it should remain outside any source move.

## Dependency map

```text
clinical_retrieval.__main__
  -> clinical_retrieval.agents
  -> clinical_retrieval.evidence / models
  -> clinical_retrieval.mcp_server
  -> clinical_retrieval.sources

argument_mining.__main__
  -> argument_mining.pipeline
  -> argument_mining.evaluation
  -> argument_mining.experiments
  -> argument_mining.datasets
  -> argument_mining.models / xaif / registry

argument_mining.pipeline
  -> client
  -> segmentation factory
  -> propositionalisation factory
  -> relations factory
  -> provenance
  -> xaif

argument_mining.agentic
  -> clinical_retrieval.config / agents.make_model
  -> argument_mining.models.common.StrictModel
  -> ADK/LiteLLM
  -> outputs/agentic_argument_construction
```

The modular CLI currently cannot import because the backend directories shown as
deleted are still imported by `argument_mining/pipeline.py` and related modules.
That is the first blocker to resolve, independently of this documentation.

## Proposed target structure

Use stable contracts at the top of the argument-mining domain and keep concrete
implementations below them:

```text
argument_mining/
  contracts/                  shared public contracts/protocols
  agents/                     orchestration-facing agent facades
  backends/
    oamf/
      segmentation/           DSG/DSS/TARGER/oAMF adapters
      proposition/            SPG/CPJ/oAMF adapters
      relation/               SARIM and other oAMF relation adapters
    experimental/             non-oAMF experimental implementations
  pipeline/                   orchestration and provenance stages
  evaluation/                 contract and dataset evaluation
  datasets/                   AbstRCT/CasiMedicos adapters
  xaif/                       xAIF boundary
  agentic/                    experimental namespace until promoted
```

For this repository, a lower-risk intermediate target is preferable:

```text
argument_mining/
  models/                     keep existing public contracts initially
  segmentation/               restore/retain as backend package
  propositionalisation/       restore/retain as backend package
  relations/                  restore/retain as backend package
  pipeline.py                 keep stable compatibility facade
  agentic/                    keep experimental package
  evaluation/                 keep current evaluation facade
```

Only after that intermediate target passes imports and tests should physical
moves to `backends/oamf/` be considered.

## Files that would move in a safe later phase

Do not move these in the current dirty worktree. After backend restoration and
baseline tests pass, the likely moves are:

- `argument_mining/segmentation/{dsg,dss,targer,oamf,base}.py` ->
  `argument_mining/backends/oamf/segmentation/` or an equivalent adapter package.
- `argument_mining/propositionalisation/{spg,cpj,oamf,base}.py` ->
  `argument_mining/backends/oamf/proposition/`.
- `argument_mining/relations/{sarim,damg,arir,drig,dsrm,dterg,targer_am,oamf,base}.py`
  -> `argument_mining/backends/oamf/relation/`.
- `argument_mining/evaluation/propositions.py` -> a validated evaluation package
  location only after all imports are updated.
- `argument_mining/experiments/*` -> `experiments/` only if compatibility imports
  and CLI commands are preserved.

Do not move `argument_mining/agentic/` or generated outputs in that phase.

## Imports requiring updates later

A physical backend move would require updating at least:

- `argument_mining/pipeline.py` factory imports.
- `argument_mining/experiments/gold_benchmark.py` imports.
- `argument_mining/__main__.py` command imports.
- `argument_mining/registry.py` and any dynamic factory references.
- Tests and documentation command paths.
- YAML module IDs only if they encode Python import paths.

Use compatibility re-export modules during migration rather than changing all
public imports atomically.

## Risks

- Losing the current dirty deletions or untracked experimental work.
- Breaking `python -m argument_mining` because its imported backend packages are
  currently absent.
- Breaking dynamic module registry paths and frozen configuration metadata.
- Changing provenance/artifact paths expected by existing outputs.
- Accidentally presenting experimental SARIM or agentic Attack/GraphConstruction
  results as production architecture.
- Reintroducing an `agentic.py` package collision.
- Mixing unannotated RAG application evaluation with gold CasiMedicos metrics.
- Moving generated outputs and invalidating reports or relative references.

## Recommended execution order

1. Resolve the dirty-tree decision: determine whether deleted backend packages
   are intentional or incomplete work.
2. Restore/import-check the modular backend layer without changing semantics.
3. Add explicit backend protocols/facades with compatibility imports.
4. Add tests for each backend contract and run the baseline test suite.
5. Move concrete oAMF adapters behind compatibility re-exports, one stage at a
   time: segmentation, proposition, relation.
6. Relocate evaluation facades only after imports and metrics are unchanged.
7. Keep agentic pilots and outputs under an explicit experimental namespace.
8. Update README and docs links after each successful migration.

## Current safe action

The safe changes at this point are documentation-only: this plan and the short
architecture overview. No source package or output should be physically moved
until the deleted backend state is resolved and `python -m argument_mining --help`
works again.
