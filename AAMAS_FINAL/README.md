# AAMAS Framework

Code and artifacts for the architecture presented in the paper. The framework transforms a clinical case and external evidence into a traceable argument graph through a ports-and-adapters architecture:

```text
ClinicalCase -> planning/retrieval -> EvidenceRecord[]
-> segmentation -> propositions -> relations -> xAIF
-> traceability.json + run_manifest.json
```

The core (`domain`, `ports`, `agents`, `pipeline`, and `provenance`) does not depend on a particular planning provider, MCP, PubMed, Europe PMC, DSG, SPG, SARIM, or xAIF. These technologies are connected through replaceable adapters. SARIM is retained exclusively as the experimental relation-identification backend used in the frozen configuration.

## Reproducible execution without external services

Python 3.11 or later is required.

```bash
python -m pip install -e .
python scripts/run_offline_example.py --output runs/reviewer-example
```

The command executes all six architecture ports and generates the numbered artifacts, xAIF graph, `traceability.json`, traceability metrics, and `run_manifest.json`. It uses deterministic local adapters so reviewers can inspect the complete flow without credentials or external endpoints. A reference output is provided in `runs/example/`.

The same execution through the installed CLI is:

```bash
aamas-framework --case examples/case.json --output runs/reviewer-example \
  --factory examples.example_factory:build_pipeline --run-id reviewer-example
```

## Experimental configuration

`configs/frozen_pipeline.yaml` documents DSG, SPG, and the experimental SARIM backend used to produce the frozen artifacts. Their adapters are under `src/aamas_framework/adapters/`; a composition factory injects the corresponding client or runner without changing the core. The reproducible example does not invoke external endpoints.

Final results for the 55 eligible CasiMedicos-Arg validation cases are provided in `evaluation/results/`: configuration, per-case predictions, summary, and errors. The test split is neither included nor used.

- Architecture: [docs/architecture.md](docs/architecture.md)
- Traceability: [docs/traceability.md](docs/traceability.md)
- Artifact schemas: [docs/schemas/](docs/schemas/)
- Editable and exported figure: [docs/architecture-paper.excalidraw](docs/architecture-paper.excalidraw), [SVG](docs/architecture-paper.svg), [PNG](docs/architecture-paper-preview.png)

