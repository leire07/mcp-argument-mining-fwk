# Agentic argument construction: emergency experimental path

This package is deliberately **parallel** to the existing oAMF implementation. DSG, SPG, SARIM, AbstRCT, retrieval, MCP and the current xAIF exporter are not removed or modified.

## Why this path exists

The existing CasiMedicos pilot showed a structural transfer problem: SPG preserves the segmented text and SARIM classified every unordered within-passage pair as RA in case `402_183`. The oAMF path is therefore retained as a baseline, not silently repaired or overwritten.

The proposed path separates two tasks:

1. `ComponentAgent`: extract exact text spans as `Premise` or `Claim` using clinical context.
2. `RelationAgent`: classify every directed candidate pair as `Support`, `Attack` or `None`.

`None` is mandatory. Shared topic or semantic similarity is not sufficient for Support.

## Controlled benchmark

CasiMedicos-Arg is used only as a human-gold benchmark. The official Hugging Face representation contains `id`, tokenised `text`, BIO `labels`, and relation triplets `<argument1, argument2, relation>`. The adapter never creates silver labels.

Start with five **validation** examples, not test. Keep test untouched until the design is frozen.

## Real application

The MCP/RAG path remains the application architecture:

`ClinicalCase -> coordinator -> guideline/literature agents -> MCP -> EvidenceRecords -> ComponentAgent -> RelationAgent -> xAIF`

The benchmark and the application serve different purposes. CasiMedicos-Arg measures agreement with human argument annotations on annotated text. Retrieved internet evidence has no CasiMedicos gold, so the end-to-end application is evaluated separately for provenance, structural validity and carefully scoped qualitative analysis.

## First command

Download the official English validation CSV locally, then run:

```powershell
python -m argument_mining.agentic adapt-casimedicos `
  --source path\to\validation_en.csv `
  --output outputs\agentic_argument_construction\validation_5 `
  --max-cases 5
```

Inspect `manifest.json` and `relation_mapping_warnings.json` before making any LLM calls. A high number of relation endpoint mapping warnings is a blocker: fix the adapter rather than dropping gold silently.

## Important current boundary

The adapter reconstructs a deterministic benchmark string from the tokenised Hugging Face `text` field. Its character offsets are offsets in that reconstructed string, **not original-document offsets**. This is explicit to avoid overstating provenance.
