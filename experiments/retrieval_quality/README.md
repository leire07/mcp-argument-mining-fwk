# Retrieval-quality evaluation

This experiment evaluates the frozen external `EvidenceRecord`s used by the final case-centred experiment. It reuses the existing seed-42 sample of 20 cases drawn from the 55 eligible CasiMedicos-Arg validation cases. No retrieval, downstream prediction, or historical artifact is rerun or modified.

The annotation file contains one row per retrieved record. Following a change to the original protocol, its `relevance_label` and `usefulness_label` fields were completed by OpenAI Codex using [ANNOTATION_GUIDELINES.md](ANNOTATION_GUIDELINES.md). The assistant used only the case, question, options, and frozen EvidenceRecord; it did not use correct answers, dataset argument annotations, downstream predictions, or retrieval-agent assessments. The resulting labels are AI annotations, not independent human gold. Case `531_58` remains in the case-level denominator even though its frozen retrieval output is empty. If an EvidenceRecord has provenance from more than one retrieval agent, `retrieved_by` preserves the agent names separated by `|`; per-agent metrics count that record once for each contributing agent.

To reproduce the metrics from the 118 annotated rows, run:

```powershell
python experiments/retrieval_quality/evaluate_retrieval.py
```

In the current repository environment, the equivalent tested command is:

```powershell
.\.venv313\Scripts\python.exe -X utf8 experiments\retrieval_quality\evaluate_retrieval.py
```

The script validates labels, duplicate IDs, selected cases, and frozen record counts before generating `metrics.json`, `metrics_summary.md`, `per_case_metrics.csv`, `per_source_metrics.csv`, and `per_agent_metrics.csv` in this directory.

Because no exhaustive external-evidence gold set exists for CasiMedicos-Arg, this study reports evidence-level precision/rates and case-level coverage. It does not report global retrieval recall. Existing agent `assessments` were excluded and were not used as annotation targets. A paper must disclose the AI annotator; independent human review would be needed to claim human-assessed retrieval quality.
