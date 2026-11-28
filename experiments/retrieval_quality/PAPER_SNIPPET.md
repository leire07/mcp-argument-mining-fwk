# Paper material

## Experimental Setup

Following the motivation of granular evaluation frameworks such as MIRA-Ev, we complement downstream question-answering accuracy with a direct assessment of retrieval quality. Since CasiMedicos-Arg does not provide exhaustive gold annotations for external medical evidence, global retrieval recall cannot be computed. We assess retrieved EvidenceRecords for relevance and usefulness on a reproducible sample of 20 cases, and report evidence-level precision together with case-level coverage. The sample reuses the pre-existing seed-42 selection from the 55 eligible validation cases, independently of downstream outcomes. All records are taken from frozen runs; retrieval is not repeated. In this preliminary evaluation, OpenAI Codex assigned three-level relevance and binary answer-usefulness labels from the clinical case, question, options, and retrieved passage, without access to the correct answer, dataset argument annotations, downstream predictions, or retrieval-agent assessments. These labels are AI assessments rather than independent human gold.

## Results table template

```latex
\begin{table}[t]
\centering
\caption{Manual retrieval-quality evaluation on the reproducible CasiMedicos-Arg validation sample.}
\label{tab:retrieval-quality}
\begin{tabular}{lr}
\toprule
Metric & Value \\
\midrule
Cases evaluated & 20 \\
EvidenceRecords annotated & 118 \\
Strict relevance precision & 0.7373 \\
Broad relevance rate & 1.0000 \\
Useful evidence rate & 0.7627 \\
Case relevance coverage & 0.9000 \\
Case useful coverage & 0.9000 \\
Mean relevant records per case & 4.35 \\
Mean useful records per case & 4.50 \\
\bottomrule
\end{tabular}
\end{table}
```

## Discussion limitation

The evaluation characterises the quality of the passages returned by the implemented retrieval process, but it cannot establish how much relevant evidence was missed. PubMed and Europe PMC have no exhaustive case-specific gold set for CasiMedicos-Arg, so a corpus-wide retrieval recall measure would be unsupported. The case-level coverage measures indicate the presence of at least one AI-assessed relevant or useful retrieved record, not completeness of the external evidence base; independent human validation is needed before interpreting the labels as human judgment.
