# Retrieval annotation guidelines

The completed `retrieval_annotation.csv` was labelled by OpenAI Codex after the protocol was changed from human annotation to AI annotation. These labels are not independent human gold and must be described as AI-assessed retrieval quality unless subsequently reviewed by human annotators.

## Unit and information available

Annotate one row (one frozen `EvidenceRecord`) at a time. Judge the passage against the clinical case, question, and candidate options in the corresponding file under `data/external/casimedicos_arg/validation_seed42_n20_v3/cases/<case_id>.json`. Do not inspect the correct answer, dataset labels, or argument relations. The `assessments` stored by retrieval agents are not human gold and must not be consulted for annotation.

## Relevance label

- **2 — Relevant:** the passage directly addresses the clinical problem, question, diagnosis, treatment, criterion, recommendation, contraindication, or another decision-relevant medical issue in the case.
- **1 — Partially relevant:** the passage concerns the same clinical topic but is indirect, generic, incomplete, or only weakly applicable to the specific question.
- **0 — Irrelevant:** the passage does not provide information meaningfully related to the clinical question or decision.

Include information that directly establishes or challenges a diagnosis, management action, diagnostic criterion, contraindication, or distinction between options. Treat mere keyword overlap, a different population/intervention without a useful connection, background without decision value, or a passage about an unrelated condition as partial or irrelevant according to its actual relation to the case.

## Usefulness label

- **1 — Useful for answering:** the passage contains information that could distinguish answer options, support or reject an option, or clarify the clinical decision.
- **0 — Not useful for answering:** it does not contribute information that could help choose among the options.

Relevance and usefulness are separate judgments. A passage may be clinically related (`relevance_label=1` or `2`) while remaining too general to help answer (`usefulness_label=0`). Do not infer usefulness from the source type or title alone; judge the supplied `passage_text`.

## Procedure

1. Open the case file named by `case_id` and read only `clinical_case`, `question`, and `options`.
2. Read the EvidenceRecord title, query, and full passage.
3. Assign relevance first, then usefulness independently.
4. Record uncertainties or decisive details in `annotation_notes`.
5. Do not consult correct-answer fields, CasiMedicos argument labels/relations, agent assessments, downstream predictions, or outputs from another annotator.

## Real unlabelled examples from the selected records

These examples identify genuine rows to calibrate the task; no label is suggested.

1. **Case `571_170`, `ev_e1f9ec5eb8c7d8de6f9d32e8`** — “Hyponatremia associated with selective serotonin-reuptake inhibitors in older adults.” The passage discusses risk factors, timing, mechanism, and management of SSRI-associated hyponatremia. Compare it with the case question and options before judging.
2. **Case `121_114`, `ev_c9b15338560dec3bfd80f3f8`** — “Chagas Disease.” The passage describes *Trypanosoma cruzi* infection and its epidemiology. Decide whether the population, condition, and decision described apply to the case rather than relying on title similarity.
3. **Case `233_104`, `ev_67811123568d58d92f85aa9c`** — “Evaluation of the gastrointestinal tract in premenopausal women with iron deficiency anemia.” The passage reports clinically important endoscopic lesions. Consider separately whether it is on-topic and whether it can distinguish any candidate option.
4. **Case `354_166`, `ev_4a004db9c0b1a54e9da40b2a`** — “Hypertension in Pregnancy: A Diagnostic and Therapeutic Overview.” The passage distinguishes chronic from gestational hypertension. Use only the supplied passage, even if the full document might contain additional information.
5. **Case `467_92`, `ev_1a42ab75b769f624a52f6d2a`** — “Lumbar Plexus Disorders Presenting as Low Back Pain.” The passage discusses spinal and extra-spinal causes of low back pain. A matching query is not sufficient by itself; assess the returned passage.

## Scope limitation

CasiMedicos-Arg does not provide an exhaustive gold set of all relevant external passages in PubMed or Europe PMC. This protocol therefore evaluates evidence-level precision/rates and case-level coverage over retrieved records. It does not estimate exhaustive retrieval recall.
