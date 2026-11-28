# Frozen CasiMedicos-Arg validation evaluation

This experiment evaluates the frozen pipeline on every CasiMedicos-Arg `en/validation` row with non-null `text`. The four conditions are `CASE_ONLY`, `CASE_EVIDENCE`, `CASE_PROPOSITIONS`, and `CASE_XAIF`. The 20-case pilot predictions are reused; only previously unprocessed cases were sent through the pipeline and DecisionAgent. Failed cases are retained in `errors.json` and are never replaced.

Gold answers are stored separately from model inputs and are opened only after predictions have been written. TEST is not read. EvidenceRecords, propositions, and xAIF remain under `runs/<case_id>/` and are referenced by `config.json`.

Reproduce selection with:

```powershell
.\.venv\Scripts\python.exe -X utf8 experiments\casimedicos_decision_validation\prepare_validation.py --output data\external\casimedicos_arg\validation_all_eligible_v1 --seed 42 --n 55
```

The frozen pipeline uses `experiments/casimedicos_decision_validation/run_e2e_batch.py`; decision inference uses `run_decision_batch.py`. Consolidate already-generated results with:

```powershell
.\.venv\Scripts\python.exe -X utf8 experiments\casimedicos_decision_validation\aggregate_validation55.py --output runs\decision_evaluation\validation55_frozen_gpt41mini_20260928
```
