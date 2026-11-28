# English Debate ARI on CasiMedicos validation

## Frozen protocol

- Model: `raruidol/ArgumentMining-EN-ARI-Debate`
- Revision: `56f9c3dd394fac5168f56ba21c531aa6f4011a06`
- Input: the existing cleaned CasiMedicos validation JSONL, unchanged
- 742 directed pairs: 371 NONE, 273 SUPPORT, 98 ATTACK
- 63 source cases; 55 contain relation examples and 8 are empty
- Oracle endpoints: `tokenizer(source_text, target_text)`
- Decision rule: argmax; no threshold calibration, training, or tuning
- Gold labels were used only after inference
- TEST was not read

## Results

| Class | Precision | Recall | F1 | Gold | Correct |
|---|---:|---:|---:|---:|---:|
| NONE | 0.5543 | 0.1375 | 0.2203 | 371 | 51 |
| SUPPORT | 0.3926 | 0.8901 | 0.5448 | 273 | 243 |
| ATTACK | 0.6129 | 0.1939 | 0.2946 | 98 | 19 |

- Macro-F1 (SUPPORT/ATTACK): 0.4197
- Macro-F1 (three classes): 0.3532
- Accuracy: 0.4218
- Attack correct: 19/98
- Attack -> Support: 66
- Attack -> None: 13
- False-positive Attack: 12 (10 NONE and 2 SUPPORT)
- Detected Attack relations occur in 16 different cases

Confusion matrix:

| Gold / predicted | NONE | SUPPORT | ATTACK |
|---|---:|---:|---:|
| NONE | 51 | 310 | 10 |
| SUPPORT | 28 | 243 | 2 |
| ATTACK | 13 | 66 | 19 |

The larger evaluation confirms that the 2/3 oracle pilot was not purely an
interface artifact: the frozen model can output ATTACK on CasiMedicos and
correctly detects 19 official Attack relations. Recall remains low and the
model strongly overpredicts SUPPORT, so it is not ready to be treated as a
definitive relation backend.

## Biomedical model check

- TransforMED implements biomedical argument identification and Support/Attack
  relation classification over AbstRCT, but its public repository provides the
  training/evaluation implementation rather than a directly loadable pairwise
  Hugging Face checkpoint.
- `HiTZ/mbert-argmining-abstrct-en-es` is a biomedical token-classification
  checkpoint for argument components, not a Support/Attack relation classifier.
- The `EttoreCaputo/ARI-*-AbstRCT` repositories are medical ARI LoRA adapters for
  7B/8B instruction models. They are not hosted by an inference provider and
  their published setup uses 4-bit GPU-oriented bases; they are not a RoBERTa
  pair classifier suitable for the current CPU-only environment.
- Generic PubMedBERT relation-extraction checkpoints classify biomedical entity
  relations such as `treats`, `inhibits`, or `causes`; those labels are not
  argumentative Support/Attack and cannot be substituted directly.

