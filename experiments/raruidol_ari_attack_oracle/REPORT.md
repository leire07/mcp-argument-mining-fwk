# Raruidol ARI attack oracle comparison

## Scope

This isolated diagnostic evaluates relation classification only on the 12 fixed
CasiMedicos oracle pairs used in the earlier relation experiments (9 Support,
3 Attack). Gold endpoints are supplied; candidate generation and the main
pipeline are outside the experiment.

## Model and contract

- Models: `raruidol/ArgumentMining-MultiLD-ARI`,
  `raruidol/ArgumentMining-EN-ARI-AIF-RoBERTa_L`, and
  `raruidol/ArgumentMining-EN-ARI-Debate`
- Official code revision: `3c0711dcaa9635482db16d44ee301c6c9d4d7a8f`
- Input: `tokenizer(source_text, target_text)`
- Direction: `source_text -> target_text`
- MultiLD/Debate labels: `0=None`, `1=Support/RA`, `2=Attack/CA`
- AIF labels: `0=No-Relation`, `1=Inference`, `2=Conflict`, `3=Rephrase`
- Device: CPU; no training or tuning

The label mapping and pair order come from the official preprocessing and
inference code in `official_reference/`. The gold label was used only after
inference for evaluation.

## Results

| Model | Support F1 | Attack P | Attack R | Attack F1 | Attack detected | Macro-F1 S/A | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| MultiLD | 0.7368 | 0.0000 | 0.0000 | 0.0000 | 0/3 | 0.3684 | 0.5833 |
| AIF RoBERTa-L | 0.6667 | 0.0000 | 0.0000 | 0.0000 | 0/3 | 0.3333 | 0.4167 |
| English Debate | 0.8235 | 1.0000 | 0.6667 | 0.8000 | 2/3 | 0.8118 | 0.7500 |

English Debate confusion matrix:

| Gold | NONE | SUPPORT | ATTACK |
|---|---:|---:|---:|
| SUPPORT | 2 | 7 | 0 |
| ATTACK | 0 | 1 | 2 |

The English Debate checkpoint detected the Attack relations in cases `235_107`
and `266_138`, with `P(Attack)=0.6186` and `0.6249`, respectively. It classified
the Attack in `274_73` as Support (`P(Support)=0.9770`). It produced no false
positive Attack predictions among the nine gold Support pairs.

This small out-of-domain oracle test does not validate candidate generation and
does not establish general model quality. It shows that model choice matters on
the fixed CasiMedicos sample: the frozen English Debate checkpoint detects two
Attack relations that the MultiLD and AIF checkpoints miss.

