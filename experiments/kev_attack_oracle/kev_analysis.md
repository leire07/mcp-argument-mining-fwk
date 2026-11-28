# Kev feasibility analysis

## Version and checkpoint

- Official repository: <https://github.com/jaredpalmer/kev>
- Pinned repository commit: `557598fced1dada75dfbf36ed144dce309ac6ceb`
- Checkpoint: `jaredpalmer/kev-0.8b`
- Base: `Qwen/Qwen3.5-0.8B-Base`
- Architecture: rank-16 LoRA adapter plus a pointer head. Kev performs no text generation.
- Backend for this experiment: official Torch backend on CPU, fp32, calibrated checkpoint temperature.

Kev-0.8B is the smallest current checkpoint and the only reasonable first
choice for a 16 GB CPU-only machine. The 4B and 9B checkpoints are excluded.

## State and question

The official System One contract receives one shared `state` and one or more
typed questions. A `noul` question is encoded as two ordered options, false and
true. The pointer head returns a softmax probability for each option; the API
reports the probability of true as `noul`.

For every oracle pair, `state` contains only the operational definition, the
direction, the same six TRAIN examples, and the evaluated source and target.
The question is a single `noul` item asking whether SOURCE attacks TARGET.
ATTACK is selected only when `p(true) > p(false)`.

Clinical case, exam question, options, correct answer, retrieval, evidence,
provenance and the evaluated gold relation are absent from model input.

## Instructions and few-shot use

Kev accepts arbitrary text or structured content as state and arbitrary
instructions and criteria per question. The examples are therefore placed in
the shared state and remain fixed for all 12 predictions. This is a supported
input shape, although the released checkpoint was not specifically trained for
CasiMedicos relation mining or for this particular in-context demonstration
format. Results are a domain-transfer feasibility diagnostic.

## CPU feasibility and limits

The official model implementation explicitly uses eager attention on CPU. A
0.8B fp32 backbone requires about 3.2 GB for weights alone; adapter, pointer
head, activations, tokenizer, merge-time copies and Python overhead raise peak
RAM. A practical expectation is roughly 5–8 GB, compatible with 16 GB total
RAM when enough memory is available. CPU latency is not benchmarked upstream,
so the experiment records observed time.

Kev training used states of at most 384 tokens. Serving accepts states up to
8,192 tokens, but the official code documents longer states as untested. The
exact encoded token count is recorded for every prediction.

Kev requires Python 3.12–3.13, Torch 2.6–2.8, Transformers 5.17+ and PEFT
0.21+. It is installed in an environment belonging to the pinned official
checkout, separate from the project's existing environment.

## Observed local execution

- Checkpoint snapshot: `54f4f8777356cd5bbbb6c6919c657f26e6f2f6d8`
- Base revision: `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`
- Runtime: Python 3.13.0, Torch 2.8.0+cpu, fp32
- Peak process RSS: 2.085 GB
- Model inference for 12 pairs: 135.54 seconds
- Total run including initial checkpoint resolution/load: 352.20 seconds
- Encoded state length: 495–535 tokens, above the 384-token training-state
  limit but within the official 8,192-token serving limit

The model ran successfully on the local CPU. The reference PyTorch fallbacks
for `causal_conv1d` and `flash-linear-attention` were used; they are correct but
slower than the optional GPU kernels.
