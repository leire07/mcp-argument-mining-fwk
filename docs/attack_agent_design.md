# AttackAgent design

## Scope

This experiment isolates Attack detection from Support construction, candidate
generation, component extraction, retrieval, and xAIF. A single `AttackAgent`
receives the reconstructed clinical context and one directed source/target pair.
It returns a binary `attack` decision plus internal mechanism signals. These
signals are not new dataset labels and do not create new xAIF structures.

## Scientific inspiration and difference

Jo et al. (2021), *Classifying Argumentative Relations Using Logical Mechanisms
and Argumentation Schemes*, motivate analysing relations through distinct
mechanisms including factual consistency, sentiment coherence, causal relation,
and normative relation. This implementation uses only the general idea of
interpretable mechanism decomposition. It does not reproduce their semantic
modules, Probabilistic Soft Logic, training setup, or model.

Ye and Teufel (2024), *Computational Modelling of Undercuts in Real-world
Arguments*, distinguish direct attacks from undercuts, where an undercut
challenges the relation between a premise and conclusion rather than necessarily
denying either statement. Here `undercut` is only an internal signal for a binary
Attack decision. It does not create attacks on relations, RA nodes, or new xAIF.

## Operationalization

The single agent evaluates factual conflict, causal obstruction/exception,
negative or refuting consequence, normative/practical conflict, and undercut.
Attack requires a clear directed argumentative reason against the target. Topic
overlap and merely different alternatives are insufficient. No transitive attacks
are inferred and gold relation labels are not supplied.

## Diagnostic

The first run uses exactly the 12 endpoints from the existing oracle relation
diagnostic: nine gold Support pairs as negative examples and three gold Attack
pairs as positives. Gold labels are loaded by the runner only after prediction.
Confidence is requested as `null` and is not interpreted as calibrated.

References:

- Jo et al. (2021): https://aclanthology.org/2021.tacl-1.44/
- Ye and Teufel (2024): https://aclanthology.org/2024.argmining-1.6/
