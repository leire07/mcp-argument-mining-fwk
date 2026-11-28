# CasiMedicos-Arg schema used by this repository

Official dataset: `HiTZ/casimedicos-arg` (CC BY 4.0). The dataset card describes four fields:

- `id`: question/case identifier.
- `text`: tokenised document, represented as a list of token lists.
- `labels`: BIO labels aligned with `text`, including `B/I-Premise` and `B/I-Claim` (other annotation layers may also occur and are ignored by this adapter).
- `relations`: triplets `<argument1, argument2, relation>` with `Support` or `Attack`.

The official English split sizes reported by the dataset card are train=434, validation=63, test=125 rows. The paper reports 558 distinct clinical cases; the Hugging Face English subset has 622 rows across its published splits, so code and paper should not casually equate "rows" with "distinct cases" without checking IDs.

The adapter uses only human gold Premise/Claim BIO labels and Support/Attack triplets. It does not fabricate gold claims, relations, or `None` labels. `None` exists only as a prediction option for candidate pairs.

Relation endpoint strings are mapped back to BIO components. Exact normalised-text matches are preferred; a conservative >=0.90 similarity fallback is recorded. Every non-mapped relation is written to `relation_mapping_warnings.json` and must be inspected before evaluation.
