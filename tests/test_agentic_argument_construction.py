import csv
from pathlib import Path

from argument_mining.agentic.candidates import all_directed_pairs
from argument_mining.agentic.dataset import adapt_row, adapt_csv
from argument_mining.agentic.models import AgenticArgumentComponent


def test_directed_pairs_include_both_directions_and_no_self():
    items = [AgenticArgumentComponent(component_id=f"c{i}", case_id="x", component_type="claim",
             text=str(i), start_char=i, end_char=i+1, source_kind="casimedicos") for i in range(3)]
    pairs = all_directed_pairs(items)
    assert len(pairs) == 6
    assert {(p.source_component_id, p.target_component_id) for p in pairs} == {
        ("c0","c1"),("c0","c2"),("c1","c0"),("c1","c2"),("c2","c0"),("c2","c1")}


def test_casimedicos_adapter_extracts_gold_and_relation():
    row = {
        "id": "demo",
        "text": "[['Evidence', 'supports', 'this'], ['Target', 'claim']]",
        "labels": "[['B-Premise', 'I-Premise', 'I-Premise'], ['B-Claim', 'I-Claim']]",
        "relations": "[['Evidence supports this', 'Target claim', 'Support']]",
    }
    case = adapt_row(row)
    assert case.text == "Evidence supports this\nTarget claim"
    assert [x.component_type for x in case.gold_components] == ["premise", "claim"]
    assert len(case.gold_relations) == 1
    assert case.gold_relations[0].relation_type == "support"
    assert case.relation_mapping_warnings == []


def test_adapter_writes_manifest(tmp_path: Path):
    source = tmp_path / "validation.csv"
    with source.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=["id","text","labels","relations"]); w.writeheader()
        w.writerow({"id":"1", "text":"[['A']]", "labels":"[['B-Claim']]", "relations":"[]"})
    output = tmp_path / "out"
    manifest = adapt_csv(source, output, 1)
    assert manifest[0]["components"] == 1
    assert (output / "1" / "gold_components.json").exists()


def test_relation_pair_batching():
    from argument_mining.agentic.models import CandidatePair
    from argument_mining.agentic.relations import batched_pairs
    pairs = [CandidatePair(source_component_id=f"s{i}", target_component_id=f"t{i}") for i in range(7)]
    batches = list(batched_pairs(pairs, batch_size=3))
    assert [len(x) for x in batches] == [3, 3, 1]