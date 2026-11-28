import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import visualize_decision_context as visualizer


class DecisionContextVisualizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run_dir = Path(self.temp.name) / "run"
        self.run_dir.mkdir()
        self.output = Path(self.temp.name) / "figure.svg"
        self.case = {
            "case_id": "case_1",
            "clinical_case": "Patient has a documented clinical scenario.",
            "question": "Which option should be selected?",
            "options": ["1- First option", "2- Second option", "3- Third option"],
        }
        self.evidence = [
            {"evidence_id": "ev1", "passage_text": "Real passage one.", "document_id": "PMID:111",
             "title": "Source One", "source": "pubmed", "pmid": "111", "url": "https://pubmed/111"},
            {"evidence_id": "ev2", "passage_text": "Real passage two.", "document_id": "PMID:222",
             "title": "Source Two", "source": "pubmed", "pmid": "222", "url": "https://pubmed/222"},
        ]
        self.xaif = {
            "AIF": {
                "nodes": [
                    {"nodeID": 1, "type": "I", "text": "Proposition one"},
                    {"nodeID": 2, "type": "I", "text": "Proposition two"},
                    {"nodeID": 3, "type": "I", "text": "Proposition three"},
                    {"nodeID": 10, "type": "RA", "text": "Inference"},
                    {"nodeID": 11, "type": "CA", "text": "Conflict"},
                ],
                "edges": [
                    {"edgeID": 1, "fromID": 1, "toID": 10},
                    {"edgeID": 2, "fromID": 10, "toID": 2},
                    {"edgeID": 3, "fromID": 1, "toID": 11},
                    {"edgeID": 4, "fromID": 11, "toID": 3},
                ],
            },
            "oamfTrace": {"claim_mappings": [
                {"claim_id": "p1", "i_node_id": 1, "evidence_id": "ev1"},
                {"claim_id": "p2", "i_node_id": 2, "evidence_id": "ev1"},
                {"claim_id": "p3", "i_node_id": 3, "evidence_id": "ev2"},
            ]},
        }
        self.provenance = {"propositions": [
            {"proposition_id": "p1", "evidence_id": "ev1", "original_source": self.evidence[0]},
            {"proposition_id": "p2", "evidence_id": "ev1", "original_source": self.evidence[0]},
            {"proposition_id": "p3", "evidence_id": "ev2", "original_source": self.evidence[1]},
        ]}
        self._write("00_input.json", self.case)
        self._write("03_evidence_records.json", self.evidence)
        self._write("08_graph.predicted.xaif.json", self.xaif)
        self._write("09_provenance.json", self.provenance)
        (self.run_dir / "gold_answer.private.json").write_text("THIS MUST NEVER BE READ", encoding="utf-8")

    def _write(self, name, value):
        (self.run_dir / name).write_text(json.dumps(value), encoding="utf-8")

    def generate(self, **kwargs):
        return visualizer.generate(self.run_dir, self.output, max_nodes=3, focus_node="p1", **kwargs)

    def test_gold_is_never_read(self):
        original = Path.read_text

        def guarded(path, *args, **kwargs):
            if "gold" in path.name.casefold():
                raise AssertionError("gold file was read")
            return original(path, *args, **kwargs)

        with patch.object(Path, "read_text", guarded):
            summary = self.generate()
        self.assertEqual(summary["proposition_ids"], ["p1", "p2", "p3"])

    def test_no_propositions_or_relations_are_created(self):
        parsed = visualizer.parse_xaif(copy.deepcopy(self.xaif))
        original_props = {p["proposition_id"] for p in parsed["propositions"]}
        original_relations = {(r["source"], r["target"], r["xaif_type"]) for r in parsed["relations"]}
        summary = self.generate()
        shown_relations = {(r["source"], r["target"], r["xaif_type"]) for r in summary["relations"]}
        self.assertTrue(set(summary["proposition_ids"]).issubset(original_props))
        self.assertTrue(shown_relations.issubset(original_relations))

    def test_ra_and_ca_are_rendered_as_support_and_attack(self):
        summary = self.generate()
        svg = self.output.read_text(encoding="utf-8")
        self.assertEqual((summary["support"], summary["attack"]), (1, 1))
        self.assertIn(">Support<", svg)
        self.assertIn(">Attack<", svg)

    def test_provenance_comes_from_real_artifacts(self):
        self.generate()
        svg = self.output.read_text(encoding="utf-8")
        for value in ("ev1", "PMID:111", "https://pubmed/111", "Real passage one."):
            self.assertIn(value, svg)

    def test_case_question_and_options_are_outside_xaif_group(self):
        self.generate()
        svg = self.output.read_text(encoding="utf-8")
        decision_input = svg.split('<g id="decision-input">', 1)[1].split("</g>", 1)[0]
        graph = svg.split('<g id="xaif-argument-graph">', 1)[1].split("</g>", 1)[0]
        self.assertIn("Clinical Case", decision_input)
        self.assertIn("Which option should be selected?", decision_input)
        self.assertIn("First option", decision_input)
        self.assertNotIn("First option", graph)
        self.assertNotIn("Patient has", graph)

    def test_subgraph_selection_does_not_modify_original_graph(self):
        parsed = visualizer.parse_xaif(copy.deepcopy(self.xaif))
        before = copy.deepcopy(parsed)
        selected = visualizer.select_subgraph(parsed, max_nodes=2, proposition_ids=["p1", "p3"])
        self.assertEqual(parsed, before)
        self.assertEqual(selected["selected_ids"], ["p1", "p3"])
        self.assertEqual([(r["source"], r["target"], r["relation"]) for r in selected["relations"]],
                         [("p1", "p3", "Attack")])


if __name__ == "__main__":
    unittest.main()
