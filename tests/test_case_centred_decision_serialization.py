import json
import tempfile
import unittest
from pathlib import Path

from clinical_decision.models import Condition
from clinical_decision.serialization import build_prediction_input, serialize_propositions, serialize_xaif


class CaseCentredDecisionSerializationTests(unittest.TestCase):
    def setUp(self):
        self.propositions = {"propositions": [
            {"proposition_id": "pc", "text": "Patient finding", "source_span": {
                "origin_type": "clinical_case", "clinical_case_id": "case_1"}},
            {"proposition_id": "pe", "text": "External finding", "source_span": {
                "origin_type": "external_evidence", "evidence_id": "ev_1"}},
        ]}
        self.xaif = {
            "AIF": {"nodes": [
                {"nodeID": 1, "type": "I", "text": "Patient finding"},
                {"nodeID": 2, "type": "I", "text": "External finding"},
                {"nodeID": 3, "type": "RA", "text": "Default Inference"},
            ], "edges": [
                {"edgeID": 1, "fromID": 1, "toID": 3},
                {"edgeID": 2, "fromID": 3, "toID": 2},
            ]},
            "frameworkTrace": {"proposition_mappings": [
                {"proposition_id": "pc", "i_node_id": 1, "origin_type": "clinical_case",
                 "clinical_case_id": "case_1", "evidence_id": None},
                {"proposition_id": "pe", "i_node_id": 2, "origin_type": "external_evidence",
                 "clinical_case_id": None, "evidence_id": "ev_1"},
            ]},
        }
        self.provenance = {"propositions": [
            {"proposition_id": "pc", "origin_type": "clinical_case", "original_source": None},
            {"proposition_id": "pe", "origin_type": "external_evidence", "original_source": {
                "document_id": "PMID:1", "title": "Title", "source": "pubmed", "url": "https://example.test"}},
        ]}

    def test_case_propositions_has_two_sections_and_no_relations_or_gold(self):
        text = serialize_propositions(self.propositions)
        self.assertIn("CLINICAL PROPOSITIONS:", text)
        self.assertIn("EXTERNAL PROPOSITIONS:", text)
        self.assertNotIn("RELATIONS:", text)
        self.assertNotIn("gold", text.casefold())

    def test_case_xaif_is_text_projection_with_required_sections(self):
        text = serialize_xaif(self.xaif, self.provenance)
        for heading in ("CLINICAL ARGUMENTS:", "EXTERNAL ARGUMENTS:", "RELATIONS:", "SOURCES:"):
            self.assertIn(heading, text)
        self.assertIn("SUPPORTS", text)
        self.assertNotIn('"AIF"', text)
        self.assertNotIn("gold", text.casefold())

    def test_prediction_input_does_not_require_or_read_gold(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "00_input.json").write_text(json.dumps({
                "case_id": "case_1", "clinical_case": "Patient finding",
                "question": "Question?", "options": ["A", "B"]}), encoding="utf-8")
            (root / "05_propositions.json").write_text(json.dumps(self.propositions), encoding="utf-8")
            value = build_prediction_input(root, Condition.CASE_PROPOSITIONS)
            self.assertEqual(value.case_id, "case_1")
            self.assertNotIn("gold", value.condition_context.casefold())


if __name__ == "__main__":
    unittest.main()
