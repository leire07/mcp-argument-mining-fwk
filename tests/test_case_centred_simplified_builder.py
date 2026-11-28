import copy
import unittest

from clinical_decision.serialization import serialize_xaif
from experiments.casimedicos_case_centred_final.build_case import build_provenance, empty_xaif, integrate_xaif


class SimplifiedCaseCentredBuilderTests(unittest.TestCase):
    def setUp(self):
        self.external = [
            {"proposition_id": "e1", "text": "External one", "source_span_id": "se1",
             "evidence_id": "ev1", "origin_type": "external_evidence",
             "source_span": {"span_id": "se1", "text": "External one", "start_char": 0,
                             "end_char": 12, "origin_type": "external_evidence", "evidence_id": "ev1"}},
            {"proposition_id": "e2", "text": "External two", "source_span_id": "se2",
             "evidence_id": "ev1", "origin_type": "external_evidence",
             "source_span": {"span_id": "se2", "text": "External two", "start_char": 13,
                             "end_char": 25, "origin_type": "external_evidence", "evidence_id": "ev1"}},
        ]
        self.clinical = [{
            "proposition_id": "c1", "text": "Patient finding", "source_span_id": "sc1",
            "evidence_id": None, "clinical_case_id": "case1", "origin_type": "clinical_case",
            "source_span": {"span_id": "sc1", "text": "Patient finding", "start_char": 0,
                            "end_char": 15, "origin_type": "clinical_case",
                            "clinical_case_id": "case1", "evidence_id": None},
        }]
        self.graph = {
            "AIF": {"nodes": [
                {"nodeID": 0, "text": "External one", "type": "L"},
                {"nodeID": 1, "text": "YA", "type": "YA"},
                {"nodeID": 2, "text": "External one", "type": "I"},
                {"nodeID": 3, "text": "External two", "type": "L"},
                {"nodeID": 4, "text": "YA", "type": "YA"},
                {"nodeID": 5, "text": "External two", "type": "I"},
                {"nodeID": 6, "text": "Default Inference", "type": "RA"},
            ], "edges": [
                {"edgeID": 0, "fromID": 0, "toID": 1}, {"edgeID": 1, "fromID": 1, "toID": 2},
                {"edgeID": 2, "fromID": 3, "toID": 4}, {"edgeID": 3, "fromID": 4, "toID": 5},
                {"edgeID": 4, "fromID": 2, "toID": 6}, {"edgeID": 5, "fromID": 6, "toID": 5},
            ], "locutions": [], "participants": []},
            "text": {"txt": "External one\nExternal two"},
            "oamfTrace": {"claim_mappings": [
                {"claim_id": "e1", "evidence_id": "ev1", "span_id": "se1", "i_node_id": 2},
                {"claim_id": "e2", "evidence_id": "ev1", "span_id": "se2", "i_node_id": 5},
            ]},
        }
        self.relations = {"predictions": [{"source_id": "e1", "target_id": "e2",
                                            "prediction": "SUPPORT", "relation_id": "r1"}]}

    def test_integration_only_appends_clinical_nodes(self):
        old_nodes = copy.deepcopy(self.graph["AIF"]["nodes"])
        old_edges = copy.deepcopy(self.graph["AIF"]["edges"])
        graph, audit = integrate_xaif(self.graph, self.clinical, self.external, self.relations, "case1")
        self.assertEqual(graph["AIF"]["nodes"][:len(old_nodes)], old_nodes)
        self.assertEqual(graph["AIF"]["edges"][:len(old_edges)], old_edges)
        self.assertEqual(audit["historical_relations"], 1)
        self.assertEqual(graph["frameworkTrace"]["new_relations_generated"], 0)
        self.assertFalse(graph["frameworkTrace"]["sarim_called"])

    def test_combined_provenance_and_serialization(self):
        graph, _ = integrate_xaif(self.graph, self.clinical, self.external, self.relations, "case1")
        historical = {"indices": {"spans": {"se1": "ev1", "se2": "ev1"}},
                      "propositions": [
                          {"proposition_id": "e1", "span_id": "se1", "evidence_id": "ev1",
                           "original_source": {"document_id": "PMID:1", "title": "T", "source": "pubmed",
                                               "url": "https://example.test", "provenance": [{
                                                   "retrieved_by": "literature_agent", "tool": "search_literature",
                                                   "retrieval_query": "query"}]}},
                          {"proposition_id": "e2", "span_id": "se2", "evidence_id": "ev1",
                           "original_source": {"document_id": "PMID:1", "title": "T", "source": "pubmed",
                                               "url": "https://example.test", "provenance": [{
                                                   "retrieved_by": "literature_agent", "tool": "search_literature",
                                                   "retrieval_query": "query"}]}},
                      ], "relations": []}
        provenance, trace, metrics = build_provenance(
            historical, self.external + self.clinical, graph, self.relations, "case1")
        clinical = next(x for x in trace["propositions"] if x["origin_type"] == "clinical_case")
        self.assertIsNone(clinical["evidence_id"])
        self.assertEqual(clinical["source_artifact"]["json_pointer"], "/clinical_case")
        self.assertEqual(metrics["external_traceable_to_retrieval_agent_tool_query"], 2)
        rendered = serialize_xaif(graph, provenance)
        self.assertIn("CLINICAL ARGUMENTS:", rendered)
        self.assertIn("EXTERNAL ARGUMENTS:", rendered)
        self.assertIn("SUPPORTS", rendered)
        self.assertNotIn("gold", rendered.casefold())

    def test_empty_external_evidence_still_builds_clinical_graph(self):
        graph, audit = integrate_xaif(empty_xaif(), self.clinical, [], {"predictions": []}, "case1")
        self.assertEqual(sum(x["type"] == "I" for x in graph["AIF"]["nodes"]), 1)
        self.assertEqual(audit["historical_relations"], 0)
        self.assertEqual(graph["frameworkTrace"]["proposition_mappings"][0]["origin_type"],
                         "clinical_case")


if __name__ == "__main__":
    unittest.main()
