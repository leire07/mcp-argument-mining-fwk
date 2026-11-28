from ...domain.models import AdapterDescriptor, ArgumentGraph


class XAIFAdapter:
    descriptor = AdapterDescriptor(adapter="XAIFAdapter", backend="xAIF 2.0 serializer")

    def build(self, case, propositions, relations, run_id):
        nodes, edges = [], []
        proposition_nodes, relation_nodes = {}, {}
        proposition_mappings, relation_mappings = [], []
        next_node = next_edge = 0
        for proposition in propositions:
            l_id, ya_id, i_id = next_node, next_node + 1, next_node + 2
            next_node += 3
            nodes.extend([
                {"nodeID": l_id, "text": proposition.source_span.text, "type": "L"},
                {"nodeID": ya_id, "text": "Default Illocuting", "type": "YA"},
                {"nodeID": i_id, "text": proposition.text, "type": "I"},
            ])
            edges.extend([
                {"edgeID": next_edge, "fromID": l_id, "toID": ya_id},
                {"edgeID": next_edge + 1, "fromID": ya_id, "toID": i_id},
            ])
            next_edge += 2
            proposition_nodes[proposition.proposition_id] = i_id
            proposition_mappings.append({
                "proposition_id": proposition.proposition_id,
                "i_node_id": i_id,
                "span_id": proposition.source_span.span_id,
                "origin_type": proposition.source_span.origin_type,
                "clinical_case_id": proposition.source_span.clinical_case_id,
                "evidence_id": proposition.source_span.evidence_id,
            })
        relation_types = {"support": "RA", "attack": "CA", "rephrase": "MA"}
        relation_text = {"RA": "Default Inference", "CA": "Default Conflict", "MA": "Default Rephrase"}
        for relation in relations:
            if relation.relation_type == "none":
                continue
            if relation.source_proposition_id not in proposition_nodes or relation.target_proposition_id not in proposition_nodes:
                raise ValueError(f"Unknown relation endpoint: {relation.relation_id}")
            node_id = next_node
            next_node += 1
            kind = relation_types[relation.relation_type]
            nodes.append({"nodeID": node_id, "text": relation_text[kind], "type": kind})
            edges.extend([
                {"edgeID": next_edge, "fromID": proposition_nodes[relation.source_proposition_id], "toID": node_id},
                {"edgeID": next_edge + 1, "fromID": node_id, "toID": proposition_nodes[relation.target_proposition_id]},
            ])
            next_edge += 2
            relation_nodes[relation.relation_id] = node_id
            relation_mappings.append({
                "relation_id": relation.relation_id,
                "relation_node_id": node_id,
                "source_proposition_id": relation.source_proposition_id,
                "target_proposition_id": relation.target_proposition_id,
                "relation_type": relation.relation_type,
            })
        payload = {
            "AIF": {"nodes": nodes, "edges": edges, "locutions": [], "participants": [],
                    "schemefulfillments": None, "descriptorfulfillments": None},
            "dialog": False,
            "ova": [],
            "text": {"txt": "\n".join(p.text for p in propositions)},
            "frameworkTrace": {
                "schemaVersion": "1.1", "run_id": run_id,
                "proposition_mappings": proposition_mappings,
                "relation_mappings": relation_mappings,
            },
        }
        return ArgumentGraph(
            graph_id=f"graph_{case.case_id}_{run_id}", format="xAIF", payload=payload,
            proposition_node_map=proposition_nodes, relation_node_map=relation_nodes,
        )
