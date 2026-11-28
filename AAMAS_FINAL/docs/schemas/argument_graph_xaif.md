# ArgumentGraph / xAIF

**Purpose:** represent the final argument graph. **Producer:** `ArgumentGraphPort`; the current adapter serializes xAIF. **Consumers:** downstream reasoning, visualization, and evaluation.

The canonical contract contains `graph_id`, `format`, `payload`, `proposition_node_map`, and `relation_node_map`. In xAIF, propositions are I-nodes connected to L-nodes through YA-nodes. Support, Attack, and Rephrase are represented by RA, CA, and MA nodes.

Reduced example:

```json
{"AIF":{"nodes":[{"nodeID":2,"text":"Proposition text","type":"I"}],"edges":[]},"frameworkTrace":{"schemaVersion":"1.0","run_id":"example-001"}}
```

The canonical maps link proposition and relation IDs to nodes in the concrete graph format.

