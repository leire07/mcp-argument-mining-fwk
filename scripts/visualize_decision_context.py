"""Render the real CASE_XAIF decision context as a dependency-free SVG.

This is a read-only projection of packaged run artifacts. It never opens gold
files and never adds propositions or argumentative relations.
"""

from __future__ import annotations

import argparse
import copy
import html
import json
import textwrap
from pathlib import Path
from typing import Any


REQUIRED_ARTIFACTS = (
    "00_input.json",
    "03_evidence_records.json",
    "08_graph.predicted.xaif.json",
    "09_provenance.json",
)
GOLD_KEYS = {"gold", "gold_answer", "gold_option", "gold_label", "correct", "correct_answer", "answer_key"}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _forbidden_keys(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key.casefold() in GOLD_KEYS:
                found.append(key)
            found.extend(_forbidden_keys(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_forbidden_keys(child))
    return found


def load_artifacts(run_dir: Path) -> dict[str, Any]:
    """Open only the four declared, non-gold artifacts."""
    return {name: read_json(run_dir / name) for name in REQUIRED_ARTIFACTS}


def parse_xaif(xaif: dict[str, Any]) -> dict[str, Any]:
    aif = xaif["AIF"]
    nodes = {str(node["nodeID"]): node for node in aif["nodes"]}
    incoming: dict[str, list[str]] = {}
    outgoing: dict[str, list[str]] = {}
    for edge in aif["edges"]:
        source, target = str(edge["fromID"]), str(edge["toID"])
        outgoing.setdefault(source, []).append(target)
        incoming.setdefault(target, []).append(source)

    propositions: list[dict[str, Any]] = []
    claim_by_node: dict[str, str] = {}
    mapping_by_claim: dict[str, dict[str, Any]] = {}
    for mapping in xaif.get("oamfTrace", {}).get("claim_mappings", []):
        claim_id = str(mapping["claim_id"])
        node_id = str(mapping["i_node_id"])
        node = nodes.get(node_id)
        if not node or node.get("type") != "I":
            raise ValueError(f"Invalid I-node mapping for {claim_id}")
        item = {
            "proposition_id": claim_id,
            "i_node_id": node_id,
            "evidence_id": mapping.get("evidence_id"),
            "text": str(node.get("text", "")),
        }
        propositions.append(item)
        claim_by_node[node_id] = claim_id
        mapping_by_claim[claim_id] = item

    relations: list[dict[str, str]] = []
    for node in aif["nodes"]:
        kind = node.get("type")
        if kind not in {"RA", "CA"}:
            continue
        relation_node = str(node["nodeID"])
        sources = [claim_by_node[n] for n in incoming.get(relation_node, []) if n in claim_by_node]
        targets = [claim_by_node[n] for n in outgoing.get(relation_node, []) if n in claim_by_node]
        for source in sources:
            for target in targets:
                relations.append({
                    "relation_node_id": relation_node,
                    "source": source,
                    "target": target,
                    "xaif_type": kind,
                    "relation": "Support" if kind == "RA" else "Attack",
                })
    return {"propositions": propositions, "relations": relations, "mapping_by_claim": mapping_by_claim}


def select_subgraph(
    parsed: dict[str, Any], *, max_nodes: int, focus_node: str | None = None,
    proposition_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Select existing propositions and return their induced RA/CA subgraph."""
    if max_nodes < 1:
        raise ValueError("--max-nodes must be positive")
    if focus_node and proposition_ids:
        raise ValueError("Use either --focus-node or --proposition-ids, not both")
    propositions = parsed["propositions"]
    by_claim = {p["proposition_id"]: p for p in propositions}
    by_node = {p["i_node_id"]: p["proposition_id"] for p in propositions}

    if proposition_ids:
        missing = [item for item in proposition_ids if item not in by_claim]
        if missing:
            raise ValueError(f"Unknown proposition IDs: {missing}")
        selected_ids = list(dict.fromkeys(proposition_ids))[:max_nodes]
    elif focus_node:
        focus = focus_node if focus_node in by_claim else by_node.get(str(focus_node))
        if focus is None:
            raise ValueError(f"Unknown focus node/proposition: {focus_node}")
        incident = [r for r in parsed["relations"] if focus in {r["source"], r["target"]}]
        # Prefer one real edge of each available type, then retain original xAIF order.
        ordered: list[dict[str, str]] = []
        for label in ("Support", "Attack"):
            first = next((r for r in incident if r["relation"] == label), None)
            if first:
                ordered.append(first)
        ordered.extend(r for r in incident if r not in ordered)
        selected_ids = [focus]
        for relation in ordered:
            other = relation["target"] if relation["source"] == focus else relation["source"]
            if other not in selected_ids:
                selected_ids.append(other)
            if len(selected_ids) >= max_nodes:
                break
    else:
        selected_ids = [p["proposition_id"] for p in propositions[:max_nodes]]

    selected = set(selected_ids)
    relations = [r for r in parsed["relations"] if r["source"] in selected and r["target"] in selected]
    return {
        "propositions": [by_claim[item] for item in selected_ids],
        "relations": relations,
        "selected_ids": selected_ids,
    }


def build_provenance(selected: list[dict[str, Any]], evidence: list[dict[str, Any]], provenance: dict[str, Any]):
    evidence_by_id = {item["evidence_id"]: item for item in evidence}
    provenance_by_claim = {item["proposition_id"]: item for item in provenance.get("propositions", [])}
    result = {}
    for proposition in selected:
        claim_id = proposition["proposition_id"]
        evidence_id = proposition.get("evidence_id")
        record = evidence_by_id.get(evidence_id, {})
        source = (provenance_by_claim.get(claim_id, {}).get("original_source") or {})
        result[claim_id] = {
            "evidence_id": evidence_id,
            "document_id": source.get("document_id") or record.get("document_id"),
            "title": source.get("title") or record.get("title"),
            "source": source.get("source") or record.get("source"),
            "pmid": source.get("pmid") or record.get("pmid"),
            "url": source.get("url") or record.get("url"),
            "passage_text": record.get("passage_text"),
        }
    return result


def load_prediction(path: Path | None, case_id: str) -> dict[str, Any] | None:
    if path is None:
        return None
    value = read_json(path)
    forbidden = _forbidden_keys(value)
    if forbidden:
        raise ValueError(f"Prediction file contains evaluation/gold fields: {sorted(set(forbidden))}")
    rows = value.get("predictions", []) if isinstance(value, dict) else value
    matches = [row for row in rows if row.get("case_id") == case_id and row.get("condition") == "CASE_XAIF"]
    if len(matches) != 1:
        raise ValueError(f"Expected one CASE_XAIF pre-gold prediction for {case_id}; found {len(matches)}")
    return matches[0]


def _lines(text: str, width: int, maximum: int) -> list[str]:
    normalized = " ".join(str(text or "").split())
    wrapped = textwrap.wrap(normalized, width=width, break_long_words=False, break_on_hyphens=False)
    if len(wrapped) > maximum:
        wrapped = wrapped[:maximum]
        wrapped[-1] = wrapped[-1].rstrip(" .") + "…"
    return wrapped or ["(none)"]


def _text(x, y, lines, *, size=16, color="#26364a", anchor="start", weight="normal", step=None):
    step = step or int(size * 1.25)
    spans = "".join(
        f'<tspan x="{x}" y="{y + i * step}">{html.escape(line)}</tspan>' for i, line in enumerate(lines)
    )
    return f'<text font-family="Arial,Helvetica,sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{spans}</text>'


def render_svg(
    case: dict[str, Any], subgraph: dict[str, Any], provenance: dict[str, dict[str, Any]],
    output: Path, *, prediction: dict[str, Any] | None = None, selection_label: str = "",
) -> dict[str, Any]:
    propositions, relations = subgraph["propositions"], subgraph["relations"]
    rows = max(1, (len(propositions) + 1) // 2)
    height = max(1120, 520 + rows * 190, 520 + len(propositions) * 145)
    width = 2200
    positions = {}
    for index, proposition in enumerate(propositions):
        col, row = index % 2, index // 2
        positions[proposition["proposition_id"]] = (630 + col * 390, 480 + row * 190)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        '<defs>'
        '<marker id="support-arrow" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M1,1 L9,5 L1,9" fill="none" stroke="#2f855a" stroke-width="2"/></marker>'
        '<marker id="attack-arrow" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M1,1 L9,5 L1,9" fill="none" stroke="#c2413b" stroke-width="2"/></marker>'
        '<marker id="neutral-arrow" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M1,1 L9,5 L1,9" fill="none" stroke="#607086" stroke-width="2"/></marker>'
        '</defs>',
        '<rect width="100%" height="100%" fill="#f7f9fc"/>',
        _text(50, 58, ["CASE_XAIF decision context"], size=34, color="#17233b", weight="bold"),
        _text(50, 92, [f"case_id={case['case_id']} • {selection_label}"], size=16, color="#627187"),
        '<g id="decision-input">',
        f'<rect x="45" y="145" width="470" height="{height-220}" rx="18" fill="#eef4ff" stroke="#3974b8" stroke-width="2"/>',
        _text(75, 190, ["SEPARATE DECISION INPUT"], size=19, color="#275f9b", weight="bold"),
        _text(75, 232, ["Clinical Case"], size=18, weight="bold"),
        _text(75, 260, _lines(case["clinical_case"], 52, 10), size=15, color="#48586d"),
        _text(75, 500, ["Question"], size=18, weight="bold"),
        _text(75, 528, _lines(case["question"], 52, 4), size=15, color="#48586d"),
        _text(75, 625, ["Candidate options"], size=18, weight="bold"),
    ]
    option_y = 655
    for option in case["options"]:
        lines = _lines(option, 51, 3)
        svg.append(_text(75, option_y, lines, size=14, color="#48586d"))
        option_y += 25 * len(lines) + 18
    svg.extend([
        _text(75, height - 105, ["Not part of xAIF"], size=15, color="#275f9b", weight="bold"),
        '</g>',
        '<g id="decision-agent">',
        '<rect x="780" y="145" width="500" height="145" rx="22" fill="#eee9ff" stroke="#6847c7" stroke-width="3"/>',
        _text(1030, 195, ["DECISION AGENT"], size=25, color="#38247e", anchor="middle", weight="bold"),
        _text(1030, 230, ["Receives two independent inputs:"], size=16, color="#59677a", anchor="middle"),
        _text(1030, 255, ["case/question/options + serialized CASE_XAIF"], size=15, color="#59677a", anchor="middle"),
        '</g>',
        '<path d="M515 245 C650 245 650 215 780 215" fill="none" stroke="#3974b8" stroke-width="3" marker-end="url(#neutral-arrow)"/>',
        '<text x="635" y="205" font-family="Arial" font-size="15" fill="#3974b8">clinical input</text>',
        '<g id="xaif-argument-graph">',
        f'<rect x="565" y="390" width="850" height="{height-440}" rx="20" fill="#ffffff" stroke="#6e7e91" stroke-width="2"/>',
        _text(595, 430, ["xAIF ARGUMENT GRAPH"], size=20, color="#34465c", weight="bold"),
        _text(595, 458, ["I-node = proposition • RA = Support • CA = Attack"], size=15, color="#64748b"),
        f'<path d="M990 390 L990 305" fill="none" stroke="#6e7e91" stroke-width="3" marker-end="url(#neutral-arrow)"/>',
        '<text x="1010" y="350" font-family="Arial" font-size="15" fill="#607086">serialized graph input</text>',
    ])

    # Relations are emitted before nodes, so arrows remain behind proposition boxes.
    for relation in relations:
        sx, sy = positions[relation["source"]]
        tx, ty = positions[relation["target"]]
        sx, sy, tx, ty = sx + 150, sy + 55, tx + 150, ty + 55
        color = "#2f855a" if relation["relation"] == "Support" else "#c2413b"
        marker = "support-arrow" if relation["relation"] == "Support" else "attack-arrow"
        bend = 70 if sx == tx else 35
        mid_y = (sy + ty) / 2
        path = f"M{sx} {sy} C{sx+bend} {mid_y} {tx-bend} {mid_y} {tx} {ty}"
        svg.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.5" marker-end="url(#{marker})"/>')
        svg.append(_text((sx + tx) / 2 + 8, mid_y - 6, [relation["relation"]], size=13, color=color, weight="bold"))

    for proposition in propositions:
        x, y = positions[proposition["proposition_id"]]
        svg.extend([
            f'<g class="proposition" data-proposition-id="{html.escape(proposition["proposition_id"])}">',
            f'<rect x="{x}" y="{y}" width="300" height="110" rx="14" fill="#fff2d8" stroke="#b6791f" stroke-width="2"/>',
            _text(x + 15, y + 25, [f"I-node {proposition['i_node_id']}"], size=14, color="#8a5914", weight="bold"),
            _text(x + 15, y + 50, _lines(proposition["text"], 35, 3), size=13, color="#26364a"),
            '</g>',
        ])
    svg.append('</g>')

    # Provenance is lateral and visually distinct from argumentative edges.
    svg.extend([
        '<g id="provenance">',
        f'<rect x="1460" y="390" width="690" height="{height-440}" rx="20" fill="#f2f4f7" stroke="#8793a3" stroke-width="2"/>',
        _text(1490, 430, ["PROVENANCE / ORIGINAL SOURCES"], size=20, color="#536173", weight="bold"),
        _text(1490, 458, ["Dashed grey links are provenance, not Support/Attack."], size=14, color="#697789"),
    ])
    source_y = 500
    for proposition in propositions:
        claim_id = proposition["proposition_id"]
        source = provenance[claim_id]
        px, py = positions[claim_id]
        source_lines = [
            f"{claim_id[:18]}…",
            f"evidence_id={source.get('evidence_id') or '(none)'}",
            f"document={source.get('document_id') or '(none)'} • PMID={source.get('pmid') or '(none)'}",
            f"source={source.get('source') or '(unknown)'}",
            f"URL={source.get('url') or '(none)'}",
            "Passage: " + " ".join(_lines(source.get("passage_text") or "", 67, 1)),
        ]
        svg.append(f'<path d="M{px+300} {py+55} C1420 {py+55} 1420 {source_y+45} 1460 {source_y+45}" fill="none" stroke="#8793a3" stroke-width="1.7" stroke-dasharray="8 6"/>')
        svg.append(f'<rect x="1490" y="{source_y}" width="625" height="125" rx="12" fill="#ffffff" stroke="#a7b0bd" stroke-width="1.5"/>')
        svg.append(_text(1510, source_y + 22, source_lines, size=12, color="#48586d", step=18))
        source_y += 145
    svg.append('</g>')

    if prediction:
        predicted = str(prediction.get("predicted_option") or "")
        svg.extend([
            '<g id="prediction">',
            '<path d="M1280 215 L1510 215" fill="none" stroke="#6847c7" stroke-width="3" marker-end="url(#neutral-arrow)"/>',
            '<rect x="1510" y="155" width="430" height="120" rx="18" fill="#f2effd" stroke="#6847c7" stroke-width="2"/>',
            _text(1725, 195, ["PREDICTION"], size=18, color="#6847c7", anchor="middle", weight="bold"),
            _text(1725, 232, [f"Predicted option {predicted}"], size=23, color="#2f245b", anchor="middle", weight="bold"),
            '</g>',
        ])
    else:
        svg.append(_text(1325, 218, ["Prediction not supplied"], size=15, color="#778396"))

    svg.extend([
        _text(565, height - 24, [f"Projection only • {len(propositions)} propositions • "
              f"{sum(r['relation']=='Support' for r in relations)} Support • "
              f"{sum(r['relation']=='Attack' for r in relations)} Attack • no gold used"],
              size=15, color="#566579"),
        '</svg>',
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(svg), encoding="utf-8")
    return {
        "proposition_ids": [p["proposition_id"] for p in propositions],
        "relations": copy.deepcopy(relations),
        "support": sum(r["relation"] == "Support" for r in relations),
        "attack": sum(r["relation"] == "Attack" for r in relations),
        "output": str(output),
    }


def generate(
    run_dir: Path, output: Path, *, max_nodes: int = 8, focus_node: str | None = None,
    proposition_ids: list[str] | None = None, prediction_path: Path | None = None,
) -> dict[str, Any]:
    artifacts = load_artifacts(run_dir)
    case = artifacts["00_input.json"]
    parsed = parse_xaif(artifacts["08_graph.predicted.xaif.json"])
    subgraph = select_subgraph(parsed, max_nodes=max_nodes, focus_node=focus_node,
                               proposition_ids=proposition_ids)
    sources = build_provenance(subgraph["propositions"], artifacts["03_evidence_records.json"],
                               artifacts["09_provenance.json"])
    prediction = load_prediction(prediction_path, case["case_id"])
    selection = f"focus={focus_node}" if focus_node else (
        f"explicit propositions={len(proposition_ids)}" if proposition_ids else f"first {max_nodes} in pipeline order"
    )
    return render_svg(case, subgraph, sources, output, prediction=prediction, selection_label=selection)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render an existing CASE_XAIF context without modifying it")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-nodes", type=int, default=8)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--focus-node", help="Existing proposition_id or xAIF I-node ID")
    group.add_argument("--proposition-ids", help="Comma-separated existing proposition IDs")
    parser.add_argument("--prediction", type=Path, help="Optional predictions.pre_gold.json")
    args = parser.parse_args()
    ids = [item.strip() for item in args.proposition_ids.split(",") if item.strip()] if args.proposition_ids else None
    summary = generate(args.run_dir, args.output, max_nodes=args.max_nodes, focus_node=args.focus_node,
                       proposition_ids=ids, prediction_path=args.prediction)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
