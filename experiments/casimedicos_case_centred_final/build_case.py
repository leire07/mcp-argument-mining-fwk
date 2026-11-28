"""Build one simplified case-centred run without retrieval or relation inference."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DSG_ENDPOINT = "http://default-segmenter.amfws.arg.tech/segmenter-01"
SPG_ENDPOINT = "http://default-proposition-unitiser.amfws.arg.tech/propositionUnitizer-01"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def stable_id(prefix: str, *parts: object) -> str:
    digest = hashlib.sha256("\n".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:24]
    return f"{prefix}_{digest}"


def aif_part(value: dict) -> dict:
    result = value.get("AIF", value.get("aif"))
    if not isinstance(result, dict) or not isinstance(result.get("nodes"), list):
        raise ValueError("The oAMF response has no AIF.nodes")
    return result


def post_xaif(endpoint: str, payload: dict, *, timeout: float = 120.0,
              max_attempts: int = 3) -> tuple[dict, dict]:
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    boundary = f"----aamas-{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="input.json"\r\n'
        "Content-Type: application/json\r\n\r\n"
    ).encode("ascii") + data + f"\r\n--{boundary}--\r\n".encode("ascii")
    started_at = utc_now()
    started = time.monotonic()
    for attempt in range(1, max_attempts + 1):
        request = urllib.request.Request(
            endpoint, data=body, method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                     "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
            result = json.loads(raw.decode("utf-8-sig"))
            return result, {
                "endpoint": endpoint, "attempts": attempt,
                "started_at": started_at, "completed_at": utc_now(),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "input_sha256": sha256_bytes(data), "response_sha256": sha256_bytes(raw),
            }
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt == max_attempts:
                raise RuntimeError(f"oAMF call failed at {endpoint} after {attempt} attempts: {exc}") from exc
            time.sleep(attempt)
    raise AssertionError("unreachable")


def evidence_xaif(text: str) -> dict:
    return {"AIF": {"nodes": [{"nodeID": 0, "text": text, "type": "L"}],
                    "edges": [], "locutions": [], "participants": [],
                    "schemefulfillments": None, "descriptorfulfillments": None},
            "dialog": False, "ova": [], "text": {"txt": text}}


def spans_xaif(spans: list[dict]) -> dict:
    return {"AIF": {"nodes": [{"nodeID": index, "text": item["text"], "type": "L"}
                                for index, item in enumerate(spans)],
                    "edges": [], "locutions": [], "participants": [],
                    "schemefulfillments": None, "descriptorfulfillments": None},
            "dialog": False, "ova": [], "text": {"txt": "\n".join(x["text"] for x in spans)}}


def locate(text: str, segment: str, cursor: int) -> tuple[int, int]:
    clean = segment.strip()
    start = text.find(clean, cursor)
    if start < 0:
        start = text.find(clean)
    if start < 0:
        match = re.search(r"\s+".join(re.escape(part) for part in clean.split()), text[cursor:])
        if match:
            start = cursor + match.start()
            clean = text[start:cursor + match.end()]
    if start < 0:
        raise ValueError(f"Cannot align DSG span with clinical_case: {clean[:100]!r}")
    end = start + len(clean)
    while end < len(text) and text[end] in ".!?;:":
        end += 1
    return start, end


def parse_clinical_spans(response: dict, text: str, case_id: str, backend: dict) -> list[dict]:
    nodes = [node for node in aif_part(response)["nodes"]
             if node.get("type") == "L" and str(node.get("text", "")).strip()]
    full = text.strip()
    if len(nodes) > 1:
        smaller = [node for node in nodes if str(node["text"]).strip() != full]
        if smaller:
            nodes = smaller
    result, cursor = [], 0
    for node in nodes:
        start, end = locate(text, str(node["text"]), cursor)
        exact = text[start:end]
        span_id = stable_id("csp", case_id, start, end, exact)
        result.append({
            "span_id": span_id, "text": exact, "evidence_id": None,
            "clinical_case_id": case_id, "origin_type": "clinical_case",
            "source_origin": {"clinical_case": "00_input.json#/clinical_case"},
            "backend": backend, "offsets": {"start_char": start, "end_char": end},
            "l_node_id": str(node["nodeID"]),
            "raw_backend_input": "_clinical/DSG.input.json",
            "raw_backend_output": "_clinical/DSG.response.json",
        })
        cursor = end
    if not result:
        raise ValueError("DSG produced no clinical L-nodes")
    return result


def parse_clinical_propositions(response: dict, spans: list[dict], case_id: str,
                                backend: dict) -> list[dict]:
    aif = aif_part(response)
    nodes = {str(node["nodeID"]): node for node in aif["nodes"]}
    incoming: dict[str, list[str]] = {}
    for edge in aif.get("edges", []):
        incoming.setdefault(str(edge["toID"]), []).append(str(edge["fromID"]))
    input_l = {str(index): span for index, span in enumerate(spans)}
    result = []
    for node in (item for item in aif["nodes"] if item.get("type") == "I"):
        inode = str(node["nodeID"])
        span = None
        for ya_id in incoming.get(inode, []):
            if nodes.get(ya_id, {}).get("type") == "YA":
                for l_id in incoming.get(ya_id, []):
                    if l_id in input_l:
                        span = input_l[l_id]
                        break
        if span is None:
            proposition_text = str(node.get("text", "")).strip()
            span = next((item for item in spans if item["text"].strip() == proposition_text), None)
        if span is None:
            raise ValueError(f"SPG I-node {inode} is not traceable to a clinical span")
        proposition_text = str(node.get("text", "")).strip()
        if not proposition_text:
            raise ValueError(f"SPG returned empty I-node {inode}")
        proposition_id = stable_id("cp", case_id, span["span_id"], proposition_text)
        result.append({
            "proposition_id": proposition_id, "text": proposition_text, "type": None,
            "source_span_id": span["span_id"], "evidence_id": None,
            "clinical_case_id": case_id, "origin_type": "clinical_case",
            "source_span": {
                "span_id": span["span_id"], "text": span["text"],
                "start_char": span["offsets"]["start_char"], "end_char": span["offsets"]["end_char"],
                "origin_type": "clinical_case", "clinical_case_id": case_id, "evidence_id": None,
            },
            "l_node_id": span["l_node_id"], "i_node_id": inode, "backend": backend,
            "confidence": None, "quality_flags": [],
            "raw_backend_input": "_clinical/SPG.input.json",
            "raw_backend_output": "_clinical/SPG.response.json",
        })
    if not result:
        raise ValueError("SPG produced no clinical I-nodes")
    return result


def external_propositions(document: dict, spans_by_id: dict[str, dict]) -> list[dict]:
    result = copy.deepcopy(document.get("propositions", []))
    for item in result:
        span = spans_by_id[item["source_span_id"]]
        item["origin_type"] = "external_evidence"
        item["source_span"] = {
            "span_id": span["span_id"], "text": span["text"],
            "start_char": span["offsets"]["start_char"], "end_char": span["offsets"]["end_char"],
            "origin_type": "external_evidence", "evidence_id": item["evidence_id"],
            "clinical_case_id": None,
        }
    return result


def empty_xaif() -> dict:
    return {"AIF": {"nodes": [], "edges": [], "locutions": [], "participants": [],
                    "schemefulfillments": None, "descriptorfulfillments": None},
            "dialog": False, "ova": [], "text": {"txt": ""},
            "oamfTrace": {"schemaVersion": "1.0", "experiment_id": "historical-empty",
                          "claim_mappings": []}}


def integrate_xaif(historical: dict, clinical: list[dict], external: list[dict],
                   relation_document: dict, case_id: str) -> tuple[dict, dict]:
    graph = copy.deepcopy(historical)
    aif = aif_part(graph)
    original_nodes = copy.deepcopy(aif["nodes"])
    original_edges = copy.deepcopy(aif.get("edges", []))
    numeric_nodes = [int(node["nodeID"]) for node in aif["nodes"]]
    numeric_edges = [int(edge["edgeID"]) for edge in aif.get("edges", [])]
    next_node = max(numeric_nodes, default=-1) + 1
    next_edge = max(numeric_edges, default=-1) + 1
    historical_mappings = graph.get("oamfTrace", {}).get("claim_mappings", [])
    external_by_id = {item["proposition_id"]: item for item in external}
    mappings = []
    for item in historical_mappings:
        proposition_id = item["claim_id"]
        if proposition_id not in external_by_id:
            raise ValueError(f"Historical xAIF mapping has unknown proposition: {proposition_id}")
        mappings.append({
            "proposition_id": proposition_id, "i_node_id": item["i_node_id"],
            "span_id": item["span_id"], "origin_type": "external_evidence",
            "evidence_id": item["evidence_id"], "clinical_case_id": None,
        })
    for proposition in clinical:
        l_id, ya_id, i_id = next_node, next_node + 1, next_node + 2
        next_node += 3
        aif["nodes"].extend([
            {"nodeID": l_id, "text": proposition["source_span"]["text"], "type": "L"},
            {"nodeID": ya_id, "text": "Default Illocuting", "type": "YA"},
            {"nodeID": i_id, "text": proposition["text"], "type": "I"},
        ])
        aif["edges"].extend([
            {"edgeID": next_edge, "fromID": l_id, "toID": ya_id},
            {"edgeID": next_edge + 1, "fromID": ya_id, "toID": i_id},
        ])
        next_edge += 2
        mappings.append({
            "proposition_id": proposition["proposition_id"], "i_node_id": i_id,
            "span_id": proposition["source_span_id"], "origin_type": "clinical_case",
            "evidence_id": None, "clinical_case_id": case_id,
        })
    mapping_by_prop = {item["proposition_id"]: item for item in mappings}
    incoming, outgoing = {}, {}
    nodes_by_id = {str(node["nodeID"]): node for node in aif["nodes"]}
    for edge in aif["edges"]:
        source, target = str(edge["fromID"]), str(edge["toID"])
        outgoing.setdefault(source, []).append(target)
        incoming.setdefault(target, []).append(source)
    relation_mappings = []
    for relation in relation_document.get("predictions", []):
        if relation.get("prediction") not in {"SUPPORT", "ATTACK"}:
            continue
        source_node = str(mapping_by_prop[relation["source_id"]]["i_node_id"])
        target_node = str(mapping_by_prop[relation["target_id"]]["i_node_id"])
        expected = "RA" if relation["prediction"] == "SUPPORT" else "CA"
        candidates = [node_id for node_id in outgoing.get(source_node, [])
                      if nodes_by_id.get(node_id, {}).get("type") == expected
                      and target_node in outgoing.get(node_id, [])]
        if len(candidates) != 1:
            raise ValueError(f"Cannot map historical relation {relation.get('relation_id')} to xAIF")
        relation_mappings.append({
            "relation_id": relation["relation_id"], "relation_node_id": int(candidates[0]),
            "source_proposition_id": relation["source_id"],
            "target_proposition_id": relation["target_id"],
            "relation_type": relation["prediction"].lower(), "origin": "historical_sarim_reused",
        })
    graph["frameworkTrace"] = {
        "schemaVersion": "1.1", "case_id": case_id,
        "construction": "append_clinical_propositions_preserve_historical_external_graph_v1",
        "proposition_mappings": mappings, "relation_mappings": relation_mappings,
        "new_relations_generated": 0, "sarim_called": False,
    }
    external_text = graph.get("text", {}).get("txt", "")
    graph["text"] = {"txt": "\n".join(x for x in
                           [external_text, *(item["text"] for item in clinical)] if x)}
    if aif["nodes"][:len(original_nodes)] != original_nodes or aif["edges"][:len(original_edges)] != original_edges:
        raise ValueError("Historical xAIF nodes or edges changed during integration")
    return graph, {"historical_nodes": len(original_nodes), "historical_edges": len(original_edges),
                   "historical_relations": len(relation_mappings), "clinical_nodes_added": 3 * len(clinical),
                   "clinical_edges_added": 2 * len(clinical)}


def build_provenance(historical: dict, propositions: list[dict], graph: dict,
                     relation_document: dict, case_id: str) -> tuple[dict, dict, dict]:
    result = copy.deepcopy(historical)
    result.setdefault("indices", {}).setdefault("spans", {})
    result.setdefault("propositions", [])
    result.setdefault("relations", [])
    external_entries = {item["proposition_id"]: item for item in result["propositions"]}
    mappings = {item["proposition_id"]: item for item in graph["frameworkTrace"]["proposition_mappings"]}
    trace_entries = []
    for proposition in propositions:
        pid = proposition["proposition_id"]
        span = proposition["source_span"]
        mapping = mappings[pid]
        if proposition["origin_type"] == "clinical_case":
            if proposition.get("evidence_id") is not None or span.get("evidence_id") is not None:
                raise ValueError("Clinical proposition has a fictitious evidence_id")
            entry = {
                "proposition_id": pid, "span_id": span["span_id"], "evidence_id": None,
                "clinical_case_id": case_id, "origin_type": "clinical_case",
                "xaif_node_id": mapping["i_node_id"],
                "source_span": {"start_char": span["start_char"], "end_char": span["end_char"]},
                "source_artifact": {"path": "00_input.json", "json_pointer": "/clinical_case"},
                "passage_reference": {"artifact": "00_input.json", "field": "clinical_case",
                                      "start_char": span["start_char"], "end_char": span["end_char"]},
                "original_source": None, "retrieval": None,
            }
            result["propositions"].append(copy.deepcopy(entry))
            result["indices"]["spans"][span["span_id"]] = "00_input.json#/clinical_case"
        else:
            legacy = external_entries[pid]
            legacy["origin_type"] = "external_evidence"
            legacy["xaif_node_id"] = mapping["i_node_id"]
            source = legacy.get("original_source") or {}
            retrieval_raw = (source.get("provenance") or [{}])[0]
            entry = {
                "proposition_id": pid, "span_id": span["span_id"],
                "evidence_id": proposition["evidence_id"], "clinical_case_id": None,
                "origin_type": "external_evidence", "xaif_node_id": mapping["i_node_id"],
                "source_span": {"start_char": span["start_char"], "end_char": span["end_char"]},
                "source_artifact": {"path": "03_evidence_records.json",
                                    "json_pointer": f"/evidence_id={proposition['evidence_id']}"},
                "passage_reference": {"artifact": "03_evidence_records.json", "field": "passage_text",
                                      "start_char": span["start_char"], "end_char": span["end_char"]},
                "original_source": {key: source.get(key) for key in
                                    ("document_id", "title", "source", "url", "pmid", "raw_file")},
                "retrieval": {"agent": retrieval_raw.get("retrieved_by"),
                              "tool": retrieval_raw.get("tool"),
                              "query": retrieval_raw.get("retrieval_query")},
            }
        trace_entries.append(entry)
    relations = [{
        "relation_id": item["relation_id"], "source_proposition_id": item["source_id"],
        "target_proposition_id": item["target_id"], "relation_type": item["prediction"].lower(),
        "origin": "historical_sarim_reused",
    } for item in relation_document.get("predictions", []) if item.get("prediction") in {"SUPPORT", "ATTACK"}]
    trace_ids = {item["proposition_id"] for item in trace_entries}
    both = sum(item["source_proposition_id"] in trace_ids and item["target_proposition_id"] in trace_ids
               for item in relations)
    clinical = [x for x in trace_entries if x["origin_type"] == "clinical_case"]
    external = [x for x in trace_entries if x["origin_type"] == "external_evidence"]
    metrics = {
        "total_clinical_propositions": len(clinical),
        "clinical_traceable_to_clinical_case": sum(x["source_artifact"]["json_pointer"] == "/clinical_case" for x in clinical),
        "total_external_propositions": len(external),
        "external_traceable_to_span": sum(bool(x.get("source_span")) for x in external),
        "external_traceable_to_evidence_record": sum(bool(x.get("evidence_id")) for x in external),
        "external_traceable_to_passage": sum(bool(x.get("passage_reference")) for x in external),
        "external_traceable_to_source_document": sum(bool((x.get("original_source") or {}).get("document_id") or (x.get("original_source") or {}).get("url")) for x in external),
        "external_traceable_to_retrieval_agent_tool_query": sum(all((x.get("retrieval") or {}).get(k) for k in ("agent", "tool", "query")) for x in external),
        "total_positive_relations": len(relations),
        "relations_with_both_endpoints_traceable": both,
    }
    trace = {"schema_version": "1.0", "case_id": case_id, "propositions": trace_entries,
             "relations": relations, "semantic_correctness_assessed": False}
    return result, trace, metrics


def historical_run_for(case_id: str) -> Path:
    config = read_json(ROOT / "runs/decision_evaluation/validation55_frozen_gpt41mini_20260928/config.json")
    relative = config.get("pipeline_run_locations", {}).get(case_id)
    return ROOT / (relative or f"runs/{case_id}/validation55_frozen_20260928")


def build_case(case_id: str, output: Path, *, dsg_endpoint: str = DSG_ENDPOINT,
               spg_endpoint: str = SPG_ENDPOINT) -> dict:
    output = output.resolve()
    summary_path = output / "run_summary.json"
    if summary_path.exists() and read_json(summary_path).get("status") == "completed":
        summary = read_json(summary_path)
        summary["calls_this_invocation"] = {
            "DSG": 0, "SPG": 0, "SARIM": 0, "retrieval": 0,
            "English_Debate": 0, "DecisionAgent": 0,
        }
        summary["resumed"] = True
        return summary
    output.mkdir(parents=True, exist_ok=True)
    historical = historical_run_for(case_id)
    case = read_json(historical / "00_input.json")
    if case["case_id"] != case_id:
        raise ValueError("Case ID mismatch")
    started = time.monotonic()
    clinical_dir = output / "_clinical"
    clinical_dir.mkdir(exist_ok=True)
    dsg_input = evidence_xaif(case["clinical_case"])
    write_json(clinical_dir / "DSG.input.json", dsg_input)
    dsg_response_path = clinical_dir / "DSG.response.json"
    dsg_meta_path = clinical_dir / "DSG.call.json"
    if dsg_response_path.exists() and dsg_meta_path.exists():
        dsg_response, dsg_meta = read_json(dsg_response_path), read_json(dsg_meta_path)
        dsg_calls = 0
    else:
        dsg_response, dsg_meta = post_xaif(dsg_endpoint, dsg_input)
        dsg_meta.update({"module_id": "DSG", "model": "spacy/en_core_web_sm@3.7.1"})
        write_json(dsg_response_path, dsg_response)
        write_json(dsg_meta_path, dsg_meta)
        dsg_calls = 1
    spans = parse_clinical_spans(dsg_response, case["clinical_case"], case_id, dsg_meta)
    spg_input = spans_xaif(spans)
    write_json(clinical_dir / "SPG.input.json", spg_input)
    spg_response_path = clinical_dir / "SPG.response.json"
    spg_meta_path = clinical_dir / "SPG.call.json"
    if spg_response_path.exists() and spg_meta_path.exists():
        spg_response, spg_meta = read_json(spg_response_path), read_json(spg_meta_path)
        spg_calls = 0
    else:
        spg_response, spg_meta = post_xaif(spg_endpoint, spg_input)
        spg_meta.update({"module_id": "SPG", "model": None})
        write_json(spg_response_path, spg_response)
        write_json(spg_meta_path, spg_meta)
        spg_calls = 1
    clinical_props = parse_clinical_propositions(spg_response, spans, case_id, spg_meta)

    external_seg = read_json(historical / "04_segmentation.json") if (historical / "04_segmentation.json").exists() else {"spans": [], "backend_calls": []}
    external_prop_doc = read_json(historical / "05_propositions.json") if (historical / "05_propositions.json").exists() else {"propositions": [], "backend_calls": []}
    relation_doc = read_json(historical / "07_relations.json") if (historical / "07_relations.json").exists() else {"schema_version": "1.0", "predictions": [], "experimental_relation_backend": True}
    historical_xaif = read_json(historical / "08_graph.predicted.xaif.json") if (historical / "08_graph.predicted.xaif.json").exists() else empty_xaif()
    historical_provenance = read_json(historical / "09_provenance.json") if (historical / "09_provenance.json").exists() else {"schema_version": "1.0", "indices": {}, "propositions": [], "relations": []}
    external_spans = copy.deepcopy(external_seg.get("spans", []))
    for item in external_spans:
        item["origin_type"] = "external_evidence"
    external_props = external_propositions(external_prop_doc, {x["span_id"]: x for x in external_spans})
    all_props = external_props + clinical_props
    graph, preservation = integrate_xaif(historical_xaif, clinical_props, external_props,
                                         relation_doc, case_id)
    provenance, traceability, trace_metrics = build_provenance(
        historical_provenance, all_props, graph, relation_doc, case_id)

    for name in ("00_input.json", "01_coordinator.json", "02_retrieval.json", "03_evidence_records.json"):
        source = historical / name
        if source.exists():
            shutil.copyfile(source, output / name)
    gold_source = historical / "gold_answer.private.json"
    if gold_source.exists():
        shutil.copyfile(gold_source, output / "gold_answer.private.json")
    write_json(output / "04_segmentation.json", {
        "schema_version": "1.1", "count": len(external_spans) + len(spans),
        "external_count": len(external_spans), "clinical_count": len(spans),
        "spans": external_spans + spans,
    })
    write_json(output / "05_propositions.json", {
        "schema_version": "1.1", "count": len(all_props),
        "external_count": len(external_props), "clinical_count": len(clinical_props),
        "propositions": all_props,
    })
    shutil.copyfile(historical / "07_relations.json", output / "07_relations.json") if (historical / "07_relations.json").exists() else write_json(output / "07_relations.json", relation_doc)
    write_json(output / "08_graph.predicted.xaif.json", graph)
    write_json(output / "09_provenance.json", provenance)
    write_json(output / "traceability.json", traceability)
    write_json(output / "traceability_metrics.json", trace_metrics)
    relation_hash_preserved = not (historical / "07_relations.json").exists() or sha256_file(historical / "07_relations.json") == sha256_file(output / "07_relations.json")
    summary = {
        "status": "completed", "case_id": case_id,
        "method": "simplified_case_centred_reusing_historical_external_relations_v1",
        "historical_run": str(historical.resolve()), "elapsed_seconds": round(time.monotonic() - started, 3),
        "counts": {"clinical_spans": len(spans), "clinical_propositions": len(clinical_props),
                   "external_propositions": len(external_props),
                   "historical_relations": len([x for x in relation_doc.get("predictions", []) if x.get("prediction") in {"SUPPORT", "ATTACK"}])},
        "calls_this_invocation": {"DSG": dsg_calls, "SPG": spg_calls, "SARIM": 0,
                                  "retrieval": 0, "English_Debate": 0, "DecisionAgent": 0},
        "calls_total_for_run": {"DSG": 1, "SPG": 1, "SARIM": 0,
                                "retrieval": 0, "English_Debate": 0},
        "checks": {"clinical_propositions_present": bool(clinical_props),
                   "external_propositions_present": bool(external_props),
                   "historical_relation_file_byte_identical": relation_hash_preserved,
                   "historical_graph_prefix_preserved": True,
                   "clinical_evidence_ids_all_null": all(x.get("evidence_id") is None for x in clinical_props),
                   "gold_opened": False, "new_relations_generated": 0},
        "graph_preservation": preservation, "traceability_metrics": trace_metrics,
        "artifacts": {name: sha256_file(output / name) for name in
                      ("00_input.json", "03_evidence_records.json", "04_segmentation.json",
                       "05_propositions.json", "07_relations.json", "08_graph.predicted.xaif.json",
                       "09_provenance.json", "traceability.json", "traceability_metrics.json")},
    }
    write_json(summary_path, summary)
    return summary

