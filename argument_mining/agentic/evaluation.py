from __future__ import annotations
from collections import Counter
from .models import AgenticArgumentComponent, AgenticArgumentRelation


def _prf(tp, pred, gold):
    p = tp / pred if pred else (1.0 if gold == 0 else 0.0)
    r = tp / gold if gold else 1.0
    f = 2*p*r/(p+r) if p+r else 0.0
    return {"true_positive": tp, "predicted": pred, "gold": gold, "precision": p, "recall": r, "f1": f}


def component_metrics(pred: list[AgenticArgumentComponent], gold: list[AgenticArgumentComponent]):
    out = {}
    for label in ("premise", "claim"):
        p = {(x.start_char, x.end_char) for x in pred if x.component_type == label}
        g = {(x.start_char, x.end_char) for x in gold if x.component_type == label}
        out[label] = _prf(len(p & g), len(p), len(g))
    out["macro_f1"] = sum(out[x]["f1"] for x in ("premise", "claim"))/2
    return out


def relation_metrics(pred: list[AgenticArgumentRelation], gold: list[AgenticArgumentRelation]):
    out = {}
    for label in ("support", "attack"):
        p = {(x.source_component_id, x.target_component_id) for x in pred if x.relation_type == label}
        g = {(x.source_component_id, x.target_component_id) for x in gold if x.relation_type == label}
        out[label] = _prf(len(p & g), len(p), len(g))
    out["macro_f1"] = sum(out[x]["f1"] for x in ("support", "attack"))/2
    out["predicted_distribution"] = dict(Counter(x.relation_type for x in pred))
    return out
