import json
from pathlib import Path

import pytest

from clinical_decision.agent import audit_prompt, build_prompt
from clinical_decision.evaluation import evaluate_predictions
from clinical_decision.models import Condition, DecisionPrediction, PredictionInput
from clinical_decision.serialization import build_prediction_input, serialize_xaif


RUN = Path("runs/402_183/20260923T213920Z")


def test_conditions_are_isolated_and_prompt_contains_options():
    for condition in Condition:
        value = build_prediction_input(RUN, condition)
        prompt = build_prompt(value)
        audit = audit_prompt(value, prompt)
        assert audit.passed
        assert audit.evidence_present == (condition is Condition.CASE_EVIDENCE)
        assert audit.propositions_present == (condition is Condition.CASE_PROPOSITIONS)
        assert audit.argument_graph_present == (condition is Condition.CASE_XAIF)


def test_gold_field_is_rejected_before_prompt():
    raw = {
        "case_id": "x", "clinical_case": "case", "question": "q",
        "options": ["1- a", "2- b"], "condition": "CASE_ONLY",
        "condition_context": None, "input_artifacts": {}, "correct_answer": "1",
    }
    with pytest.raises(Exception):
        PredictionInput.model_validate(raw)


def test_xaif_serialization_contains_claims_relations_and_sources():
    xaif = json.loads((RUN / "08_graph.predicted.xaif.json").read_text(encoding="utf-8"))
    provenance = json.loads((RUN / "09_provenance.json").read_text(encoding="utf-8"))
    rendered = serialize_xaif(xaif, provenance)
    assert "ARGUMENTS:" in rendered
    assert "SUPPORTS" in rendered
    assert "ATTACKS" in rendered
    assert "SOURCES:" in rendered


def test_propositions_condition_contains_no_evidence_relations_or_xaif():
    value = build_prediction_input(RUN, Condition.CASE_PROPOSITIONS)
    prompt = build_prompt(value)
    assert "PROPOSITIONS:" in prompt
    assert "EXTERNAL EVIDENCE:" not in prompt
    assert "RELATIONS:" not in prompt
    assert "SOURCES:" not in prompt
    assert "ARGUMENTS:" not in prompt


def test_evaluator_loads_gold_after_prediction(tmp_path):
    gold = tmp_path / "gold.json"
    gold.write_text('{"case_id":"x","correct_answer":"2"}', encoding="utf-8")
    prediction = DecisionPrediction(
        case_id="x", condition=Condition.CASE_ONLY, predicted_answer="2- answer",
        predicted_option="2", reasoning_source="CASE_ONLY", model="model", run_id="run",
        timestamp="2026-01-01T00:00:00+00:00", prompt_sha256="abc", input_hashes={},
    )
    rows, summary = evaluate_predictions([prediction], {"x": gold})
    assert rows[0].correct is True
    assert summary[0].accuracy == 1.0
