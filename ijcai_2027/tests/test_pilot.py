from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path

import pytest

from ijcai_2027 import common
from ijcai_2027.make_pilot_sample import make_sample
from ijcai_2027.run_agent_pilot import _archive_previous_attempt, _attempt_records, run_pilot
from ijcai_2027.score_pilot import score_pilot


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_frozen_inputs_and_batch_totals(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    original = common.read_json

    def tracking_read(path: Path):
        opened.append(path.name)
        return original(path)

    monkeypatch.setattr(common, "read_json", tracking_read)
    cases = common.load_cases()
    batches = common.build_batches(cases, common.load_config()["max_pairs_per_call"])
    assert set(opened) == set(common.ALLOWED_INPUT_FILES)
    assert len(opened) == 6 * 4
    assert sum(len(case.external) for case in cases) == 200
    assert sum(len(case.clinical) for case in cases) == 17
    assert sum(batch["pair_count"] for batch in batches) == 928
    assert len(batches) <= 41
    assert max(batch["pair_count"] for batch in batches) <= 25


def test_gold_access_and_forbidden_request_fields_are_blocked(tmp_path: Path) -> None:
    sentinel = "PRIVATE_GOLD_SENTINEL_7da195"
    gold = tmp_path / common.FORBIDDEN_FILENAME
    gold.write_text(sentinel, encoding="utf-8")
    with pytest.raises(PermissionError):
        common.read_json(gold)

    for case in common.load_cases():
        for batch in common.build_batches([case], 25):
            payload = common.request_payload(batch)
            rendered = common.canonical_json(payload)
            assert sentinel not in rendered
            assert common.forbidden_fields(payload) == set()
            assert all(
                key.casefold() not in common.FORBIDDEN_FIELD_NAMES
                for key in _all_keys(payload)
            )


def test_one_sentence_validation_accepts_biomedical_abbreviations() -> None:
    payload = {
        "options": [
            {"option_number": 1, "text": "Option 1"},
            {"option_number": 2, "text": "Option 2"},
        ],
        "claims": [{"claim_id": "claim-1"}],
    }
    valid = common.BatchAgentOutput.model_validate({
        "decisions": [{
            "claim_id": "claim-1",
            "applicability": "PARCIAL",
            "options": [
                {
                    "option_number": 1,
                    "stance": "NONE",
                    "justification": "The claim refers to T. cruzi rather than Clostridium spp. in this case.",
                },
                {
                    "option_number": 2,
                    "stance": "NONE",
                    "justification": "The abbreviation spp. remains part of this sentence.",
                },
            ],
        }]
    })
    assert common.validate_output(valid, payload) == valid
    invalid = valid.model_copy(deep=True)
    invalid.decisions[0].options[0].justification = "The first reason applies. Another reason follows."
    with pytest.raises(ValueError, match="one sentence"):
        common.validate_output(invalid, payload)


def _all_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _all_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _all_keys(child)


def test_fake_flow_is_complete_deterministic_and_resumable(tmp_path: Path) -> None:
    run_dir = tmp_path / "fake"
    first = asyncio.run(run_pilot(run_dir, fake=True))
    assert first["calls_failed"] == []
    assert first["pairs_validated"] == 928
    call_files = sorted((run_dir / "calls").glob("*.json"))
    assert len(call_files) <= 41
    snapshot = {path.name: path.read_bytes() for path in call_files}

    second = asyncio.run(run_pilot(run_dir, fake=True))
    assert second == first
    assert {path.name: path.read_bytes() for path in call_files} == snapshot


def test_failed_attempt_is_archived_before_retry(tmp_path: Path) -> None:
    call_path = tmp_path / "calls" / "call-1.json"
    call_path.parent.mkdir()
    failed = {"call_id": "call-1", "status": "failed", "usage": {"total_token_count": 7}}
    call_path.write_text(json.dumps(failed), encoding="utf-8")
    attempts = tmp_path / "attempts"
    _archive_previous_attempt(call_path, attempts)
    _archive_previous_attempt(call_path, attempts)
    archived = _attempt_records(attempts)
    assert archived == [failed, failed]
    assert [path.name for path in sorted(attempts.iterdir())] == [
        "call-1.attempt-01.json",
        "call-1.attempt-02.json",
    ]


def test_blind_sample_counts_headers_and_determinism(tmp_path: Path) -> None:
    run_dir = tmp_path / "fake"
    asyncio.run(run_pilot(run_dir, fake=True))
    sample_a = tmp_path / "sample_a"
    sample_b = tmp_path / "sample_b"
    make_sample(run_dir / "agent_predictions.jsonl", sample_a)
    make_sample(run_dir / "agent_predictions.jsonl", sample_b)

    blind = _read_csv(sample_a / "annotation_blind.csv")
    autonomy = _read_csv(sample_a / "annotation_autonomy_blind.csv")
    re_blind = _read_csv(sample_a / "annotation_reannotation_blind.csv")
    re_autonomy = _read_csv(sample_a / "annotation_reannotation_autonomy_blind.csv")
    key = _read_csv(sample_a / "sample_key.csv")
    assert len(blind) == len(autonomy) == len(key) == 47
    assert len(re_blind) == len(re_autonomy) == 12
    assert sum(row["item_type"] == "external" for row in key) == 30
    assert sum(row["item_type"] == "clinical" for row in key) == 17
    assert all("passage" not in column.casefold() for column in autonomy[0])
    assert all("case" not in column.casefold() for column in autonomy[0])

    forbidden_blind_fragments = ("pred", "stratum", "correct", "gold")
    for path in (
        sample_a / "annotation_blind.csv",
        sample_a / "annotation_autonomy_blind.csv",
        sample_a / "annotation_reannotation_blind.csv",
        sample_a / "annotation_reannotation_autonomy_blind.csv",
    ):
        headers = _read_csv(path)[0].keys()
        assert not any(
            fragment in header.casefold()
            for header in headers for fragment in forbidden_blind_fragments
        )
    for filename in (
        "annotation_blind.csv",
        "annotation_autonomy_blind.csv",
        "annotation_reannotation_blind.csv",
        "annotation_reannotation_autonomy_blind.csv",
        "sample_key.csv",
        "selection_audit.json",
    ):
        assert (sample_a / filename).read_bytes() == (sample_b / filename).read_bytes()


def test_scoring_completed_synthetic_annotation(tmp_path: Path) -> None:
    run_dir = tmp_path / "fake"
    sample_dir = tmp_path / "sample"
    asyncio.run(run_pilot(run_dir, fake=True))
    make_sample(run_dir / "agent_predictions.jsonl", sample_dir)
    key = {row["item_id"]: row for row in _read_csv(sample_dir / "sample_key.csv")}

    for filename in ("annotation_autonomy_blind.csv", "annotation_reannotation_autonomy_blind.csv"):
        path = sample_dir / filename
        rows = _read_csv(path)
        for row in rows:
            row[common.AUTONOMY_COLUMN] = "AUTONOMA"
        _write_csv(path, rows)
    for filename in ("annotation_blind.csv", "annotation_reannotation_blind.csv"):
        path = sample_dir / filename
        rows = _read_csv(path)
        for row in rows:
            prediction = key[row["item_id"]]
            if prediction["item_type"] != "external":
                continue
            row[common.APPLICABILITY_COLUMN] = prediction["pred_applicability"]
            for option_number in range(1, 6):
                predicted = prediction[f"pred_stance_opt{option_number}"]
                if predicted:
                    row[common.stance_column(option_number)] = predicted
        _write_csv(path, rows)

    report = score_pilot(
        sample_dir / "annotation_autonomy_blind.csv",
        sample_dir / "annotation_blind.csv",
        sample_dir / "sample_key.csv",
        sample_dir / "annotation_reannotation_autonomy_blind.csv",
        sample_dir / "annotation_reannotation_blind.csv",
        tmp_path / "score",
    )
    assert report["coverage"]["items"] == 47
    assert report["coverage"]["external_items"] == 30
    assert report["coverage"]["clinical_items"] == 17
    assert report["intra_annotator"]["autonomy"]["match_rate"] == 1.0
    assert report["intra_annotator"]["applicability"]["match_rate"] == 1.0
    assert report["intra_annotator"]["stance"]["match_rate"] == 1.0
    rendered = json.dumps(report, ensure_ascii=False).casefold()
    assert "estimación general" in rendered
    assert "confidence interval" not in rendered

