from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_CONFIG = HERE / "pilot_config.json"
DEFAULT_PROMPT = HERE / "prompts" / "stance_v1.md"
ALLOWED_INPUT_FILES = (
    "00_input.json",
    "03_evidence_records.json",
    "04_segmentation.json",
    "05_propositions.json",
)
FORBIDDEN_FILENAME = "gold_answer.private.json"
FORBIDDEN_FIELD_NAMES = {"correct", "correct_answer", "gold", "answer"}
APPLICABILITY_LABELS = {"APLICA", "PARCIAL", "NO_APLICA"}
STANCE_LABELS = {"SUPPORT", "ATTACK", "NONE"}
HUMAN_APPLICABILITY_LABELS = APPLICABILITY_LABELS | {"NO_SE"}
HUMAN_STANCE_LABELS = STANCE_LABELS | {"NO_SE"}
AUTONOMY_LABELS = {"AUTONOMA", "NECESITA_CONTEXTO", "FRAGMENTO"}
CONTEXT_REASONS = {"", "NEGACION", "CONDICION", "REFERENCIA", "DATO_INCOMPLETO", "OTRO"}

AUTONOMY_COLUMN = "autonomy__AUTONOMA_NECESITA_CONTEXTO_FRAGMENTO"
CONTEXT_REASON_COLUMN = "context_reason__NEGACION_CONDICION_REFERENCIA_DATO_INCOMPLETO_OTRO"
APPLICABILITY_COLUMN = "applicability__APLICA_PARCIAL_NO_APLICA_NO_SE"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OptionDecision(StrictModel):
    option_number: int = Field(ge=1, le=5)
    stance: Literal["SUPPORT", "ATTACK", "NONE"]
    justification: str = Field(min_length=1)


class ClaimDecision(StrictModel):
    claim_id: str = Field(min_length=1)
    applicability: Literal["APLICA", "PARCIAL", "NO_APLICA"]
    options: list[OptionDecision] = Field(min_length=2, max_length=5)


class BatchAgentOutput(StrictModel):
    decisions: list[ClaimDecision] = Field(min_length=1)


@dataclass(frozen=True)
class PilotCase:
    case_id: str
    clinical_case: str
    question: str
    options: tuple[str, ...]
    external: tuple[dict[str, Any], ...]
    clinical: tuple[dict[str, Any], ...]
    input_hashes: dict[str, str]


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(canonical_json(row) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def read_json(path: Path) -> tuple[Any, str]:
    if path.name.casefold() == FORBIDDEN_FILENAME.casefold():
        raise PermissionError(f"Forbidden pilot input: {FORBIDDEN_FILENAME}")
    if path.name not in ALLOWED_INPUT_FILES:
        raise PermissionError(f"Input file is not in the pilot allowlist: {path.name}")
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8-sig")), sha256_bytes(raw)


def _marked_passage(claim_text: str, passage: str) -> str:
    if claim_text not in passage:
        raise ValueError("External proposition is not an exact substring of its source passage")
    return passage.replace(claim_text, f"<<<CLAIM>>>{claim_text}<<<END_CLAIM>>>", 1)


def _normalise_proposition(case_id: str, item: dict[str, Any], evidence: dict[str, dict[str, Any]]) -> dict[str, Any]:
    origin = item.get("origin_type")
    result = {
        "case_id": case_id,
        "proposition_id": str(item["proposition_id"]),
        "text": str(item["text"]),
        "origin_type": origin,
        "evidence_id": item.get("evidence_id"),
    }
    if origin == "external_evidence":
        evidence_id = result["evidence_id"]
        provenance = item.get("provenance") or {}
        passage = provenance.get("passage_text") or evidence.get(evidence_id, {}).get("passage_text")
        if not passage:
            raise ValueError(f"{case_id}/{result['proposition_id']}: source passage missing")
        result["source_passage"] = str(passage)
        result["marked_source_passage"] = _marked_passage(result["text"], result["source_passage"])
    else:
        result["source_passage"] = ""
        result["marked_source_passage"] = ""
    return result


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_cases(config_path: Path = DEFAULT_CONFIG) -> list[PilotCase]:
    config = load_config(config_path)
    cases: list[PilotCase] = []
    for spec in config["cases"]:
        case_id = spec["case_id"]
        run_dir = REPO_ROOT / "runs" / case_id / "case_centred_final_v1"
        loaded: dict[str, Any] = {}
        hashes: dict[str, str] = {}
        for filename in ALLOWED_INPUT_FILES:
            loaded[filename], hashes[filename] = read_json(run_dir / filename)

        raw_input = loaded["00_input.json"]
        if any(key.casefold() in FORBIDDEN_FIELD_NAMES for key in raw_input):
            raise ValueError(f"{case_id}: forbidden field in 00_input.json")
        case_input = {key: raw_input[key] for key in ("case_id", "clinical_case", "question", "options")}
        if case_input["case_id"] != case_id:
            raise ValueError(f"{case_id}: case_id mismatch")

        evidence_items = loaded["03_evidence_records.json"]
        if not isinstance(evidence_items, list):
            raise ValueError(f"{case_id}: evidence records must be a JSON list")
        evidence = {item["evidence_id"]: item for item in evidence_items}
        propositions_doc = loaded["05_propositions.json"]
        propositions = propositions_doc["propositions"]
        external = tuple(
            _normalise_proposition(case_id, item, evidence)
            for item in propositions if item.get("origin_type") == "external_evidence"
        )
        clinical = tuple(
            _normalise_proposition(case_id, item, evidence)
            for item in propositions if item.get("origin_type") == "clinical_case"
        )
        observed = {
            "options": len(case_input["options"]),
            "external": len(external),
            "clinical": len(clinical),
            "pairs": len(external) * len(case_input["options"]),
        }
        for key, value in observed.items():
            if value != spec[key]:
                raise ValueError(f"{case_id}: expected {key}={spec[key]}, observed {value}")
        cases.append(PilotCase(
            case_id=case_id,
            clinical_case=case_input["clinical_case"],
            question=case_input["question"],
            options=tuple(case_input["options"]),
            external=external,
            clinical=clinical,
            input_hashes=hashes,
        ))

    expected = config["expected"]
    if sum(len(case.external) * len(case.options) for case in cases) != expected["pairs"]:
        raise ValueError("Unexpected total pair count")
    if sum(len(case.clinical) for case in cases) != expected["clinical"]:
        raise ValueError("Unexpected total clinical proposition count")
    return cases


def build_batches(cases: list[PilotCase], max_pairs: int) -> list[dict[str, Any]]:
    batches: list[dict[str, Any]] = []
    for case in cases:
        claims_per_batch = max_pairs // len(case.options)
        if claims_per_batch < 1:
            raise ValueError("max_pairs is smaller than the number of case options")
        for start in range(0, len(case.external), claims_per_batch):
            claims = list(case.external[start:start + claims_per_batch])
            batches.append({
                "case": case,
                "claims": claims,
                "pair_count": len(claims) * len(case.options),
            })
    return batches


def request_payload(batch: dict[str, Any]) -> dict[str, Any]:
    case: PilotCase = batch["case"]
    payload = {
        "case_id": case.case_id,
        "clinical_case": case.clinical_case,
        "question": case.question,
        "options": [{"option_number": i, "text": text} for i, text in enumerate(case.options, 1)],
        "claims": [
            {
                "claim_id": item["proposition_id"],
                "claim_text": item["text"],
                "marked_source_passage": item["marked_source_passage"],
            }
            for item in batch["claims"]
        ],
    }
    forbidden = forbidden_fields(payload)
    if forbidden:
        raise ValueError(f"Forbidden request fields: {sorted(forbidden)}")
    return payload


def forbidden_fields(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).casefold() in FORBIDDEN_FIELD_NAMES:
                found.add(str(key))
            found.update(forbidden_fields(child))
    elif isinstance(value, list):
        for child in value:
            found.update(forbidden_fields(child))
    return found


def validate_output(output: BatchAgentOutput, payload: dict[str, Any]) -> BatchAgentOutput:
    expected_claims = {item["claim_id"] for item in payload["claims"]}
    seen_claims = [item.claim_id for item in output.decisions]
    if len(seen_claims) != len(set(seen_claims)) or set(seen_claims) != expected_claims:
        raise ValueError("Agent must return every claim exactly once")
    expected_options = set(range(1, len(payload["options"]) + 1))
    for decision in output.decisions:
        seen_options = [item.option_number for item in decision.options]
        if len(seen_options) != len(set(seen_options)) or set(seen_options) != expected_options:
            raise ValueError(f"{decision.claim_id}: agent must return every option exactly once")
        for option in decision.options:
            # A new sentence is required to start like one. This avoids treating
            # biomedical abbreviations such as "T. cruzi" or "spp. ni" as two
            # sentences while still rejecting ordinary multi-sentence output.
            if len(re.split(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÜ¿¡])", option.justification.strip())) > 1:
                raise ValueError(f"{decision.claim_id}: justification must be one sentence")
    return output


def stance_column(option_number: int) -> str:
    return f"stance_opt{option_number}__SUPPORT_ATTACK_NONE_NO_SE"


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def item_id(case_id: str, proposition_id: str, origin_type: str) -> str:
    prefix = "ext" if origin_type == "external_evidence" else "clin"
    return f"{prefix}:{case_id}:{proposition_id}"


def prediction_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows
