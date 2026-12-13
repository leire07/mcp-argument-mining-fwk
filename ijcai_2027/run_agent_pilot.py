from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

try:
    from .common import (
        BatchAgentOutput, DEFAULT_CONFIG, DEFAULT_PROMPT, build_batches, canonical_json,
        load_cases, load_config, request_payload, sha256_text, validate_output, write_json,
        write_jsonl,
    )
except ImportError:
    from common import (
        BatchAgentOutput, DEFAULT_CONFIG, DEFAULT_PROMPT, build_batches, canonical_json,
        load_cases, load_config, request_payload, sha256_text, validate_output, write_json,
        write_jsonl,
    )


FAKE_MODEL = "fake-deterministic-v1"
FAKE_TIMESTAMP = "1970-01-01T00:00:00+00:00"


class RealCallError(RuntimeError):
    def __init__(self, message: str, events: list[dict[str, Any]], usage: dict[str, int]):
        super().__init__(message)
        self.events = events
        self.usage = usage


def _safe_error(exc: Exception) -> dict[str, str]:
    message = str(exc)
    for name in ("OPENAI_API_KEY", "GOOGLE_API_KEY"):
        secret = os.getenv(name)
        if secret:
            message = message.replace(secret, "[REDACTED]")
    message = re.sub(r"Bearer\s+\S+", "Bearer [REDACTED]", message, flags=re.IGNORECASE)
    return {"type": type(exc).__name__, "message": message[:1500]}


def _fake_output(payload: dict[str, Any]) -> BatchAgentOutput:
    decisions = []
    for claim in payload["claims"]:
        claim_digest = int(sha256_text(f"app:{payload['case_id']}:{claim['claim_id']}")[:8], 16)
        applicability = ("APLICA", "PARCIAL", "NO_APLICA")[claim_digest % 3]
        options = []
        for option in payload["options"]:
            digest = int(sha256_text(
                f"stance:{payload['case_id']}:{claim['claim_id']}:{option['option_number']}"
            )[:8], 16)
            if applicability == "NO_APLICA":
                stance = "NONE"
            elif digest % 11 == 0:
                stance = "ATTACK"
            elif digest % 5 == 0:
                stance = "SUPPORT"
            else:
                stance = "NONE"
            options.append({
                "option_number": option["option_number"],
                "stance": stance,
                "justification": f"Deterministic fake classification for option {option['option_number']}.",
            })
        decisions.append({
            "claim_id": claim["claim_id"],
            "applicability": applicability,
            "options": options,
        })
    return BatchAgentOutput.model_validate({"decisions": decisions})


def _fake_usage(rendered_request: str, raw_response: str) -> dict[str, int]:
    prompt_tokens = len(rendered_request.split())
    response_tokens = len(raw_response.split())
    return {
        "prompt_token_count": prompt_tokens,
        "candidates_token_count": response_tokens,
        "total_token_count": prompt_tokens + response_tokens,
    }


async def _run_real_call(agent: Any, rendered_request: str) -> tuple[Any, list[dict[str, Any]], dict[str, int]]:
    from google.adk.agents.run_config import RunConfig
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    sessions = InMemorySessionService()
    session = await sessions.create_session(app_name="ijcai_2027_stance_pilot", user_id="local")
    runner = Runner(agent=agent, app_name="ijcai_2027_stance_pilot", session_service=sessions)
    content = types.Content(role="user", parts=[types.Part(text=rendered_request)])
    events: list[dict[str, Any]] = []
    usage: dict[str, int] = {}
    try:
        async for event in runner.run_async(
            user_id="local",
            session_id=session.id,
            new_message=content,
            run_config=RunConfig(max_llm_calls=2),
        ):
            events.append(event.model_dump(mode="json", exclude_none=True))
            if event.usage_metadata:
                for key, value in event.usage_metadata.model_dump(exclude_none=True).items():
                    if isinstance(value, int):
                        usage[key] = usage.get(key, 0) + value
            if event.error_code:
                raise RuntimeError(f"Model event failed with code {event.error_code}")
        current = await sessions.get_session(
            app_name="ijcai_2027_stance_pilot", user_id="local", session_id=session.id
        )
        if current is None or "stance_output" not in current.state:
            raise RuntimeError("Agent did not produce state['stance_output']")
        return current.state["stance_output"], events, usage
    except Exception as exc:
        raise RealCallError(str(exc), events, usage) from exc


def _build_real_agent(settings: Any, prompt: str) -> Any:
    from google.adk.agents import LlmAgent
    from google.genai import types
    from clinical_retrieval.agents import make_model

    return LlmAgent(
        name="ijcai_stance_agent",
        model=make_model(settings),
        instruction=prompt,
        output_schema=BatchAgentOutput,
        output_key="stance_output",
        include_contents="none",
        generate_content_config=types.GenerateContentConfig(temperature=0),
    )


def _call_id(model: str, prompt_hash: str, request_hash: str) -> str:
    return sha256_text(f"{model}\n{prompt_hash}\n{request_hash}")[:24]


def _completed_record(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "validated":
            return None
        BatchAgentOutput.model_validate(record["validated_output"])
        return record
    except (OSError, ValueError, ValidationError, KeyError):
        return None


def _archive_previous_attempt(call_path: Path, attempts_dir: Path) -> None:
    if not call_path.exists():
        return
    previous = json.loads(call_path.read_text(encoding="utf-8"))
    attempts_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(attempts_dir.glob(f"{previous['call_id']}.attempt-*.json"))
    archive_path = attempts_dir / f"{previous['call_id']}.attempt-{len(existing) + 1:02d}.json"
    write_json(archive_path, previous)


def _attempt_records(attempts_dir: Path) -> list[dict[str, Any]]:
    if not attempts_dir.exists():
        return []
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(attempts_dir.glob("*.json"))
    ]


def _prediction_rows(records: list[dict[str, Any]], case_order: dict[str, int]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        request = record["request"]
        for decision in record["validated_output"]["decisions"]:
            for option in decision["options"]:
                rows.append({
                    "case_id": request["case_id"],
                    "claim_id": decision["claim_id"],
                    "option_number": option["option_number"],
                    "applicability": decision["applicability"],
                    "stance": option["stance"],
                    "justification": option["justification"],
                    "call_id": record["call_id"],
                    "model": record["model"],
                })
    rows.sort(key=lambda item: (
        case_order[item["case_id"]], item["claim_id"], item["option_number"]
    ))
    return rows


async def run_pilot(
    output: Path,
    config_path: Path = DEFAULT_CONFIG,
    prompt_path: Path = DEFAULT_PROMPT,
    fake: bool = False,
    retry_failures: bool = False,
    stop_after_batches: int | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    cases = load_cases(config_path)
    prompt = prompt_path.read_text(encoding="utf-8")
    prompt_hash = sha256_text(prompt)
    batches = build_batches(cases, config["max_pairs_per_call"])
    if len(batches) > config["expected"]["max_calls"]:
        raise ValueError("Batch construction exceeds the protocol call limit")

    if fake:
        model = FAKE_MODEL
        agent = None
    else:
        from clinical_retrieval.config import Settings
        settings = Settings.from_env()
        model = settings.model
        agent = _build_real_agent(settings, prompt)

    output.mkdir(parents=True, exist_ok=True)
    calls_dir = output / "calls"
    calls_dir.mkdir(parents=True, exist_ok=True)
    attempts_dir = output / "attempts"
    (output / "prompt_used.md").write_text(prompt, encoding="utf-8", newline="\n")

    validated_records: list[dict[str, Any]] = []
    failed_records: list[dict[str, Any]] = []
    processed = 0
    for batch_index, batch in enumerate(batches, 1):
        payload = request_payload(batch)
        rendered_request = canonical_json(payload)
        request_hash = sha256_text(rendered_request)
        call_id = _call_id(model, prompt_hash, request_hash)
        call_path = calls_dir / f"{call_id}.json"
        existing = _completed_record(call_path)
        if existing:
            validated_records.append(existing)
            continue
        if call_path.exists() and not retry_failures:
            failed_records.append(json.loads(call_path.read_text(encoding="utf-8")))
            continue
        if call_path.exists() and retry_failures:
            _archive_previous_attempt(call_path, attempts_dir)
        if stop_after_batches is not None and processed >= stop_after_batches:
            break

        started_at = FAKE_TIMESTAMP if fake else datetime.now(timezone.utc).isoformat()
        base_record = {
            "call_id": call_id,
            "batch_index": batch_index,
            "model": model,
            "temperature": 0,
            "started_at": started_at,
            "prompt_template_sha256": prompt_hash,
            "rendered_request_sha256": request_hash,
            "request": payload,
            "pair_count": batch["pair_count"],
            "cost": None,
        }
        raw_response: Any = None
        usage: dict[str, int] = {}
        try:
            if fake:
                parsed = _fake_output(payload)
                raw_response: Any = parsed.model_dump(mode="json")
                usage = _fake_usage(rendered_request, canonical_json(raw_response))
            else:
                raw, raw_response, usage = await _run_real_call(agent, rendered_request)
                parsed = BatchAgentOutput.model_validate_json(raw) if isinstance(raw, str) else BatchAgentOutput.model_validate(raw)
            parsed = validate_output(parsed, payload)
            record = {
                **base_record,
                "completed_at": FAKE_TIMESTAMP if fake else datetime.now(timezone.utc).isoformat(),
                "status": "validated",
                "raw_response": raw_response,
                "validated_output": parsed.model_dump(mode="json"),
                "usage": usage,
                "sanitized_error": None,
            }
            write_json(call_path, record)
            validated_records.append(record)
        except Exception as exc:
            if isinstance(exc, RealCallError):
                raw_response = exc.events
                usage = exc.usage
            record = {
                **base_record,
                "completed_at": FAKE_TIMESTAMP if fake else datetime.now(timezone.utc).isoformat(),
                "status": "failed",
                "raw_response": raw_response,
                "validated_output": None,
                "usage": usage,
                "sanitized_error": _safe_error(exc),
            }
            write_json(call_path, record)
            failed_records.append(record)
        processed += 1

    case_order = {case.case_id: index for index, case in enumerate(cases)}
    predictions = _prediction_rows(validated_records, case_order)
    write_jsonl(output / "agent_predictions.jsonl", predictions)

    stance_by_case: dict[str, Counter] = defaultdict(Counter)
    applicability_by_case: dict[str, dict[str, str]] = defaultdict(dict)
    for row in predictions:
        stance_by_case[row["case_id"]][row["stance"]] += 1
        applicability_by_case[row["case_id"]][row["claim_id"]] = row["applicability"]
    archived_attempts = _attempt_records(attempts_dir)
    usage_total: Counter = Counter()
    for record in validated_records + failed_records + archived_attempts:
        usage_total.update(record.get("usage") or {})
    summary = {
        "header": "diagnóstico dirigido",
        "mode": "fake" if fake else "real",
        "model": model,
        "calls_expected": len(batches),
        "calls_validated": len(validated_records),
        "calls_failed": [record.get("call_id") for record in failed_records],
        "provider_attempts": len(validated_records) + len(failed_records) + len(archived_attempts),
        "archived_failed_attempts": sum(
            record.get("status") == "failed" for record in archived_attempts
        ),
        "archived_attempts_missing_raw_response": sum(
            record.get("raw_response") is None for record in archived_attempts
        ),
        "pairs_validated": len(predictions),
        "usage": dict(usage_total),
        "stance_counts_by_case": {case: dict(counts) for case, counts in stance_by_case.items()},
        "applicability_counts_by_case": {
            case: dict(Counter(values.values())) for case, values in applicability_by_case.items()
        },
    }
    write_json(output / "automatic_summary.json", summary)
    manifest = {
        "protocol": config["protocol"],
        "protocol_version": config["protocol_version"],
        "protocol_date": config["protocol_date"],
        "mode": summary["mode"],
        "model": model,
        "prompt_path": str(prompt_path),
        "prompt_template_sha256": prompt_hash,
        "input_sha256": {case.case_id: case.input_hashes for case in cases},
        "expected": config["expected"],
        "observed": {
            "calls": len(batches),
            "validated_calls": len(validated_records),
            "failed_calls": len(failed_records),
            "provider_attempts": summary["provider_attempts"],
            "archived_failed_attempts": summary["archived_failed_attempts"],
            "pairs": len(predictions),
        },
    }
    write_json(output / "run_manifest.json", manifest)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the IJCAI 2027 E-B stance pilot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--fake", action="store_true", help="Use the deterministic fake model")
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()
    summary = asyncio.run(run_pilot(
        output=args.output,
        config_path=args.config,
        prompt_path=args.prompt,
        fake=args.fake,
        retry_failures=args.retry_failures,
    ))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    raise SystemExit(0 if not summary["calls_failed"] else 2)


if __name__ == "__main__":
    main()
