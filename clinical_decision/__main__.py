from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from conn import crear_cliente

from .agent import ClinicalDecisionAgent, audit_prompt, build_prompt
from .evaluation import evaluate_predictions, write_evaluation
from .models import Condition
from .serialization import build_prediction_input


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gold-isolated CasiMedicos end-to-end decision evaluation")
    parser.add_argument("--case-runs", type=Path, nargs="+", required=True,
                        help="Run folders containing 00_input.json ... 09_provenance.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", help="Defaults to LLM_MODEL from .env")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--run-id")
    parser.add_argument("--conditions", nargs="+", choices=[item.value for item in Condition],
                        default=[item.value for item in Condition],
                        help="Conditions to execute; defaults to every registered condition")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Build and audit prompts without contacting the model or opening gold")
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True)
    run_id = args.run_id or f"decision-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    model = args.model or os.getenv("LLM_MODEL", "gpt-5").removeprefix("openai/")
    predictions = []
    audits = []
    case_manifests = []
    prepared = []
    selected_conditions = [Condition(value) for value in args.conditions]
    for case_run in args.case_runs:
        case_run = case_run.resolve()
        case_id = json.loads((case_run / "00_input.json").read_text(encoding="utf-8-sig"))["case_id"]
        case_manifests.append({"case_id": case_id, "run_dir": str(case_run)})
        for condition in selected_conditions:
            prediction_input = build_prediction_input(case_run, condition)
            prompt = build_prompt(prediction_input)
            audit = audit_prompt(prediction_input, prompt)
            if not audit.passed:
                raise ValueError(f"Prompt audit failed: {audit.model_dump(mode='json')}")
            audits.append(audit)
            prompt_dir = args.output / "prompts" / case_id
            prompt_dir.mkdir(parents=True, exist_ok=True)
            (prompt_dir / f"{condition.value}.txt").write_text(prompt, encoding="utf-8")
            write_json(prompt_dir / f"{condition.value}.input.json", prediction_input.model_dump(mode="json"))
            write_json(prompt_dir / f"{condition.value}.audit.json", audit.model_dump(mode="json"))
            prepared.append(prediction_input)

    if args.prepare_only:
        write_json(args.output / "run_manifest.json", {
            "run_id": run_id, "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "prepared_no_model_calls", "model": model,
            "parameters": {"temperature": args.temperature, "structured_output": True},
            "conditions": [condition.value for condition in selected_conditions], "cases": case_manifests,
            "gold_loaded": False, "all_prompt_audits_passed": all(item.passed for item in audits),
            "prompt_audits": [item.model_dump(mode="json") for item in audits],
        })
        print(json.dumps({"output": str(args.output.resolve()), "status": "prepared_no_model_calls"},
                         ensure_ascii=False, indent=2))
        return

    client = crear_cliente()
    agent = ClinicalDecisionAgent(client, model, temperature=args.temperature)
    try:
        for prediction_input in prepared:
            prediction, prompt, audit = agent.predict(prediction_input, run_id=run_id)
            predictions.append(prediction)
    finally:
        client.close()

    # This file is complete before any gold file is opened.
    write_json(args.output / "predictions.pre_gold.json", [item.model_dump(mode="json") for item in predictions])
    gold_files = {item["case_id"]: Path(item["run_dir"]) / "gold_answer.private.json" for item in case_manifests}
    rows, summaries = evaluate_predictions(predictions, gold_files)
    write_evaluation(args.output, rows, summaries)
    write_json(args.output / "run_manifest.json", {
        "run_id": run_id, "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model, "parameters": {"temperature": args.temperature, "structured_output": True},
        "conditions": [condition.value for condition in selected_conditions], "cases": case_manifests,
        "gold_loaded_after_predictions": True,
        "all_prompt_audits_passed": all(item.passed for item in audits),
        "prompt_audits": [item.model_dump(mode="json") for item in audits],
    })
    print(json.dumps({"output": str(args.output.resolve()),
                      "summary": [item.model_dump(mode="json") for item in summaries]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
