"""Run the frozen DecisionAgent conditions case by case without replacing failures."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ["CASE_ONLY", "CASE_EVIDENCE", "CASE_PROPOSITIONS", "CASE_XAIF"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-timestamp", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []
    with args.log.open("w", encoding="utf-8") as log:
        for position, item in enumerate(manifest["selected"], start=1):
            case_id = item["case_id"]
            case_run = ROOT / "runs" / case_id / args.run_timestamp
            output = args.output_root / case_id
            command = [
                sys.executable, "-X", "utf8", "-m", "clinical_decision",
                "--case-runs", str(case_run), "--output", str(output),
                "--model", args.model, "--temperature", str(args.temperature),
                "--run-id", f"decision-validation55-{case_id}",
                "--conditions", *CONDITIONS,
            ]
            started = time.monotonic()
            print(f"START {position:02d}/{len(manifest['selected'])} {case_id}", flush=True)
            completed = subprocess.run(
                command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
            )
            elapsed = round(time.monotonic() - started, 3)
            log.write(f"\n===== {case_id} exit={completed.returncode} seconds={elapsed} =====\n")
            log.write(completed.stdout)
            log.flush()
            status = "completed" if completed.returncode == 0 and (output / "predictions.csv").exists() else "failed"
            results.append({
                "case_id": case_id, "status": status, "returncode": completed.returncode,
                "elapsed_seconds": elapsed, "output": str(output.resolve()),
            })
            print(f"END   {position:02d}/{len(manifest['selected'])} {case_id} {status} {elapsed}s", flush=True)
    summary = {
        "manifest": str(args.manifest), "model": args.model, "temperature": args.temperature,
        "conditions": CONDITIONS, "completed_count": sum(x["status"] == "completed" for x in results),
        "failed_count": sum(x["status"] == "failed" for x in results), "replacement_cases": [],
        "results": results,
    }
    summary_path = args.log.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    raise SystemExit(0 if summary["failed_count"] == 0 else 1)


if __name__ == "__main__":
    main()
