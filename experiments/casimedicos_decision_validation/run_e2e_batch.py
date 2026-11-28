"""Run the frozen E2E pipeline for an already selected validation manifest."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gold-dataset", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    results = []
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("w", encoding="utf-8") as log:
        for item in manifest["selected"]:
            case_id = item["case_id"]
            command = [
                sys.executable, "-X", "utf8", str(ROOT / "experiments/traceable_e2e/run.py"),
                "--case", str(ROOT / item["case_file"]),
                "--config", str(ROOT / "configs/selected_oamf_configuration.yaml"),
                "--registry", str(ROOT / "configs/oamf_public_modules.yaml"),
                "--output-root", str(ROOT / args.output_root),
                "--gold-dataset", str(ROOT / args.gold_dataset),
                "--timestamp", args.timestamp,
            ]
            started = time.monotonic()
            print(f"START {item['selection_order']:02d}/20 {case_id}", flush=True)
            completed = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
            elapsed = round(time.monotonic() - started, 3)
            log.write(f"\n===== {case_id} exit={completed.returncode} seconds={elapsed} =====\n")
            log.write(completed.stdout)
            log.flush()
            run_dir = ROOT / args.output_root / case_id / args.timestamp
            status = "completed" if completed.returncode == 0 and (run_dir / "run_summary.json").exists() else "failed"
            results.append({
                "selection_order": item["selection_order"], "case_id": case_id,
                "status": status, "returncode": completed.returncode, "elapsed_seconds": elapsed,
                "run_dir": str(run_dir),
            })
            print(f"END   {item['selection_order']:02d}/20 {case_id} {status} {elapsed}s", flush=True)
    summary = {
        "selection_manifest": str(args.manifest), "timestamp": args.timestamp,
        "selected_count": len(manifest["selected"]),
        "completed_count": sum(item["status"] == "completed" for item in results),
        "failed_count": sum(item["status"] == "failed" for item in results),
        "replacement_cases": [], "results": results,
    }
    summary_path = args.log.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    raise SystemExit(0 if summary["failed_count"] == 0 else 1)


if __name__ == "__main__":
    main()
