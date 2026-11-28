"""Run the complete reference pipeline without credentials or network access."""

import argparse
import json
import sys
from pathlib import Path

root = Path(__file__).parents[1]
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root))

from aamas_framework.domain.models import ClinicalCase
from examples.example_factory import build_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=root / "examples" / "case.json")
    parser.add_argument("--output", type=Path, default=root / "runs" / "reviewer-example")
    parser.add_argument("--run-id", default="reviewer-example")
    args = parser.parse_args()

    case = ClinicalCase.model_validate(json.loads(args.case.read_text(encoding="utf-8-sig")))
    result = build_pipeline().run(case, args.output, args.run_id)
    print(json.dumps({
        "status": result.manifest.status,
        "run_id": result.manifest.run_id,
        "traceability_rate": result.traceability_metrics["traceability_rate"],
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()

