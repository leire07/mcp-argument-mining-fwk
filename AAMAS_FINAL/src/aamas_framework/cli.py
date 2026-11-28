import argparse
import importlib
import json
from pathlib import Path

from .domain.models import ClinicalCase


def load_factory(path: str):
    module_name, function_name = path.split(":", 1)
    return getattr(importlib.import_module(module_name), function_name)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one clinical case through injected framework adapters")
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--factory", required=True, help="Python path module:function returning FrameworkPipeline")
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    case = ClinicalCase.model_validate(json.loads(args.case.read_text(encoding="utf-8-sig")))
    pipeline = load_factory(args.factory)()
    result = pipeline.run(case, args.output, args.run_id)
    print(json.dumps({
        "status": result.manifest.status,
        "run_id": result.manifest.run_id,
        "traceability_rate": result.traceability_metrics["traceability_rate"],
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
