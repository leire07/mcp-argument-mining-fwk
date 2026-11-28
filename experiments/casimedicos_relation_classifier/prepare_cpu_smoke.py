"""Build the reproducible, balanced TRAIN subset used by the CPU smoke test."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


LABELS = ("NONE", "SUPPORT", "ATTACK")


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = read_jsonl(args.input)
    by_label = {label: [] for label in LABELS}
    for record in records:
        by_label[record["label"]].append(record)

    rng = random.Random(args.seed)
    selected: list[dict] = []
    selected_ids: dict[str, list[str]] = {}
    for label in LABELS:
        if len(by_label[label]) < args.per_class:
            raise ValueError(f"Not enough {label} examples for sample size {args.per_class}")
        sample = rng.sample(by_label[label], args.per_class)
        selected.extend(sample)
        selected_ids[label] = [item["example_id"] for item in sample]
    rng.shuffle(selected)

    args.output.mkdir(parents=True, exist_ok=False)
    subset_path = args.output / "train_stratified.jsonl"
    with subset_path.open("w", encoding="utf-8") as handle:
        for record in selected:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    manifest = {
        "purpose": "CPU-only feasibility smoke test; not a paper result",
        "source": str(args.input),
        "source_sha256": sha256(args.input),
        "selection": "uniform sample without replacement within each label, then seeded shuffle",
        "seed": args.seed,
        "per_class": args.per_class,
        "source_distribution": dict(Counter(item["label"] for item in records)),
        "sample_distribution": dict(Counter(item["label"] for item in selected)),
        "sample_size": len(selected),
        "selected_example_ids": selected_ids,
        "test_used": False,
    }
    (args.output / "sample_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({**manifest, "selected_example_ids": "recorded in manifest"}, indent=2))


if __name__ == "__main__":
    main()
