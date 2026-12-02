"""Store one official evaluation and its run settings in a common format.

Example:
    python -m scripts.record_experiment --run-id baseline --hypothesis control \
        --evaluation results/d12_baseline.json
"""

import argparse
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--hypothesis", required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--settings", type=Path, help="JSON with seed, commands, data, and checkpoint details")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("--run-id may contain only letters, digits, _ and -")

    with args.evaluation.open(encoding="utf-8") as f:
        evaluation = json.load(f)
    if not all(key in evaluation for key in ("model", "suite", "summary", "budget")):
        parser.error("--evaluation must be an official scripts.evaluate JSON result")

    settings = {}
    if args.settings:
        with args.settings.open(encoding="utf-8") as f:
            settings = json.load(f)
        if not isinstance(settings, dict):
            parser.error("--settings must contain a JSON object")

    record = {
        "run_id": args.run_id,
        "hypothesis": args.hypothesis,
        "settings": settings,
        "evaluation": evaluation,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{args.run_id}.json"
    with output.open("w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(output)


if __name__ == "__main__":
    main()
