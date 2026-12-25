#!/usr/bin/env python3
"""Evaluate machine-readable training acceptance metrics and exit nonzero if any target fails."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training_acceptance import evaluate_all_reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check scientific training acceptance gates.")
    parser.add_argument("--models-dir", type=Path, required=True, help="Directory containing model_configurations/")
    parser.add_argument("--output-json", type=Path, help="Optional path to write JSON acceptance report")
    args = parser.parse_args(argv)

    report = evaluate_all_reports(args.models_dir.resolve())
    text = json.dumps(report, indent=2)
    print(text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
