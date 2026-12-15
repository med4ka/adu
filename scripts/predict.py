"""Classify text with a saved model.

    python scripts/predict.py --model models/emot.json "aku takut banget"
    echo "aku takut banget" | python scripts/predict.py --model models/emot.json

Reads each line as one message. Prints label, confidence, and the top two
alternatives, because the second choice is usually the useful signal for triage:
a message that reads 45% fear / 40% anger is not a confident fear.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adu.model import TfidfNaiveBayes  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="classify one message per line")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("text", nargs="*", help="messages; read from stdin when empty")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    if not args.model.is_file():
        print(
            f"model not found: {args.model}\n"
            f"save one with: python scripts/train.py --data data/emot.jsonl --out {args.model}",
            file=sys.stderr,
        )
        return 2

    model = TfidfNaiveBayes.load(args.model)
    lines = args.text if args.text else [line.rstrip("\n") for line in sys.stdin]
    lines = [line for line in lines if line.strip()]

    if not lines:
        print("no input; pass text or pipe lines to stdin", file=sys.stderr)
        return 2

    probabilities = model.predict_proba(lines)

    for index, (text, rows) in enumerate(zip(lines, probabilities, strict=True)):
        ranked = sorted(rows.items(), key=lambda pair: -pair[1])
        label, confidence = ranked[0]

        if args.json:
            import json

            print(
                json.dumps(
                    {
                        "text": text,
                        "label": label,
                        "confidence": round(confidence, 4),
                        "alternatives": [
                            {"label": name, "confidence": round(value, 4)}
                            for name, value in ranked[1:3]
                        ],
                    },
                    ensure_ascii=False,
                )
            )
            continue

        if index:
            print()
        print(f"{label:<8} {confidence:5.0%}  {text}")
        for name, value in ranked[1:3]:
            print(f"{'':<8} {value:5.0%}  ({name})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
