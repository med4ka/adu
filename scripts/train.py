"""Train on a dataset and write the model to disk.

    python scripts/train.py --data data/emot.jsonl --out models/emot.json

Prints the training size and class counts so the saved file is never mistaken
for a full-corpus model. The model is a single JSON file, no pickle, so loading
it cannot execute code.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adu.model import TfidfNaiveBayes  # noqa: E402


def load(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(f"{path}:{lineno}: invalid JSON ({error})") from error
            for field in ("text", "label"):
                if field not in record:
                    raise SystemExit(f"{path}:{lineno}: missing field {field!r}")
            records.append(record)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="train and save a model")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--prior",
        choices=("uniform", "empirical"),
        default="uniform",
        help="uniform measured better on EmoT; empirical is the textbook option",
    )
    args = parser.parse_args(argv)

    records = load(args.data)
    if not records:
        print(f"{args.data}: no rows", file=sys.stderr)
        return 1

    texts = [record["text"] for record in records]
    labels = [record["label"] for record in records]

    model = TfidfNaiveBayes(prior=args.prior).fit(texts, labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)

    counts = collections.Counter(labels)
    print(f"trained on {len(records)} row(s) with prior={args.prior}")
    for label in model.classes_:
        print(f"  {label:<10} {counts[label]:>6}")
    print(f"vocabulary {model._vocab_size} term(s)")
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
