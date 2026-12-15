"""Read the IndoNLU EmoT and SmSA files and write the repo's JSONL format.

The dataset ships in two columns with no header on SmSA and a `label,tweet`
header on EmoT. This converts either into `{id, text, label, source}` and keeps
the label vocabulary as it is in the source. Do not remap source labels onto
our six classes: the source never claimed them.

    python scripts/ingest_indonlu.py data/raw/emot_train.csv --task emot --out data/emot.jsonl
    python scripts/ingest_indonlu.py data/raw/smsa_train.tsv --task smsa --out data/smsa.jsonl
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

EMOT_LABELS = ("anger", "happy", "sadness", "fear", "love")
SMSA_LABELS = ("positive", "negative", "neutral")


def read_emot(path: Path) -> list[tuple[str, str]]:
    """`label,tweet` header, two columns."""
    rows: list[tuple[str, str]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != ["label", "tweet"]:
            raise SystemExit(f"{path}: unexpected header {header!r}, want ['label', 'tweet']")
        for line, row in enumerate(reader, start=2):
            if len(row) < 2:
                continue
            label, text = row[0].strip().lower(), row[1].strip()
            if label not in EMOT_LABELS:
                raise SystemExit(f"{path}:{line}: unknown emot label {label!r}")
            rows.append((label, text))
    return rows


def read_smsa(path: Path) -> list[tuple[str, str]]:
    """No header, tab-separated `text<TAB>label`."""
    rows: list[tuple[str, str]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for line, row in enumerate(reader, start=1):
            if len(row) < 2:
                continue
            text, label = row[0].strip(), row[1].strip().lower()
            if label not in SMSA_LABELS:
                raise SystemExit(f"{path}:{line}: unknown smsa label {label!r}")
            rows.append((label, text))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="convert IndoNLU task files to JSONL")
    parser.add_argument("source", type=Path)
    parser.add_argument("--task", choices=("emot", "smsa"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    rows = read_emot(args.source) if args.task == "emot" else read_smsa(args.source)
    if not rows:
        print(f"{args.source}: no rows", file=sys.stderr)
        return 1

    labels = EMOT_LABELS if args.task == "emot" else SMSA_LABELS
    counts = collections.Counter(label for label, _ in rows)
    unknown = set(counts) - set(labels)
    if unknown:
        print(f"unexpected labels: {sorted(unknown)}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for index, (label, text) in enumerate(rows):
            handle.write(
                json.dumps(
                    {
                        "id": f"{args.task}-{index:05d}",
                        "text": text,
                        "label": label,
                        "source": f"indonlu/{args.task}",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"{len(rows)} row(s) from {args.source.name} -> {args.out}")
    for label in labels:
        print(f"  {label:<10} {counts.get(label, 0):>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
