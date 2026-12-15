"""Label sheet validator and the bridge into the dataset.

The sheet is CSV with four columns: id, text, label, note. Annotators write the
Indonesian label name because that is the word they think in; this converts to
the code name in schema.py and refuses anything it does not recognise.

    python scripts/annotate.py check data/sheets/sheet.csv
    python scripts/annotate.py export data/sheets/sheet.csv data/dataset.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adu.schema import ID_TO_LABEL, LABEL_NAMES  # noqa: E402

REQUIRED_COLUMNS = ("id", "text", "label", "note")
MIN_TEXT_CHARS = 12
MAX_TEXT_CHARS = 2000


def read_sheet(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise SystemExit(f"{path}: empty sheet")
        missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise SystemExit(f"{path}: missing column(s) {', '.join(missing)}")
        return [dict(row) for row in reader]


def check(rows: list[dict[str, str]]) -> list[str]:
    """Return a list of problems. Empty means the sheet is usable."""
    problems: list[str] = []
    seen_ids: set[str] = set()

    for line, row in enumerate(rows, start=2):
        where = f"line {line}"
        row_id = (row.get("id") or "").strip()
        text = (row.get("text") or "").strip()
        label = (row.get("label") or "").strip().lower()

        if not row_id:
            problems.append(f"{where}: empty id")
        elif row_id in seen_ids:
            problems.append(f"{where}: duplicate id {row_id!r}")
        else:
            seen_ids.add(row_id)

        if len(text) < MIN_TEXT_CHARS:
            problems.append(f"{where}: text shorter than {MIN_TEXT_CHARS} characters")
        if len(text) > MAX_TEXT_CHARS:
            problems.append(f"{where}: text longer than {MAX_TEXT_CHARS} characters")

        if label not in ID_TO_LABEL:
            problems.append(
                f"{where}: unknown label {label!r}; expected one of {sorted(ID_TO_LABEL)}"
            )
    return problems


def export(rows: list[dict[str, str]], path: Path) -> int:
    """Write dataset.jsonl, sorted by id, with code labels."""
    written = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in sorted(rows, key=lambda r: r["id"]):
            label = ID_TO_LABEL[row["label"].strip().lower()]
            record = {
                "id": row["id"].strip(),
                "text": row["text"].strip(),
                "label": label,
                "note": (row.get("note") or "").strip(),
                "source": "annotation",
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="validate or export a label sheet")
    sub = parser.add_subparsers(dest="mode", required=True)

    check_cmd = sub.add_parser("check")
    check_cmd.add_argument("sheet", type=Path)

    export_cmd = sub.add_parser("export")
    export_cmd.add_argument("sheet", type=Path)
    export_cmd.add_argument("out", type=Path)

    args = parser.parse_args(argv)
    rows = read_sheet(args.sheet)
    problems = check(rows)

    if problems:
        for problem in problems[:40]:
            print(problem, file=sys.stderr)
        print(f"{len(problems)} problem(s) in {len(rows)} row(s)", file=sys.stderr)
        return 1

    counts = {name: 0 for name in LABEL_NAMES}
    for row in rows:
        counts[ID_TO_LABEL[row["label"].strip().lower()]] += 1

    print(f"{len(rows)} row(s) valid")
    for name in LABEL_NAMES:
        print(f"  {name:<18} {counts[name]:>4}")
    thinnest = min(counts.values())
    if thinnest < 20:
        print(f"note: thinnest class has {thinnest} rows; the report will be honest about it")

    if args.mode == "export":
        written = export(rows, args.out)
        print(f"wrote {written} record(s) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
