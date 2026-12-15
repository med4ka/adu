"""Run the baseline through walk-forward folds and print the report.

    python scripts/evaluate.py data/sample/sample.jsonl --folds 3

Exits non-zero when the input cannot produce folds, so CI notices a dataset that
quietly shrank below the minimum.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adu.baseline import KeywordBaseline  # noqa: E402
from adu.evalkit import (  # noqa: E402
    accuracy,
    format_report,
    macro_f1,
    per_class_report,
    score_fold,
    time_folds,
)


def load_records(path: Path) -> list[dict]:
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
            for field in ("id", "text", "label", "collected_at"):
                if field not in record:
                    raise SystemExit(f"{path}:{lineno}: missing field {field!r}")
            records.append(record)
    return records


class MajorityBaseline:
    """Predicts the most frequent training label. The floor beneath the floor."""

    def __init__(self) -> None:
        self.label = "other"

    def fit(self, texts: list[str], labels: list[str]) -> MajorityBaseline:
        counts: dict[str, int] = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        if counts:
            self.label = max(counts, key=counts.get)  # type: ignore[arg-type]
        return self

    def predict(self, texts: list[str]) -> list[str]:
        return [self.label] * len(texts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="walk-forward evaluation")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--min-train", type=int, default=8)
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    args = parser.parse_args(argv)

    records = load_records(args.dataset)
    # Order matters: the split is chronological, so the file must be sorted by
    # collection time before folds mean anything.
    records.sort(key=lambda record: record["collected_at"])

    texts = [record["text"] for record in records]
    labels = [record["label"] for record in records]

    folds = list(time_folds(len(records), n_folds=args.folds, min_train=args.min_train))
    if not folds:
        print("no folds produced", file=sys.stderr)
        return 1

    rows = []
    final_truth: list[str] = []
    final_pred: list[str] = []
    final_majority: list[str] = []

    for fold in folds:
        train_texts = [texts[i] for i in fold.train_idx]
        train_labels = [labels[i] for i in fold.train_idx]
        test_texts = [texts[i] for i in fold.test_idx]
        test_labels = [labels[i] for i in fold.test_idx]

        model = KeywordBaseline().fit(train_texts, train_labels)
        majority = MajorityBaseline().fit(train_texts, train_labels)

        predictions = model.predict(test_texts)
        majority_predictions = majority.predict(test_texts)

        rows.append(score_fold(fold, test_labels, predictions))
        final_truth, final_pred, final_majority = (
            test_labels,
            predictions,
            majority_predictions,
        )

    report = per_class_report(final_truth, final_pred)

    if args.json:
        print(
            json.dumps(
                {
                    "folds": [fold.__dict__ for fold in rows],
                    "final_fold": {
                        "macro_f1": macro_f1(final_truth, final_pred),
                        "accuracy": accuracy(final_truth, final_pred),
                        "majority_macro_f1": macro_f1(final_truth, final_majority),
                        "majority_accuracy": accuracy(final_truth, final_majority),
                        "per_class": report,
                    },
                },
                indent=2,
            )
        )
        return 0

    print(format_report(rows, report))
    print()
    print(f"final fold, keyword baseline : macro_f1={macro_f1(final_truth, final_pred):.3f}"
          f"  accuracy={accuracy(final_truth, final_pred):.3f}")
    print(f"final fold, majority class   : macro_f1={macro_f1(final_truth, final_majority):.3f}"
          f"  accuracy={accuracy(final_truth, final_majority):.3f}")
    print()
    print("A model ships only when it beats both rows above on the same final fold.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
