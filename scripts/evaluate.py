"""Run the baseline through walk-forward folds and print the report.

    python scripts/evaluate.py data/sample/sample.jsonl --folds 3 --min-train 8
    python scripts/evaluate.py data/emot.jsonl --folds 4 --stratified --labels emot

With timestamps the folds are chronological (`time_folds`). Without them the
data has no ordering, so `--stratified` is accepted and the report says which
mode ran: a shuffled fold answers "can the model separate these labels", not
"will it hold up next month".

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
    stratified_folds,
    time_folds,
)

# Label sets the six-class keyword baseline does not speak. For these the
# evaluator still measures, using the majority class as the only floor, and it
# reports that instead of pretending the keyword cues fit.
OTHER_LABEL_SETS = {
    "emot": ("anger", "happy", "sadness", "fear", "love"),
    "smsa": ("positive", "negative", "neutral"),
}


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
            for field in ("id", "text", "label"):
                if field not in record:
                    raise SystemExit(f"{path}:{lineno}: missing field {field!r}")
            records.append(record)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="walk-forward evaluation")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--min-train", type=int, default=8)
    parser.add_argument(
        "--stratified", action="store_true", help="shuffled folds, no timestamps needed"
    )
    parser.add_argument("--labels", choices=tuple(OTHER_LABEL_SETS), default="")
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    args = parser.parse_args(argv)

    records = load_records(args.dataset)

    has_time = all("collected_at" in record for record in records)
    if not has_time and not args.stratified:
        print(
            "records have no collected_at, so chronological folds cannot be built.\n"
            "Pass --stratified to accept shuffled folds; the report will say so.",
            file=sys.stderr,
        )
        return 1

    if has_time:
        records.sort(key=lambda record: record["collected_at"])
        folds = list(time_folds(len(records), n_folds=args.folds, min_train=args.min_train))
        mode = "chronological"
    else:
        labels_for_folds = [record["label"] for record in records]
        folds = list(stratified_folds(labels_for_folds, n_folds=args.folds))
        mode = "stratified"

    if not folds:
        print("no folds produced", file=sys.stderr)
        return 1

    texts = [record["text"] for record in records]
    labels = [record["label"] for record in records]

    use_keywords = not args.labels
    known = OTHER_LABEL_SETS.get(args.labels)
    scored_labels = known  # None means "use the schema's six classes"

    rows = []
    final_truth: list[str] = []
    final_pred: list[str] = []
    final_majority: list[str] = []

    for fold in folds:
        train_texts = [texts[i] for i in fold.train_idx]
        train_labels = [labels[i] for i in fold.train_idx]
        test_texts = [texts[i] for i in fold.test_idx]
        test_labels = [labels[i] for i in fold.test_idx]

        majority = MajorityBaseline().fit(train_texts, train_labels)
        majority_predictions = majority.predict(test_texts)

        if use_keywords:
            model = KeywordBaseline().fit(train_texts, train_labels)
            predictions = model.predict(test_texts)
        else:
            # No cues exist for these label sets, so the majority class is the
            # only floor and both report lines read the same on purpose.
            predictions = majority_predictions

        rows.append(score_fold(fold, test_labels, predictions, scored_labels))
        final_truth, final_pred, final_majority = test_labels, predictions, majority_predictions

    per_class = per_class_report(final_truth, final_pred, scored_labels)

    if args.json:
        print(
            json.dumps(
                {
                    "mode": mode,
                    "rows": len(records),
                    "folds": [fold.__dict__ for fold in rows],
                    "final_fold": {
                        "macro_f1": macro_f1(final_truth, final_pred, scored_labels),
                        "accuracy": accuracy(final_truth, final_pred),
                        "majority_macro_f1": macro_f1(final_truth, final_majority, scored_labels),
                        "majority_accuracy": accuracy(final_truth, final_majority),
                    },
                },
                indent=2,
            )
        )
        return 0

    print(format_report(rows, per_class))
    print()
    print(f"split mode: {mode}" + ("" if has_time else " (no timestamps: scores are weaker)"))
    keyword_f1 = macro_f1(final_truth, final_pred, scored_labels)
    keyword_acc = accuracy(final_truth, final_pred)
    majority_f1 = macro_f1(final_truth, final_majority, scored_labels)
    majority_acc = accuracy(final_truth, final_majority)
    print(f"final fold, keyword baseline : macro_f1={keyword_f1:.3f}  accuracy={keyword_acc:.3f}")
    print(f"final fold, majority class   : macro_f1={majority_f1:.3f}  accuracy={majority_acc:.3f}")
    print()
    if use_keywords:
        print("A model ships only when it beats both rows above on the same final fold.")
    else:
        print(f"label set '{args.labels}' has no keyword cues; the majority class is the floor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
