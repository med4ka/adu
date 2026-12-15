"""Run a model through the folds and print the report.

    python scripts/evaluate.py data/emot.jsonl --folds 4 --stratified --labels emot --model
    python scripts/evaluate.py data/sample/sample.jsonl --folds 3 --min-train 8

Three lines are always printed for the final fold: the model, the keyword
baseline where one exists for the label set, and the majority class. A model
ships only when it beats the other two on that same fold.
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
    confusion,
    format_report,
    macro_f1,
    per_class_report,
    score_fold,
    stratified_folds,
    time_folds,
)
from adu.model import TfidfNaiveBayes  # noqa: E402

# Label sets the six-class keyword baseline does not speak. For these the
# evaluator still measures, and reports the majority class as the only floor.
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
    parser.add_argument("--model", action="store_true", help="score TF-IDF + Naive Bayes")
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
    scored_labels = OTHER_LABEL_SETS.get(args.labels)

    rows = []
    final: dict[str, tuple[list[str], list[str]]] = {}

    for fold in folds:
        train_texts = [texts[i] for i in fold.train_idx]
        train_labels = [labels[i] for i in fold.train_idx]
        test_texts = [texts[i] for i in fold.test_idx]
        test_labels = [labels[i] for i in fold.test_idx]

        majority = MajorityBaseline().fit(train_texts, train_labels)
        majority_predictions = majority.predict(test_texts)

        if args.model:
            model = TfidfNaiveBayes().fit(train_texts, train_labels)
            predictions = model.predict(test_texts)
            rows.append(score_fold(fold, test_labels, predictions, scored_labels))
        elif use_keywords:
            keywords = KeywordBaseline().fit(train_texts, train_labels)
            predictions = keywords.predict(test_texts)
            rows.append(score_fold(fold, test_labels, predictions, scored_labels))
        else:
            # No cues exist for this label set, so the majority class is the
            # only floor and both report lines read the same on purpose.
            predictions = majority_predictions
            rows.append(score_fold(fold, test_labels, predictions, scored_labels))

        final = {
            "truth": test_labels,
            "primary": predictions,
            "majority": majority_predictions,
        }

    truth = final["truth"]
    primary_pred = final["primary"]
    majority_pred = final["majority"]

    per_class = per_class_report(truth, primary_pred, scored_labels)
    primary_f1 = macro_f1(truth, primary_pred, scored_labels)
    primary_acc = accuracy(truth, primary_pred)
    majority_f1 = macro_f1(truth, majority_pred, scored_labels)
    majority_acc = accuracy(truth, majority_pred)

    if args.json:
        payload = {
            "mode": mode,
            "rows": len(records),
            "estimator": (
                "tfidf-naive-bayes" if args.model else ("keyword" if use_keywords else "majority")
            ),
            "folds": [fold.__dict__ for fold in rows],
            "final_fold": {
                "macro_f1": primary_f1,
                "accuracy": primary_acc,
                "majority_macro_f1": majority_f1,
                "majority_accuracy": majority_acc,
                "confusion": confusion(truth, primary_pred, scored_labels),
                "per_class": per_class,
            },
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(format_report(rows, per_class))
    print()
    print(f"split mode: {mode}" + ("" if has_time else " (no timestamps: scores are weaker)"))
    print(
        f"final fold, {primary_name(args, use_keywords):<17}: "
        f"macro_f1={primary_f1:.3f}  accuracy={primary_acc:.3f}"
    )
    print(
        f"final fold, majority class   : macro_f1={majority_f1:.3f}  accuracy={majority_acc:.3f}"
    )
    print()

    if args.model:
        if primary_f1 > majority_f1:
            print("beats the majority floor on the same fold.")
        else:
            print("does not beat the majority floor. A model that does not beat it is not shipped.")
    elif use_keywords:
        print("A model ships only when it beats both rows above on the same final fold.")
    else:
        print(f"label set '{args.labels}' has no keyword cues; the majority class is the floor.")
    return 0


def primary_name(args: argparse.Namespace, use_keywords: bool) -> str:
    if args.model:
        return "tfidf nb"
    return "keyword baseline" if use_keywords else "majority baseline"


if __name__ == "__main__":
    raise SystemExit(main())
