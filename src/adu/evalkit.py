"""Walk-forward splitting and the metrics the report is built from.

Standard library only, on purpose. The evaluation harness is the part that must
still run in two years, on a fresh machine, before anyone installs a model
dependency. Metrics are thirty lines; a framework would add a version pin to the
one file that should never need one.

Why not a random split: complaints arrive over time. A random split puts a
December row into training and a March row into test, so the model sees
vocabulary that did not exist yet. The score looks good and means nothing.

`time_folds` keeps the order and never trains on a row later than it predicts.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from adu.schema import LABEL_NAMES


@dataclass(frozen=True)
class Fold:
    index: int
    train_idx: tuple[int, ...]
    test_idx: tuple[int, ...]

    @property
    def train_size(self) -> int:
        return len(self.train_idx)

    @property
    def test_size(self) -> int:
        return len(self.test_idx)


def time_folds(n_samples: int, n_folds: int = 4, min_train: int = 20) -> Iterator[Fold]:
    """Expanding-window folds over rows already sorted oldest-first.

    Each fold trains on a contiguous prefix and tests on the block that follows,
    so `max(train) < min(test)` always holds. A test asserts that invariant,
    because it is the only thing standing between the report and a leaked score.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be at least 1")
    if n_samples < min_train + n_folds:
        raise ValueError(
            f"need at least {min_train + n_folds} rows for {n_folds} folds "
            f"with min_train={min_train}, got {n_samples}"
        )

    # n_samples >= min_train + n_folds guarantees block >= 1, so there is no
    # separate guard for an empty block: that branch could never run.
    block = (n_samples - min_train) // n_folds

    for index in range(n_folds):
        train_end = min_train + block * index
        test_end = n_samples if index == n_folds - 1 else train_end + block
        yield Fold(
            index=index,
            train_idx=tuple(range(0, train_end)),
            test_idx=tuple(range(train_end, test_end)),
        )


def stratified_folds(
    labels: Sequence[str], n_folds: int = 4, seed: int = 7
) -> Iterator[Fold]:
    """Shuffled folds that keep the label mix, for data with no timestamps.

    Weaker than `time_folds` and the docstring says so on purpose. With no
    collection date there is no way to prove a row is not the same event as one
    in training, so a score from these folds answers "can the model separate
    these labels" and not "will it hold up next month".

    Rows are dealt per label, round robin, so every fold sees every label that
    appears often enough.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2 for stratified folds")
    if len(labels) < n_folds:
        raise ValueError(f"need at least {n_folds} rows, got {len(labels)}")

    by_label: dict[str, list[int]] = {}
    for index, label in enumerate(labels):
        by_label.setdefault(label, []).append(index)

    buckets: list[list[int]] = [[] for _ in range(n_folds)]
    for label in sorted(by_label):
        indices = list(by_label[label])
        random.Random(f"{seed}-{label}").shuffle(indices)
        for position, index in enumerate(indices):
            buckets[position % n_folds].append(index)

    for fold_index in range(n_folds):
        test = tuple(sorted(buckets[fold_index]))
        train = tuple(
            sorted(i for j, bucket in enumerate(buckets) if j != fold_index for i in bucket)
        )
        if not test:
            continue
        yield Fold(index=fold_index, train_idx=train, test_idx=test)


@dataclass(frozen=True)
class FoldScore:
    index: int
    train_size: int
    test_size: int
    macro_f1: float
    accuracy: float


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _pairs(y_true: Sequence[str], y_pred: Sequence[str]):
    """Pair truth with prediction and refuse to silently truncate.

    `zip` without strict drops the tail when the two sequences differ in length,
    which would let a model's extra predictions disappear and inflate a score.
    One guard here covers every metric below.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true and y_pred differ in length: {len(y_true)} vs {len(y_pred)}"
        )
    return zip(y_true, y_pred, strict=True)


def per_class_report(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> list[dict[str, float | int | str]]:
    """Precision, recall, F1 and support per label, in the given order.

    `labels` defaults to the schema's six classes. Pass it explicitly when
    evaluating a different label set, otherwise every row falls outside the
    report and every score reads zero.

    Labels absent from both sequences are reported with zero support and zero
    scores rather than being dropped: a label that never appears in a fold is a
    finding, not an omission.
    """
    label_names = tuple(labels) if labels is not None else LABEL_NAMES
    pairs = list(_pairs(y_true, y_pred))
    report = []
    for name in label_names:
        tp = sum(1 for t, p in pairs if t == name and p == name)
        fp = sum(1 for t, p in pairs if t != name and p == name)
        fn = sum(1 for t, p in pairs if t == name and p != name)
        support = sum(1 for t in y_true if t == name)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        report.append(
            {
                "label": name,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    return report


def macro_f1(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] | None = None
) -> float:
    """Unweighted mean F1 across the labels that occur in truth or prediction.

    Macro rather than weighted: the classes are not equally frequent, and a model
    that predicts only the majority class scores well on weighted metrics while
    being useless for triage.

    Consequence worth knowing before quoting a number: a label with zero support
    scores zero, so even a perfect classifier on a sample missing three labels
    returns 0.5, not 1.0. That is a feature. It says the sample cannot support
    the claim.

    When `labels` is given, only those labels are averaged. `evaluate.py` passes
    the label set of the task being run, because averaging an emotion run over
    the six complaint classes reports zeros that mean nothing.
    """
    if labels is None:
        report = per_class_report(y_true, y_pred)
    else:
        report = per_class_report(y_true, y_pred, labels)
    return _safe_div(sum(entry["f1"] for entry in report), len(report))


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    pairs = list(_pairs(y_true, y_pred))
    return _safe_div(sum(1 for t, p in pairs if t == p), len(y_true))


def score_fold(
    fold: Fold,
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> FoldScore:
    return FoldScore(
        index=fold.index,
        train_size=fold.train_size,
        test_size=fold.test_size,
        macro_f1=macro_f1(y_true, y_pred, labels),
        accuracy=accuracy(y_true, y_pred),
    )


def confusion(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] | None = None
) -> list[list[int]]:
    """Rows are truth, columns are prediction, in the given label order."""
    names = tuple(labels) if labels is not None else LABEL_NAMES
    index = {name: i for i, name in enumerate(names)}
    matrix = [[0] * len(names) for _ in names]
    for truth, pred in _pairs(y_true, y_pred):
        if truth in index and pred in index:
            matrix[index[truth]][index[pred]] += 1
    return matrix


def format_report(folds: Sequence[FoldScore], per_class: Sequence[dict]) -> str:
    """A plain-text report. Plain text so it pastes into a PR without escaping."""
    lines = ["fold  train  test  macro_f1  accuracy"]
    for fold in folds:
        lines.append(
            f"{fold.index:>4}  {fold.train_size:>5}  {fold.test_size:>4}  "
            f"{fold.macro_f1:>8.3f}  {fold.accuracy:>8.3f}"
        )
    lines.append("")
    lines.append("label               precision  recall     f1  support")
    for entry in per_class:
        lines.append(
            f"{entry['label']:<18}  {entry['precision']:>9.3f}  {entry['recall']:>6.3f}  "
            f"{entry['f1']:>6.3f}  {entry['support']:>7}"
        )
    return "\n".join(lines)
