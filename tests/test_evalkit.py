"""Tests for the evaluation harness.

They exist to protect one invariant: no fold may test on a row whose index is
lower than any row it trained on. Everything else may change; that may not.
"""

from __future__ import annotations

import unittest

from adu.evalkit import (
    accuracy,
    confusion,
    format_report,
    macro_f1,
    per_class_report,
    score_fold,
    stratified_folds,
    time_folds,
)


class FoldInvariantTests(unittest.TestCase):
    def test_never_trains_on_the_future(self) -> None:
        for fold in time_folds(n_samples=120, n_folds=4, min_train=20):
            self.assertLess(
                max(fold.train_idx),
                min(fold.test_idx),
                f"fold {fold.index} trained on a row at or after its first test row",
            )

    def test_contiguous_and_covers_each_row_once(self) -> None:
        folds = list(time_folds(n_samples=100, n_folds=4, min_train=20))
        tested = [i for fold in folds for i in fold.test_idx]
        self.assertEqual(tested, sorted(tested), "test blocks must run in order")
        self.assertEqual(tested, list(range(20, 100)))

    def test_last_fold_absorbs_the_remainder(self) -> None:
        folds = list(time_folds(n_samples=101, n_folds=4, min_train=20))
        self.assertEqual(folds[-1].test_idx[-1], 100)

    def test_training_window_expands(self) -> None:
        sizes = [fold.train_size for fold in time_folds(n_samples=80, n_folds=3, min_train=20)]
        self.assertEqual(sizes, sorted(sizes))
        self.assertLess(sizes[0], sizes[-1])

    def test_too_few_rows_raises_instead_of_yielding_empty(self) -> None:
        with self.assertRaisesRegex(ValueError, "need at least"):
            list(time_folds(n_samples=21, n_folds=4, min_train=20))

    def test_block_size_is_never_zero_when_row_count_passes(self) -> None:
        # n_samples >= min_train + n_folds makes block >= 1 arithmetically, so
        # the smallest acceptable input must still yield one test row per fold.
        folds = list(time_folds(n_samples=25, n_folds=5, min_train=20))
        self.assertTrue(all(fold.test_size >= 1 for fold in folds))


class MetricTests(unittest.TestCase):
    def test_perfect_predictions_match_support(self) -> None:
        truth = ["fraud", "harassment", "other", "fraud"]
        self.assertEqual(accuracy(truth, truth), 1.0)
        # Macro F1 averages over all six labels, and three of them never appear
        # in this sample. A perfect classifier on a sparse sample is therefore
        # 3/6 = 0.5, not 1.0. Confusing the two is how leaked results happen.
        self.assertAlmostEqual(macro_f1(truth, truth), 0.5)

    def test_macro_f1_punishes_ignoring_a_rare_class(self) -> None:
        # One `impersonation` out of four. Predicting everything as `other`
        # scores 0.75 accuracy but a low macro F1, which is the point.
        truth = ["other", "other", "other", "impersonation"]
        pred = ["other"] * 4
        self.assertAlmostEqual(accuracy(truth, pred), 0.75)
        self.assertLess(macro_f1(truth, pred), 0.5)

    def test_report_keeps_unseen_labels(self) -> None:
        report = per_class_report(["fraud"], ["fraud"])
        self.assertEqual(len(report), 6, "all six labels reported even at zero support")
        unseen = next(entry for entry in report if entry["label"] == "harassment")
        self.assertEqual(unseen["support"], 0)
        self.assertEqual(unseen["f1"], 0.0)

    def test_confusion_orientation(self) -> None:
        labels = [entry["label"] for entry in per_class_report(["fraud"], ["fraud"])]
        matrix = confusion(["fraud", "other"], ["other", "other"])
        self.assertEqual(
            matrix[labels.index("fraud")][labels.index("other")],
            1,
            "rows are truth, columns are prediction",
        )

    def test_score_fold_reports_sizes(self) -> None:
        fold = next(iter(time_folds(n_samples=60, n_folds=2, min_train=20)))
        scored = score_fold(fold, ["other"] * fold.test_size, ["other"] * fold.test_size)
        self.assertEqual(scored.train_size, 20)
        self.assertEqual(scored.test_size, 20)
        self.assertGreaterEqual(scored.macro_f1, 0.0)

    def test_accuracy_rejects_mismatched_lengths(self) -> None:
        with self.assertRaisesRegex(ValueError, "differ in length"):
            accuracy(["fraud"], ["fraud", "other"])

    def test_every_metric_rejects_mismatched_lengths(self) -> None:
        # zip() without strict would drop the tail and quietly score a
        # truncated prediction list.
        for metric in (accuracy, macro_f1, confusion, per_class_report):
            with self.subTest(metric=metric.__name__):
                with self.assertRaisesRegex(ValueError, "differ in length"):
                    metric(["fraud", "other"], ["fraud"])

    def test_format_report_renders_both_tables(self) -> None:
        fold = next(iter(time_folds(n_samples=40, n_folds=2, min_train=20)))
        text = format_report(
            [score_fold(fold, ["other"], ["other"])],
            per_class_report(["other"], ["other"]),
        )
        self.assertIn("macro_f1", text)
        self.assertIn("precision", text)
        self.assertIn("service_failure", text)


class ForeignLabelSetTests(unittest.TestCase):
    """The evaluator must not report zeros because it looked for the wrong labels."""

    def test_explicit_labels_are_scored(self) -> None:
        truth = ["anger", "happy", "anger", "fear"]
        report = per_class_report(truth, truth, ["anger", "happy", "fear", "sadness", "love"])
        self.assertEqual([entry["label"] for entry in report][:3], ["anger", "happy", "fear"])
        self.assertAlmostEqual(macro_f1(truth, truth, ["anger", "happy", "fear"]), 1.0)

    def test_default_labels_ignore_foreign_rows(self) -> None:
        # Guards the bug that produced a 0.000 report: the six complaint classes
        # do not match emotion labels, so everything fell outside the report.
        report = per_class_report(["anger"], ["anger"])
        self.assertEqual(report[0]["support"], 0)


class StratifiedFoldTests(unittest.TestCase):
    def test_every_label_appears_in_every_fold_when_large_enough(self) -> None:
        labels = ["a"] * 40 + ["b"] * 40 + ["c"] * 40
        for fold in stratified_folds(labels, n_folds=4):
            seen = {labels[i] for i in fold.test_idx}
            self.assertEqual(seen, {"a", "b", "c"}, f"fold {fold.index} lost a label")

    def test_train_and_test_never_overlap(self) -> None:
        labels = ["a"] * 20 + ["b"] * 20
        for fold in stratified_folds(labels, n_folds=4):
            self.assertFalse(set(fold.train_idx) & set(fold.test_idx))

    def test_folds_cover_every_row_exactly_once(self) -> None:
        labels = ["a"] * 12 + ["b"] * 12
        covered = [i for fold in stratified_folds(labels, n_folds=3) for i in fold.test_idx]
        self.assertEqual(sorted(covered), list(range(len(labels))))

    def test_deterministic_for_a_seed(self) -> None:
        labels = ["a", "b"] * 20
        first = [f.test_idx for f in stratified_folds(labels, n_folds=4, seed=3)]
        second = [f.test_idx for f in stratified_folds(labels, n_folds=4, seed=3)]
        self.assertEqual(first, second)

    def test_rejects_impossible_input(self) -> None:
        with self.assertRaises(ValueError):
            list(stratified_folds(["a"], n_folds=2))
        with self.assertRaises(ValueError):
            list(stratified_folds(["a", "b"], n_folds=1))


if __name__ == "__main__":
    unittest.main()
