"""Tests for the label space and the keyword baseline."""

from __future__ import annotations

import unittest

from adu.baseline import KeywordBaseline
from adu.schema import LABEL_NAMES, label_definition, label_from_id


class SchemaTests(unittest.TestCase):
    def test_six_labels_in_stable_order(self) -> None:
        self.assertEqual(len(LABEL_NAMES), 6)
        self.assertEqual(LABEL_NAMES[0], "fraud")
        self.assertEqual(LABEL_NAMES[-1], "other")

    def test_labels_unique_and_defined(self) -> None:
        self.assertEqual(len(set(LABEL_NAMES)), len(LABEL_NAMES))
        for name in LABEL_NAMES:
            self.assertTrue(label_definition(name).strip(), name)

    def test_indonesian_names_map_to_code_names(self) -> None:
        self.assertEqual(label_from_id("penipuan"), "fraud")
        self.assertEqual(label_from_id("  Gangguan_Layanan "), "service_failure")

    def test_unknown_label_raises(self) -> None:
        with self.assertRaisesRegex(KeyError, "unknown label"):
            label_from_id("pencurian")


class BaselineTests(unittest.TestCase):
    def test_uses_the_strongest_cue(self) -> None:
        model = KeywordBaseline()
        preds = model.predict(
            [
                "saya kena penipuan, uang transfer tidak dikirim",
                "akun ini mengatasnamakan bank resmi, akun palsu",
                "aplikasi error dan tidak bisa login sejak pagi",
            ]
        )
        self.assertEqual(preds, ["fraud", "impersonation", "service_failure"])

    def test_falls_back_to_other(self) -> None:
        self.assertEqual(KeywordBaseline().predict(["jam operasional kantor cabang?"]), ["other"])

    def test_exposes_sklearn_shaped_surface(self) -> None:
        model = KeywordBaseline().fit(["x"], ["other"])
        self.assertEqual(model.classes_, list(LABEL_NAMES))
        probabilities = model.predict_proba(["judi slot online"])
        self.assertEqual(len(probabilities), 1)
        self.assertEqual(len(probabilities[0]), 6)
        self.assertAlmostEqual(sum(probabilities[0]), 1.0)

    def test_deterministic(self) -> None:
        model = KeywordBaseline()
        text = "ada ancaman dan teror lewat pesan"
        self.assertEqual(model.predict([text]), model.predict([text]))


if __name__ == "__main__":
    unittest.main()
