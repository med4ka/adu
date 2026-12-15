"""Tests for saving, loading and classifying.

A saved model is the artifact other people will download, so the properties that
matter are that loading it cannot execute code, that a reloaded model predicts
exactly what the original did, and that a missing file fails loudly instead of
quietly producing an empty model.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adu.model import TfidfNaiveBayes

ROOT = Path(__file__).resolve().parents[1]
TEXTS = [
    "aku marah sekali sama dia",
    "kesal banget aku marah",
    "senang sekali hari ini",
    "bahagia rasanya senang",
    "sedih dan menangis",
    "menangis sedih sekali",
]
LABELS = ["anger", "anger", "happy", "happy", "sadness", "sadness"]


def fitted() -> TfidfNaiveBayes:
    return TfidfNaiveBayes().fit(TEXTS, LABELS)


class PersistenceTests(unittest.TestCase):
    def test_round_trip_predicts_identically(self) -> None:
        model = fitted()
        samples = ["marah banget", "senang bahagia", "sedih menangis"]
        expected = model.predict(samples)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model.save(path)
            reloaded = TfidfNaiveBayes.load(path)

        self.assertEqual(reloaded.predict(samples), expected)

    def test_saved_file_is_json_and_contains_no_pickle(self) -> None:
        # A model file someone downloads must not be able to run code on load.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            fitted().save(path)
            raw = path.read_text(encoding="utf-8")
            payload = json.loads(raw)
        self.assertIsInstance(payload, dict)
        self.assertEqual(payload["version"], 1)
        self.assertNotIn("_pickle", raw)

    def test_save_before_fit_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                TfidfNaiveBayes().save(Path(tmp) / "model.json")

    def test_unknown_version_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            path.write_text(json.dumps({"version": 99}), encoding="utf-8")
            with self.assertRaises(ValueError):
                TfidfNaiveBayes.load(path)

    def test_tokenizer_setting_survives_the_round_trip(self) -> None:
        model = TfidfNaiveBayes(ngram=2).fit(TEXTS, LABELS)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model.save(path)
            reloaded = TfidfNaiveBayes.load(path)
        self.assertEqual(reloaded.ngram, 2)
        self.assertEqual(reloaded.predict(["marah sekali"]), model.predict(["marah sekali"]))


class PredictCliTests(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "predict.py"), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    def test_missing_model_exits_two(self) -> None:
        result = self.run_cli("--model", "does-not-exist.json", "halo")
        self.assertEqual(result.returncode, 2)
        self.assertIn("model not found", result.stderr)

    def test_predicts_from_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            fitted().save(path)
            result = self.run_cli("--model", str(path), "aku marah sekali")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("anger", result.stdout)

    def test_json_output_is_parseable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            fitted().save(path)
            result = self.run_cli("--model", str(path), "--json", "sedih menangis")
        payload = json.loads(result.stdout.strip())
        self.assertEqual(payload["label"], "sadness")
        self.assertGreater(payload["confidence"], 0.0)
        self.assertEqual(len(payload["alternatives"]), 2)


if __name__ == "__main__":
    unittest.main()
