"""Tests for the IndoNLU ingester.

The ingester refuses labels outside the task's own vocabulary. That matters
because remapping a source label onto our six complaint classes would invent a
claim the source never made.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.ingest_indonlu import EMOT_LABELS, read_emot, read_smsa


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


class EmotIngestTests(unittest.TestCase):
    def test_reads_header_and_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write(
                Path(tmp) / "emot.csv",
                "label,tweet\nhappy,senang sekali hari ini\nanger,kesal banget sama dia\n",
            )
            rows = read_emot(path)
            self.assertEqual(rows[0], ("happy", "senang sekali hari ini"))
            self.assertEqual(rows[1], ("anger", "kesal banget sama dia"))

    def test_rejects_a_label_outside_the_task_vocabulary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write(
                Path(tmp) / "emot.csv",
                "label,tweet\nhappy,ok\nfraud,ini bukan label emosi\n",
            )
            with self.assertRaises(SystemExit):
                read_emot(path)

    def test_rejects_an_unexpected_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write(Path(tmp) / "emot.csv", "text,label\nhalo,good\n")
            with self.assertRaises(SystemExit):
                read_emot(path)

    def test_all_five_labels_are_declared(self) -> None:
        self.assertEqual(set(EMOT_LABELS), {"anger", "happy", "sadness", "fear", "love"})


class SmsaIngestTests(unittest.TestCase):
    def test_reads_headerless_tsv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write(
                Path(tmp) / "smsa.tsv",
                "barang bagus\tpositive\ntidak sesuai deskripsi\tnegative\nbiasa saja\tneutral\n",
            )
            rows = read_smsa(path)
            self.assertEqual(rows[0], ("positive", "barang bagus"))
            self.assertEqual(rows[1], ("negative", "tidak sesuai deskripsi"))

    def test_rejects_unknown_smsa_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write(Path(tmp) / "smsa.tsv", "halo\tcurhat\n")
            with self.assertRaises(SystemExit):
                read_smsa(path)


if __name__ == "__main__":
    unittest.main()
