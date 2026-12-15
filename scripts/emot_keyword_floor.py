"""Score the keyword baseline against EmoT by adding emotion cues to it.

`KeywordBaseline` speaks the six complaint labels, not the five emotion labels.
To compare it honestly on EmoT it needs cues for anger, happy, sadness, fear and
love. Those are written here and passed in, not hard-coded into the shared
baseline, so the complaint run is unchanged.

Run it:  python scripts/emot_keyword_floor.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adu.baseline import KeywordBaseline  # noqa: E402
from adu.evalkit import macro_f1, per_class_report, stratified_folds  # noqa: E402

EMOT_CUES = {
    "anger": (
        "marah", "kesal", "dongkol", "sebel", "bete", "gemes", "jutek", "emosi",
        "bangsat", "anjing", "goblok", "tolol", "kontol", "babi", "gila",
    ),
    "happy": (
        "senang", "bahagia", "seneng", "happy", "gembira", "terima kasih",
        "makasih", "alhamdulillah", "haha", "wkwk", "selamat", "syukur",
    ),
    "sadness": (
        "sedih", "menangis", "nangis", "kecewa", "kesepian", "hancur", "patah hati",
        "rindu", "kangen", "kehilangan", "nipu", "tips",
    ),
    "fear": (
        "takut", "ngeri", "cemas", "khawatir", "was-was", "bahaya", "ancam",
        "panik", "seram", "horor", "mati",
    ),
    "love": (
        "cinta", "sayang", "rindu", "kangen", "tulus", "setia", "peluk", "cium",
        "hatiku", "manis", "cantik", "tampan",
    ),
}


def load(path: Path) -> list[tuple[str, str]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            rows.append((record["text"], record["label"]))
    return rows


def main() -> int:
    rows = load(ROOT / "data" / "emot.jsonl")
    texts = [text for text, _ in rows]
    labels = [label for _, label in rows]

    folds = list(stratified_folds(labels, n_folds=4))
    final_truth: list[str] = []
    final_pred: list[str] = []

    for fold in folds:
        train_texts = [texts[i] for i in fold.train_idx]
        train_labels = [labels[i] for i in fold.train_idx]
        test_texts = [texts[i] for i in fold.test_idx]
        test_labels = [labels[i] for i in fold.test_idx]

        model = KeywordBaseline(cues=EMOT_CUES).fit(train_texts, train_labels)
        final_truth = test_labels
        final_pred = model.predict(test_texts)

    classes = ("anger", "happy", "sadness", "fear", "love")
    score = macro_f1(final_truth, final_pred, classes)
    print(f"keyword baseline on EmoT, final fold: macro_f1={score:.3f}")
    for entry in per_class_report(final_truth, final_pred, classes):
        print(
            f"  {entry['label']:<8} precision={entry['precision']:.3f} "
            f"recall={entry['recall']:.3f} f1={entry['f1']:.3f} support={entry['support']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
