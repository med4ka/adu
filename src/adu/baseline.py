"""A baseline that must be beaten before any model is shipped.

A model that cannot beat a keyword lookup on held-out data has not learned
anything the operator could not write by hand, and shipping it makes the
repository less useful than its own README.

Standard library only, so the floor is always runnable. The classifier is not
tuned, and that is the point.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from adu.schema import LABEL_INDEX, LABEL_NAMES

# Cues written from the vocabulary an annotator would recognise. Overlap across
# labels is resolved by count; ties and zero-hit rows fall back to `other`,
# which is what a careful human reviewer would do with the same information.
CUES: dict[str, tuple[str, ...]] = {
    "fraud": (
        "penipuan", "tipu", "scam", "transfer", "belum dikirim", "uang kembali",
        "refund", "investasi bodong", "pinjol", "otp",
    ),
    "harassment": (
        "ancam", "ancaman", "bully", "hina", "caci", "pelecehan", "doxing", "teror",
    ),
    "illegal_content": (
        "judi", "slot", "togel", "narkoba", "sabu", "pornografi", "bajakan",
        "ilegal", "obat keras", "tanpa izin",
    ),
    "impersonation": (
        "akun palsu", "palsu", "mengaku", "mengatasnamakan", "tiruan", "kedok",
    ),
    "service_failure": (
        "error", "gagal", "down", "tidak bisa", "lambat", "server", "aplikasi",
        "saldo", "tagihan", "gangguan",
    ),
}


class KeywordBaseline:
    """Counts label cues; the strongest count wins.

    Presents `fit`, `predict`, `predict_proba` and `classes_` so it can be
    swapped for a scikit-learn estimator without touching the evaluator.
    """

    def __init__(self, cues: dict[str, tuple[str, ...]] | None = None) -> None:
        self.cues = CUES if cues is None else cues

    @property
    def classes_(self) -> list[str]:
        return list(LABEL_NAMES)

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> KeywordBaseline:
        return self

    def predict(self, texts: Iterable[str]) -> list[str]:
        return [self._predict_one(text) for text in texts]

    def predict_proba(self, texts: Iterable[str]) -> list[list[float]]:
        # One-hot over the winning label keeps the array shape callers expect,
        # without implying a confidence this baseline does not have.
        rows = []
        for text in texts:
            row = [0.0] * len(LABEL_NAMES)
            row[LABEL_INDEX[self._predict_one(text)]] = 1.0
            rows.append(row)
        return rows

    def _predict_one(self, text: str) -> str:
        norm = " ".join(str(text).lower().split())
        best_label = "other"
        best_score = 0
        for label, cues in self.cues.items():
            score = sum(norm.count(cue) for cue in cues)
            if score > best_score:
                best_score = score
                best_label = label
        return best_label
