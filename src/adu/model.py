"""A text classifier small enough to read in one sitting.

TF-IDF with sublinear term frequency, then multinomial Naive Bayes. Standard
library only, so the repo keeps its promise that a fresh machine can run the
whole pipeline without installing anything.

Why Naive Bayes rather than a linear SVM: the difference on short informal text
is usually a couple of points, and this one trains in a single pass with no
solver, no convergence parameter, and no dependency. It is a floor a real model
has to beat, in the same spirit as the keyword baseline.

Vocabulary, IDF and class counts are all built from the training fold passed to
`fit`. Nothing here may look at the labels of a fold it is being scored on.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence

TOKEN = re.compile(r"[a-z]+|[0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens. Punctuation and markup become separators.

    Kept deliberately dumb: no stemming and no slang dictionary. EmoT is
    colloquial, and a stemming step tuned on formal text would quietly hurt it.
    """
    return TOKEN.findall(text.lower())


class TfidfNaiveBayes:
    """Multinomial NB over L2-normalised TF-IDF weights.

    `min_df` drops terms that appear in fewer than this many training documents.
    One is the default because the corpus is small; raising it on EmoT mostly
    discards spelling variants that carry signal.
    """

    def __init__(self, alpha: float = 0.5, min_df: int = 1) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if min_df < 1:
            raise ValueError("min_df must be at least 1")
        self.alpha = alpha
        self.min_df = min_df
        self.idf: dict[str, float] = {}
        self.classes_: list[str] = []
        self._prior: dict[str, float] = {}
        self._weight_sum: dict[str, dict[str, float]] = {}
        self._total: dict[str, float] = {}
        self._vocab_size = 0

    # -- fitting ---------------------------------------------------------

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> TfidfNaiveBayes:
        if len(texts) != len(labels):
            raise ValueError("texts and labels differ in length")
        if not texts:
            raise ValueError("cannot fit on an empty training set")

        docs = [tokenize(text) for text in texts]
        df: dict[str, int] = {}
        for tokens in docs:
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1

        total_docs = len(docs)
        self.idf = {
            term: math.log((1 + total_docs) / (1 + count)) + 1.0
            for term, count in df.items()
            if count >= self.min_df
        }
        self._vocab_size = len(self.idf)

        counts: dict[str, int] = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        self.classes_ = sorted(counts)
        self._prior = {
            label: math.log(count / total_docs) for label, count in counts.items()
        }

        self._weight_sum = {label: {} for label in self.classes_}
        self._total = {label: 0.0 for label in self.classes_}

        for tokens, label in zip(docs, labels, strict=True):
            for term, weight in self._vectorise(tokens).items():
                bucket = self._weight_sum[label]
                bucket[term] = bucket.get(term, 0.0) + weight
                self._total[label] += weight

        return self

    # -- inference -------------------------------------------------------

    def _vectorise(self, tokens: Iterable[str]) -> dict[str, float]:
        """Sublinear TF times IDF, then L2 normalised."""
        tf: dict[str, int] = {}
        for term in tokens:
            if term in self.idf:
                tf[term] = tf.get(term, 0) + 1

        weighted = {
            term: (1.0 + math.log(count)) * self.idf[term] for term, count in tf.items()
        }
        norm = math.sqrt(sum(value * value for value in weighted.values()))
        if norm == 0.0:
            return {}
        return {term: value / norm for term, value in weighted.items()}

    def predict(self, texts: Iterable[str]) -> list[str]:
        if not self.classes_:
            raise ValueError("call fit before predict")
        return [self._predict_one(text) for text in texts]

    def _predict_one(self, text: str) -> str:
        weights = self._vectorise(tokenize(text))
        best_label = self.classes_[0]
        best_score = float("-inf")

        for label in self.classes_:
            bucket = self._weight_sum[label]
            denominator = self._total[label] + self.alpha * self._vocab_size
            score = self._prior[label]
            for term, weight in weights.items():
                score += weight * math.log((bucket.get(term, 0.0) + self.alpha) / denominator)
            if score > best_score:
                best_score = score
                best_label = label
        return best_label

    def predict_proba(self, texts: Iterable[str]) -> list[dict[str, float]]:
        """Softmax over the joint log scores. Approximate, and labelled as such."""
        rows = []
        for text in texts:
            weights = self._vectorise(tokenize(text))
            scores = {}
            for label in self.classes_:
                bucket = self._weight_sum[label]
                denominator = self._total[label] + self.alpha * self._vocab_size
                score = self._prior[label]
                for term, weight in weights.items():
                    score += weight * math.log(
                        (bucket.get(term, 0.0) + self.alpha) / denominator
                    )
                scores[label] = score
            top = max(scores.values())
            exponentials = {label: math.exp(value - top) for label, value in scores.items()}
            total = sum(exponentials.values())
            rows.append({label: value / total for label, value in exponentials.items()})
        return rows
