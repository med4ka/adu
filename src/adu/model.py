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

import json
import math
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

TOKEN = re.compile(r"[a-z]+|[0-9]+")


def tokenize(text: str, ngram: int = 1) -> list[str]:
    """Lowercase word tokens, optionally plus adjacent word pairs.

    Kept deliberately dumb: no stemming and no slang dictionary. EmoT is
    colloquial, and a stemming step tuned on formal text would quietly hurt it.
    """
    words = TOKEN.findall(text.lower())
    if ngram == 1:
        return words
    return words + [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]


class TfidfNaiveBayes:
    """Multinomial NB over L2-normalised TF-IDF weights.

    `min_df` drops terms that appear in fewer than this many training documents.
    One is the default because the corpus is small; raising it on EmoT mostly
    discards spelling variants that carry signal.

    `prior="uniform"` treats all classes as equally likely before seeing the
    text. That is the default because it measured best on EmoT: mean macro F1
    0.613 across four folds against 0.545 for empirical frequencies and 0.596
    for fully balanced 1/count. The class counts there differ by under a factor
    of two, so they were mostly noise, and a model weighted by them leaned
    toward anger on every ambiguous row. `prior="empirical"` restores the
    textbook multinomial prior.

    `ngram=2` adds bigrams. Measured on EmoT it lowers macro F1 to 0.506, so the
    default is unigrams and the switch stays for anyone re-checking that on
    other data.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        min_df: int = 1,
        prior: str = "uniform",
        ngram: int = 1,
    ) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if min_df < 1:
            raise ValueError("min_df must be at least 1")
        if prior not in ("uniform", "empirical"):
            raise ValueError('prior must be "uniform" or "empirical"')
        if ngram not in (1, 2):
            raise ValueError("ngram must be 1 or 2")
        self.alpha = alpha
        self.min_df = min_df
        self.prior = prior
        self.ngram = ngram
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

        docs = [tokenize(text, self.ngram) for text in texts]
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
        if self.prior == "uniform":
            # No class is favoured before the text is read. Measured best on
            # EmoT; the docstring records the comparison.
            self._prior = {label: -math.log(len(self.classes_)) for label in self.classes_}
        else:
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
        weights = self._vectorise(tokenize(text, self.ngram))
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
            weights = self._vectorise(tokenize(text, self.ngram))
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

    # -- persistence -----------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Write the fitted state as JSON.

        JSON rather than pickle: a model file someone else downloads should not
        be able to execute code when they load it. Everything here is numbers
        and strings, and `ngram` records the tokenizer setting so a reloaded
        model tokenises exactly as it was trained.
        """
        if not self.classes_:
            raise ValueError("fit before save")
        state = {
            "version": 1,
            "alpha": self.alpha,
            "ngram": self.ngram,
            "prior_mode": self.prior,
            "classes": self.classes_,
            "idf": self.idf,
            "prior": self._prior,
            "weight_sum": self._weight_sum,
            "total": self._total,
            "vocab_size": self._vocab_size,
        }
        Path(path).write_text(json.dumps(state), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> TfidfNaiveBayes:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        if state.get("version") != 1:
            raise ValueError(f"unsupported model version: {state.get('version')!r}")
        model = cls(alpha=state["alpha"], prior=state["prior_mode"], ngram=state["ngram"])
        model.classes_ = state["classes"]
        model.idf = state["idf"]
        model._prior = state["prior"]
        model._weight_sum = state["weight_sum"]
        model._total = state["total"]
        model._vocab_size = state["vocab_size"]
        return model
