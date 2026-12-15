"""Tests for the TF-IDF + Naive Bayes classifier.

The properties that matter are the ones a leak would break: vocabulary and IDF
come from the training fold only, predictions never see labels, and a model
trained on one label set does not claim to know another.
"""

from __future__ import annotations

import unittest

from adu.model import TfidfNaiveBayes, tokenize


class TokenizeTests(unittest.TestCase):
    def test_lowercases_and_splits_punctuation(self) -> None:
        self.assertEqual(tokenize("Halo, Dunia!"), ["halo", "dunia"])

    def test_keeps_digits(self) -> None:
        self.assertEqual(tokenize("tahun 2018"), ["tahun", "2018"])

    def test_empty_text_gives_no_tokens(self) -> None:
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("   ... !!! "), [])


class FitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.texts = [
            "aku marah sekali sama dia",
            "kesal banget aku marah",
            "senang sekali hari ini",
            "bahagia rasanya senang",
            "sedih dan menangis",
            "menangis sedih sekali",
        ]
        self.labels = ["anger", "anger", "happy", "happy", "sadness", "sadness"]

    def test_rejects_mismatched_input(self) -> None:
        with self.assertRaises(ValueError):
            TfidfNaiveBayes().fit(["a", "b"], ["x"])
        with self.assertRaises(ValueError):
            TfidfNaiveBayes().fit([], [])

    def test_rejects_bad_hyperparameters(self) -> None:
        with self.assertRaises(ValueError):
            TfidfNaiveBayes(alpha=0)
        with self.assertRaises(ValueError):
            TfidfNaiveBayes(min_df=0)

    def test_vocabulary_is_built_from_training_text_only(self) -> None:
        model = TfidfNaiveBayes().fit(self.texts, self.labels)
        self.assertIn("marah", model.idf)
        self.assertNotIn("token-yang-tidak-ada", model.idf)

    def test_idf_decreases_as_a_term_spreads(self) -> None:
        model = TfidfNaiveBayes().fit(["marah", "marah", "marah senang"], ["a", "a", "b"])
        # "marah" appears in every document, "senang" in one, so "marah" has the
        # lower IDF. An inverted ordering would mean the formula is wrong.
        self.assertLess(model.idf["marah"], model.idf["senang"])

    def test_classes_are_sorted_and_complete(self) -> None:
        model = TfidfNaiveBayes().fit(self.texts, self.labels)
        self.assertEqual(model.classes_, ["anger", "happy", "sadness"])

    def test_min_df_drops_rare_terms(self) -> None:
        model = TfidfNaiveBayes(min_df=2).fit(self.texts, self.labels)
        # "kesal" appears in one document, "sekali" in four. With min_df=2 the
        # first is dropped and the second kept.
        self.assertNotIn("kesal", model.idf)
        self.assertIn("sekali", model.idf)


class PredictTests(unittest.TestCase):
    def setUp(self) -> None:
        texts = [
            "aku marah sekali sama dia",
            "kesal banget aku marah sama dia",
            "senang sekali hari ini bahagia",
            "bahagia rasanya senang sekali",
            "sedih dan menangis hari ini",
            "menangis sedih sekali rasanya",
        ]
        labels = ["anger", "anger", "happy", "happy", "sadness", "sadness"]
        self.model = TfidfNaiveBayes().fit(texts, labels)

    def test_predicts_the_obvious_class(self) -> None:
        predictions = self.model.predict(
            ["marah banget aku", "senang bahagia", "sedih menangis"]
        )
        self.assertEqual(predictions, ["anger", "happy", "sadness"])

    def test_unseen_words_fall_back_to_the_prior(self) -> None:
        # No token is in the vocabulary, so the prediction must be one of the
        # known classes and must not crash on an empty vector.
        prediction = self.model.predict(["zzzz qqqq"])[0]
        self.assertIn(prediction, self.model.classes_)

    def test_predict_before_fit_raises(self) -> None:
        with self.assertRaises(ValueError):
            TfidfNaiveBayes().predict(["apa saja"])

    def test_proba_sums_to_one_and_agrees_with_predict(self) -> None:
        text = "aku benar benar marah"
        probabilities = self.model.predict_proba([text])[0]
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=6)
        top = max(probabilities, key=probabilities.get)
        self.assertEqual(top, self.model.predict([text])[0])

    def test_deterministic(self) -> None:
        texts = ["marah sekali", "sedih menangis"]
        first = self.model.predict(texts)
        second = self.model.predict(texts)
        self.assertEqual(first, second)


class LeakTests(unittest.TestCase):
    def test_test_labels_do_not_change_predictions(self) -> None:
        # A model fitted on the same texts with different labels must give the
        # same prediction for a text that contains no changing information, or
        # something in `predict` is reading labels it should not.
        texts = ["marah sekali", "senang sekali"]
        model_a = TfidfNaiveBayes().fit(texts, ["anger", "happy"])
        model_b = TfidfNaiveBayes().fit(texts, ["anger", "sadness"])
        self.assertEqual(model_a.predict(["marah sekali"]), ["anger"])
        self.assertEqual(model_b.predict(["marah sekali"]), ["anger"])


class PriorTests(unittest.TestCase):
    def test_uniform_prior_is_equal_across_classes(self) -> None:
        # The claim is about the prior, not about the final prediction: with
        # identical text the likelihood still differs per class, so asserting a
        # prediction here would test Naive Bayes, not the prior.
        texts = ["marah"] * 10 + ["takut"]
        labels = ["a"] * 10 + ["b"]
        model = TfidfNaiveBayes(prior="uniform").fit(texts, labels)
        self.assertAlmostEqual(model._prior["a"], model._prior["b"], places=9)

    def test_empirical_prior_orders_by_frequency(self) -> None:
        texts = ["marah"] * 10 + ["takut"]
        labels = ["a"] * 10 + ["b"]
        model = TfidfNaiveBayes(prior="empirical").fit(texts, labels)
        self.assertGreater(model._prior["a"], model._prior["b"])

    def test_uniform_prior_still_follows_a_strong_text_signal(self) -> None:
        # A uniform prior must not override clear evidence.
        texts = ["marah sekali"] * 10 + ["takut sekali"] * 1
        labels = ["a"] * 10 + ["b"]
        model = TfidfNaiveBayes(prior="uniform").fit(texts, labels)
        self.assertEqual(model.predict(["takut sekali"]), ["b"])

    def test_invalid_prior_raises(self) -> None:
        with self.assertRaises(ValueError):
            TfidfNaiveBayes(prior="balanced")

    def test_proba_sums_to_one(self) -> None:
        texts = ["marah sekali"] * 5 + ["takut"] * 5 + ["sedih"] * 5
        labels = ["a"] * 5 + ["b"] * 5 + ["c"] * 5
        model = TfidfNaiveBayes().fit(texts, labels)
        probabilities = model.predict_proba(["takut sekali"])[0]
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=6)


class NgramTests(unittest.TestCase):
    def test_bigram_mode_adds_pairs(self) -> None:
        tokens = tokenize("rasa takut sekali", ngram=2)
        self.assertIn("rasa takut", tokens)
        self.assertIn("takut sekali", tokens)
        self.assertEqual(len(tokens), 3 + 2)

    def test_invalid_ngram_raises(self) -> None:
        with self.assertRaises(ValueError):
            TfidfNaiveBayes(ngram=3)

    def test_bigram_mode_predicts(self) -> None:
        texts = ["rasa takut sekali", "aku marah banget", "sedih menangis"]
        labels = ["fear", "anger", "sadness"]
        model = TfidfNaiveBayes(ngram=2).fit(texts, labels)
        self.assertEqual(model.predict(["rasa takut sekali"]), ["fear"])


if __name__ == "__main__":
    unittest.main()
