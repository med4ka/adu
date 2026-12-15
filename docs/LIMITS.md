# Limits of this model

Measured 2026-12-15 on `data/emot.jsonl`, four stratified folds. Every number
below came from a command in this repository, not from intuition.

Short version: the ceiling is mostly **data and task**, not the algorithm. The
algorithm contributes two specific blind spots, and one of them matters for
triage more than the others.

## 1. It is still data-limited

Learning curve on the final fold, same test rows, only the training slice grows:

| Training rows | macro F1 |
| --- | --- |
| 660 | 0.535 |
| 1,321 | 0.569 |
| 1,982 | 0.583 |
| 2,643 | 0.635 |

The curve is still climbing at the end. That means more labelled EmoT would buy
accuracy without touching the model. EmoT train has 3,521 rows; the validation
and test splits (440 each) are unused so far and could be folded in for a final
run, but they cannot lift the ceiling by much.

**Fix:** more data in the same domain. Not more hyperparameters.

## 2. Two points on the fold noise are meaningless

Bootstrap over the final fold, 400 resamples:

```
point estimate 0.635
90% interval   [0.607, 0.660]
standard dev    0.016
```

Anything below roughly 0.03 macro F1 is indistinguishable from fold luck. This
matters because several "improvements" measured during development fell inside
that band, and one of them (stopword removal, 0.613 to 0.615) was rejected on
exactly this basis.

**Fix:** quote intervals, not bare points. A 0.62 from a 878-row fold is not
better than a 0.61 from the same fold.

## 3. It cannot read negation

| Input | Prediction |
| --- | --- |
| `aku takut` | fear 0.78 |
| `aku tidak takut` | fear 0.57 |
| `aku tidak marah sama kamu` | love 0.33, anger 0.33 |

Bag of words: `tidak` is just another token. Removing a fear cue cannot happen
because the cue is still present.

For triage this is the worst blind spot on the list. "Saya tidak takut" and
"saya takut" carry opposite urgency and the model reads them the same way.

**Fix:** negation scope handling, or any model that reads order (bigrams,
char n-grams, a small transformer). Bigrams were tested and cost 0.11 macro F1
(0.613 to 0.506), so the cheap version does not pay here.

## 4. Short sentences fail, and it is not about length

This corrects an earlier claim in the README. Accuracy by input length on the
final fold:

| Words | n | accuracy |
| --- | --- | --- |
| 0-20 | 129 | **0.729** |
| 20-40 | 616 | 0.617 |
| 40-80 | 132 | 0.652 |

Short *EmoT* tweets are classified best, because a two-word tweet like
`pusing guweh` or `cium dulu sayang` is almost entirely a cue word.

What fails is a short sentence whose words are individually common in another
class:

| Input | Prediction | Expected |
| --- | --- | --- |
| `aku marah sama kamu` | love 0.40 | anger |
| `kamu apa kabar sayang` | love | sadness |

`aku` and `kamu` are frequent in love tweets, so three love-ish words outvote
one anger word. The independence assumption fails exactly where context should
override a common word.

**Fix:** this is a model-class problem, not a data-volume one. Term weighting by
class-specificity, or any sequence model.

## 5. Out-of-domain text degrades badly

Vocabulary of the trained model is 16,389 terms. Token coverage:

| Text | Out-of-vocabulary |
| --- | --- |
| EmoT (training domain) | 0.0% |
| complaint sample (other domain) | **12.5%** |

One in eight tokens in complaint-style text is unknown to the model. It still
predicts, because NB tolerates unknown words, but the prediction rests on the
remaining seven-eighths.

**Fix:** train on complaint text. This is the V2 blocker recorded in
`DATASET.md`, not something a better algorithm solves.

## 6. Sadness has no lexical signature

Top-weighted terms per class in the trained model:

| Class | Top terms |
| --- | --- |
| fear | `takut` |
| love | `sayang`, `cinta` |
| anger | `marah` |
| sadness | `yang`, `di`, `yg`, `dan`, `aku` |

Sadness is expressed diffusely in this corpus. Over four folds it is misread as
anger 179 times and as love 56 times. Six fixes were measured and none helped;
the table is in the README.

**Fix:** character n-grams to catch morphological variation, or a small model
that reads phrase structure. Or accept 0.51 F1 for sadness and say so.

## 7. Probabilities are not calibrated

`predict_proba` is a softmax over Naive Bayes joint log scores. NB scores are
known to be overconfident, and the softmax does not correct that. A reported
"50%" is an ordering, not a frequency.

**Fix:** isotonic or Platt calibration on a held-out split, then report the
reliability curve. Cheap to add, not yet done.

## 8. Single-label, but complaints are not

EmoT assigns one emotion per tweet. A real complaint can be anger and sadness at
once. Nothing here supports multi-label output, and the confusion pattern
(sadness into anger, 179 cases) is partly that: rows that belong to both.

**Fix:** multi-label framing, which needs multi-label data.

## What is not the problem

- **Not the algorithm choice, mostly.** Naive Bayes vs a linear model usually
  differs by a couple of points on text this size. The measured gaps above are
  larger than that difference.
- **Not missing dependencies.** A scikit-learn pipeline would have produced the
  same 0.6 on the same 3,521 rows.
- **Not the fold strategy.** Stratified folds are the honest option for data
  with no timestamps, and the bootstrap says the folds agree.

## Order to work in

1. **Negation handling.** Biggest urgency error, and it has a clear fix.
2. **Class-specific term weighting.** Targets failure 4 without new data.
3. **Calibration.** Makes the confidence number usable in a UI.
4. **More labelled data in-domain.** Raises everything, needs the V2 dataset.
5. Character n-grams, then a small sequence model, only after the above.
