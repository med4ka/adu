# adu

Emotion triage for Indonesian text, starting from a five-class model over the
IndoNLU EmoT corpus. The model answers one question: which emotional state does
this message carry, and therefore how urgent is it?

Status: evaluator, baselines and first model work on real EmoT data
(macro F1 0.635 against a 0.080 majority floor). The six-class complaint
taxonomy is a V2 goal blocked on a dataset that does not exist yet.

## The two label sets

**V1, shipping now: emotion, five classes** (IndoNLU EmoT)

| Label | Count in EmoT train |
| --- | --- |
| anger | 881 |
| happy | 814 |
| sadness | 798 |
| fear | 519 |
| love | 509 |

**V2, blocked on data: complaint triage, six classes**

| Label | Indonesian | Covers |
| --- | --- | --- |
| fraud | penipuan | scam, phishing, fake investment, undelivered goods |
| harassment | perundungan | threats, doxing, sustained abuse |
| illegal_content | konten_ilegal | gambling, narcotics, piracy, unlicensed goods |
| impersonation | peniruan_identitas | fake account or brand posing as the real one |
| service_failure | gangguan_layanan | outage, wrong bill, broken flow |
| other | lainnya | questions, requests, leftovers |

Definitions for V2 live in `src/adu/schema.py`. The Indonesian name travels with
each label because annotators work in Indonesian, and a sheet that disagrees
with the code is how label drift starts.

## Why the split is chronological

Complaints arrive in time order. A shuffled split trains on December and tests
on March, so the model sees vocabulary from the future. The score looks good and
means nothing.

`time_folds` trains on a growing prefix and tests on the block after it. A test
asserts that no fold ever trains on a row at or after its first test row.

EmoT has no timestamps, so `evaluate.py` refuses to build chronological folds
from it and requires `--stratified`. The report prints `split mode: stratified`
and says the scores are weaker. That is honest about what the number answers: a
shuffled fold can say the labels are separable, and cannot say the model holds
up on next month's messages.

Macro F1 is the headline number, not accuracy. The classes are uneven, so a
model that predicts only the majority class scores well on accuracy and is
useless for triage. One consequence to keep in mind: a label with zero support
scores zero, so a perfect classifier on a sample missing three labels returns
0.5. That is intended. It says the sample cannot support the claim.

## Quickstart

No dependencies. Python 3.11 or newer.

```bash
python -m unittest discover -s tests

# V1: real EmoT data, five emotion classes, stratified folds
python scripts/evaluate.py data/emot.jsonl --folds 4 --stratified --labels emot

# V2: complaints, chronological folds
python scripts/evaluate.py data/sample/sample.jsonl --folds 3 --min-train 8
```

`data/emot.jsonl` is not committed. Build it with the two commands under
"Working dataset" above.

Install the optional model dependencies only when a model exists:

```bash
pip install -e ".[dev]"
```

## Use the model

Train once, then classify any line:

```bash
python scripts/train.py --data data/emot.jsonl --out models/emot.json
python scripts/predict.py --model models/emot.json "aku takut banget sama dia"
echo "aku marah sama kamu" | python scripts/predict.py --model models/emot.json --json
```

```
fear       50%  aku takut banget sama dia
           24%  (love)
           10%  (sadness)
```

Each line gets a label, a confidence, and the two runners-up. The runners-up
are there for a reason: a message reading 45% fear and 40% anger is not a
confident fear, and a triage desk wants to see the split.

`models/emot.json` is a single JSON file, about 1.3 MB. Loading it cannot
execute code, unlike pickle. It is not committed: `models/` is gitignored and
one training command rebuilds it in a second.

### Known weakness: short inputs

The model was trained on tweets, which are long and chatty. Short inputs
behave badly. "aku marah sama kamu" comes back as love 40% and anger 27%,
because `kamu` and `aku` are frequent in love tweets and the model has no way
to know that `marah` should dominate a three-word sentence.

Removing a stopword list does not fix it cleanly: mean macro F1 stays flat
(0.613 to 0.615) while the sanity string flips to anger 51%. The stopword list
is therefore not shipped. What would fix it is a training set with short
messages, and EmoT does not have one. Until then, do not treat a prediction on
a very short sentence as a decision.

## What is measured

- **macro F1** across the label set being scored, per fold and on the final fold
- **per-class precision, recall, F1, support**
- **confusion matrix**, rows are truth and columns are prediction

Everything is standard library. The evaluation harness is the part that must
still run in two years on a fresh machine, and a framework pin is the fastest
way to break that.

## Result on EmoT, four stratified folds

Three floors and one model, all on the same final fold (878 rows):

| Line | macro F1 | accuracy |
| --- | --- | --- |
| Majority class | 0.080 | 0.251 |
| Keyword cues | 0.434 | n/a |
| **TF-IDF + Naive Bayes, uniform prior** | **0.635** | **0.638** |

Two earlier versions of the model, kept here because the comparison is the
finding:

| Prior | mean macro F1 over 4 folds | worst fold |
| --- | --- | --- |
| Empirical (textbook) | 0.545 | 0.507 |
| Balanced (1/count) | 0.596 | 0.574 |
| **Uniform** | **0.613** | **0.575** |

The empirical prior was the fear-recall bug. EmoT's class counts differ by under
a factor of two, so the prior carried almost no information, and it pushed every
ambiguous row toward anger: recall 0.914 on anger against 0.295 on fear. Making
the prior uniform fixed fear without overcorrecting the way 1/count did.

```bash
python scripts/evaluate.py data/emot.jsonl --folds 4 --stratified --labels emot --model
python scripts/emot_keyword_floor.py
```

Per-class on the final fold:

| Label | precision | recall | F1 |
| --- | --- | --- | --- |
| anger | 0.617 | 0.877 | 0.724 |
| love | 0.770 | 0.606 | 0.678 |
| happy | 0.736 | 0.576 | 0.646 |
| fear | 0.800 | 0.496 | 0.612 |
| sadness | 0.482 | 0.548 | 0.513 |

Fear precision stays high (0.800) and recall improved 0.295 → 0.496. Sadness is
now the weakest class at 0.482 precision, and it is the next one to look at
rather than the average.

### Why sadness is weak, and what did not fix it

Over all four folds, sadness is misread as anger 179 times and as love 56 times.
Its top-weighted terms in the model are `yang`, `di`, `yg`, `dan`, `aku`, all
function words. Fear has `takut`, love has `sayang` and `cinta`, anger has
`marah`. Sadness has no distinctive word of its own in this corpus, so a
bag-of-words model has nothing sharp to hold.

Tested and rejected, all on the same four folds:

| Change | mean macro F1 | sadness F1 |
| --- | --- | --- |
| baseline | 0.613 | 0.511 |
| stopword removal | 0.615 | 0.511 |
| `min_df=2` | 0.623 | 0.491 |
| `min_df=3` | 0.611 | 0.484 |
| `alpha=0.2` | 0.614 | 0.499 |
| `alpha=1.0` | 0.595 | 0.513 |

`min_df=2` raises the average by discarding rare terms, and sadness falls with
it. Nothing here is a sadness fix, so nothing was adopted. The next lever is
character n-grams or a small word-level model that reads order, not another
hyperparameter.

Also measured, earlier: bigrams (macro F1 0.506, worse), fully balanced 1/count
priors (0.596 mean, better than empirical but worse than uniform).

`--model` runs `src/adu/model.py`, standard library only, about a second to
train. The keyword floor is `scripts/emot_keyword_floor.py`, with cues written
for the five emotion labels so the complaint cues stay untouched.

## Data sources

Investigated on 2026-12-15; details and evidence in `docs/DATA-SOURCE.md` and
`docs/DATASET.md`.

| Source | Observed | Use |
| --- | --- | --- |
| aduankonten.id (Komdigi) | reachable, but the complaint text is not public | no corpus to take |
| lapor.go.id | reachable, client-rendered | possible, needs a browser |
| sipasti.ojk.go.id | did not respond to a plain request | needs a browser check |
| bps.go.id | HTTP 403 to scripted requests | not usable directly |

The Komdigi complaint portal takes reports and returns a tracking code. It does
not publish the text of those reports, so there is nothing to scrape from it.

No public Indonesian dataset carries these six labels. The two nearest
neighbours are hate-speech corpora under CC BY-NC-SA 4.0, which cannot be used
if others are to build on the result.

## Working dataset: IndoNLU EmoT

The first model is trained on IndoNLU's EmoT task, not on complaints.

| | |
| --- | --- |
| Rows | 3,521 (train split) |
| Labels | anger 881, happy 814, sadness 798, fear 519, love 509 |
| Licence | Apache-2.0 (repository LICENSE); the Hugging Face card says MIT |
| Source | `github.com/IndoNLP/indonlu`, `dataset/emot_emotion-twitter/train_preprocess.csv` |

EmoT is real human annotation, permissively licensed, small enough to iterate on
a CPU, and its five labels are the emotions that make a complaint urgent. Anger
and fear are what a triage desk sorts by first, which is why this is the closer
of the two available tasks.

EmoT carries no collection date, so chronological folds cannot be built from it.
`evaluate.py` refuses to guess and requires `--stratified`, then prints that the
split is weaker. A shuffled fold answers "can the model separate these labels",
not "will it hold up next month".

## Rebuild the dataset

```bash
mkdir -p data/raw
curl -L -o data/raw/emot_train.csv \
  https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/emot_emotion-twitter/train_preprocess.csv
python scripts/ingest_indonlu.py data/raw/emot_train.csv --task emot --out data/emot.jsonl
python scripts/evaluate.py data/emot.jsonl --folds 4 --stratified --labels emot
```

`data/*.jsonl` is gitignored because it rebuilds in seconds from one 660 KB file.
The ingester refuses labels outside the task vocabulary, so a source label can
never be silently remapped onto the six complaint classes.

IndoNLU SmSA (11,000 rows, three sentiment classes) runs through the same path
with `--task smsa`.

## Annotating complaint data (V2)

```bash
python scripts/annotate.py check data/sheets/sheet.csv
python scripts/annotate.py export data/sheets/sheet.csv data/dataset.jsonl
```

A sheet is four columns: `id`, `text`, `label`, `note`. The label is the
Indonesian name from the table above, so annotators work in the language they
think in. The export converts it and refuses anything unrecognised. A starter
sheet is in `data/sheets/sheet-template.csv`.

This route stays open. It is the only one that produces a complaint dataset, and
it is blocked on having text worth labelling.

## Layout

```
src/adu/schema.py              label space, Indonesian name mapping
src/adu/baseline.py            keyword baseline, sklearn-shaped
src/adu/model.py               TF-IDF + multinomial Naive Bayes, stdlib
src/adu/evalkit.py             chronological and stratified folds, metrics
scripts/evaluate.py            run a model or baseline through the folds
scripts/train.py               fit on a dataset and save the model as JSON
scripts/predict.py             classify text with a saved model
scripts/emot_keyword_floor.py  keyword cues for the five emotion labels
scripts/annotate.py            validate and export a label sheet
scripts/ingest_indonlu.py      EmoT and SmSA files to JSONL
tests/                         66 unittest cases, no dependencies
data/sample/                   24 synthetic rows for the smoke test
data/sheets/                   label sheet format and template
docs/                          source and dataset research
```

## Contributing

Run the tests before pushing. CI runs the same command on Python 3.11 to 3.13
plus a smoke run of the evaluator, so a dataset that shrinks below the fold
minimum fails the build instead of passing quietly.

## License

Not chosen yet. Pick one before the first public dataset release.
