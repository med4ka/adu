# adu

Emotion triage for Indonesian text, starting from a five-class model over the
IndoNLU EmoT corpus. The model answers one question: which emotional state does
this message carry, and therefore how urgent is it?

Status: evaluator, baselines and first model work on real EmoT data
(macro F1 0.565 against a 0.080 majority floor). The six-class complaint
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
| Keyword cues | 0.434 | — |
| **TF-IDF + Naive Bayes** | **0.565** | **0.591** |

```bash
python scripts/evaluate.py data/emot.jsonl --folds 4 --stratified --labels emot --model
python scripts/emot_keyword_floor.py
```

Per-class on the final fold:

| Label | precision | recall | F1 |
| --- | --- | --- | --- |
| anger | 0.551 | 0.914 | 0.687 |
| happy | 0.696 | 0.576 | 0.631 |
| love | 0.869 | 0.417 | 0.564 |
| sadness | 0.455 | 0.553 | 0.499 |
| fear | 0.905 | 0.295 | 0.444 |

Read the two ends. Anger recall is 0.914 with precision 0.551, so the model
over-predicts anger. Fear precision is 0.905 with recall 0.295, so it misses
most fear and is right when it does answer. A triage product cares more about
fear recall than anger recall, which makes that the next thing to fix rather
than something to hide behind the average.

`--model` is `src/adu/model.py`: TF-IDF with sublinear term frequency and L2
normalisation, then multinomial Naive Bayes. Standard library, about a second to
train, no scikit-learn. The keyword floor is `scripts/emot_keyword_floor.py`,
with cues written for the five emotion labels so the complaint cues stay
untouched.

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
scripts/emot_keyword_floor.py  keyword cues for the five emotion labels
scripts/annotate.py            validate and export a label sheet
scripts/ingest_indonlu.py      EmoT and SmSA files to JSONL
tests/                         50 unittest cases, no dependencies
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
