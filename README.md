# adu

Six-class triage for Indonesian public complaints. The model answers one
question: which desk should handle this report?

Status: harness and baseline work, dataset acquisition is next. The numbers in
this file come from a synthetic sample of 24 rows that exists to prove the
pipeline runs, so read them as a plumbing check rather than a result.

## The six labels

| Label | Indonesian | Covers |
| --- | --- | --- |
| fraud | penipuan | scam, phishing, fake investment, undelivered goods |
| harassment | perundungan | threats, doxing, sustained abuse |
| illegal_content | konten_ilegal | gambling, narcotics, piracy, unlicensed goods |
| impersonation | peniruan_identitas | fake account or brand posing as the real one |
| service_failure | gangguan_layanan | outage, wrong bill, broken flow |
| other | lainnya | questions, requests, leftovers |

Label definitions live in `src/adu/schema.py`. The Indonesian name travels with
each label because annotators work in Indonesian, and a sheet that disagrees with
the code is how label drift starts.

## Why the split is chronological

Complaints arrive in time order. A shuffled split trains on December and tests
on March, so the model sees vocabulary from the future. The score looks good and
means nothing.

`time_folds` trains on a growing prefix and tests on the block after it. A test
asserts that no fold ever trains on a row at or after its first test row.

Macro F1 is the headline number, not accuracy. The classes are uneven, so a
model that predicts only the majority class scores well on accuracy and is
useless for routing. One consequence to keep in mind: a label with zero support
scores zero, so a perfect classifier on a sample missing three labels returns
0.5. That is intended. It says the sample cannot support the claim.

## Quickstart

No dependencies. Python 3.11 or newer.

```bash
python scripts/evaluate.py data/sample/sample.jsonl --folds 3 --min-train 8
python -m unittest discover -s tests
```

The evaluator prints one line per fold, a per-class table, and two reference
rows: the keyword baseline and the majority class. A model ships only when it
beats both on the same final fold.

Install the optional model dependencies only when a model exists:

```bash
pip install -e ".[dev]"
```

## What is measured

- **macro F1** across all six labels, per fold and on the final fold
- **per-class precision, recall, F1, support**
- **confusion matrix**, rows are truth and columns are prediction

Everything is standard library. The evaluation harness is the part that must
still run in two years on a fresh machine, and a framework pin is the fastest
way to break that.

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
if others are to build on the result. The plan is therefore to annotate 200 rows
ourselves and release that data under CC BY 4.0. `docs/DATASET.md` records every
candidate, its verified license, and why it was rejected.

## Annotating

```bash
python scripts/annotate.py check data/sheets/sheet.csv
python scripts/annotate.py export data/sheets/sheet.csv data/dataset.jsonl
```

A sheet is four columns: `id`, `text`, `label`, `note`. The label is the
Indonesian name from the table above, so annotators work in the language they
think in. The export converts it and refuses anything unrecognised. A starter
sheet is in `data/sheets/sheet-template.csv`.

## Layout

```
src/adu/schema.py      label space, Indonesian name mapping
src/adu/baseline.py    keyword baseline, sklearn-shaped
src/adu/evalkit.py     chronological folds, metrics, report formatting
scripts/evaluate.py    run the baseline through the folds
scripts/annotate.py    validate and export a label sheet
tests/                 22 unittest cases, no dependencies
data/sample/           24 synthetic rows for the smoke test
data/sheets/           label sheet format and template
docs/                  source and dataset research
```

## Contributing

Run the tests before pushing. CI runs the same command on Python 3.11 to 3.13
plus a smoke run of the evaluator, so a dataset that shrinks below the fold
minimum fails the build instead of passing quietly.

## License

Not chosen yet. Pick one before the first public dataset release.
