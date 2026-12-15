# AGENTS.md

Read this before touching anything. It is short on purpose: it is loaded on
every request in this repository, and everything here was learned by measurement.

## What this is

Five-class emotion triage for Indonesian text, trained on the IndoNLU EmoT
corpus. Current result: macro F1 0.635 against a 0.080 majority floor and a
0.434 keyword floor, on four stratified folds. Read `docs/LIMITS.md` before
claiming anything is good.

## Hard rules

These were each violated once already. Do not repeat them.

1. **Zero runtime dependencies.** No numpy, pandas, scikit-learn, or anything
   else. The whole pipeline runs on the standard library. `pyproject.toml` lists
   optional extras for a future model; the code must not import them.
2. **Never commit data or models.** `data/*.jsonl`, `data/raw/`, `models/` are
   gitignored and rebuild in seconds. `data/sample/sample.jsonl` is the only
   tracked dataset, and it is a 24-row smoke fixture, not evidence.
3. **Never remap a source label onto the six complaint classes.** EmoT has anger,
   happy, sadness, fear, love. The complaint taxonomy in `src/adu/schema.py` is
   V2 and has no data. Mixing them invents claims the source never made.
4. **Pass the label set to every metric** when scoring a foreign label set.
   `per_class_report(y_true, y_pred, labels)`. Omitting it scores the six
   complaint labels against five emotion labels and reports 0.000 while looking
   like a model failure.
5. **No random split without saying so.** Data with `collected_at` uses
   `time_folds`. Data without timestamps requires `--stratified`, and the report
   prints that the split is weaker. Never remove that warning.
6. **Do not claim an improvement under 0.03 macro F1.** Bootstrap on the final
   fold gives a 90% interval of 0.607 to 0.660. Smaller deltas are fold luck.
7. **Measure before adopting.** Every knob in `TfidfNaiveBayes` exists because a
   comparison is recorded in its docstring. Bigrams and stopword removal were
   measured, lost, and are not shipped.

## Commands

```bash
# tests, no install needed
python -m unittest discover -s tests -t .

# lint, needs ruff
python -m ruff check src tests scripts

# rebuild the dataset (data/ is gitignored)
curl -L -o data/raw/emot_train.csv \
  https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/emot_emotion-twitter/train_preprocess.csv
python scripts/ingest_indonlu.py data/raw/emot_train.csv --task emot --out data/emot.jsonl

# score, train, predict
python scripts/evaluate.py data/emot.jsonl --folds 4 --stratified --labels emot --model
python scripts/train.py --data data/emot.jsonl --out models/emot.json
python scripts/predict.py --model models/emot.json "aku takut banget"
```

On Windows, prefix `$env:PYTHONPATH="src;."` when running scripts directly.

## Before you finish

- `python -m unittest discover -s tests -t .` passes, ruff is clean.
- If you changed a number in `README.md`, it came from a command you ran.
- If you added a knob, its tradeoff is measured and written in the docstring.
- If you found a new limitation, it goes in `docs/LIMITS.md`, not in your reply
  and nowhere else.

## Where to look

| Question | File |
| --- | --- |
| What does it do, what are the numbers | `README.md` |
| Why this dataset, what was rejected | `docs/DATASET.md` |
| What the government portals actually returned | `docs/DATA-SOURCE.md` |
| What is broken and in what order to fix | `docs/LIMITS.md` |
| Label definitions | `src/adu/schema.py` |

## Skills

Load these with the `skill` tool at the moment they apply. Loading is not free,
so do not load one you are not about to use.

| When | Skill | Why |
| --- | --- | --- |
| Adding a pipeline stage, dataset, or training run | `ml-pipeline-workflow` | conventions for data prep, training, validation |
| Editing README or prose in `docs/` | `humanizer` | removes AI tells: no em dash, no triads, no restating |
| Fixing a bug or adding logic | `test-driven-development` | failing test first, then the fix |
| Debugging a wrong number or crash | `diagnosing-bugs` | structured cause narrowing instead of guessing |
| Splitting a change across files | `incremental-implementation` | thin verifiable slices |
| Adding any UI or dashboard | `anti-ui-slop` | contract, states, finish gate |
| Needing a capability not installed | `find-skills` | search before inventing |

Never load `mlflow-onboarding` or `llm-evaluation` here. Nothing in this repo
tracks experiments or evaluates an LLM, and both cost context for nothing.

## Language

Code, comments, docstrings, commit messages, and documentation are English.
Reply to the operator in Indonesian.
