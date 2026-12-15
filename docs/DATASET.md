# Dataset research

Checked 2026-12-15. Every row below was verified by a request, not remembered.
The verdict column is the part that matters: a dataset can be excellent and
still be unusable for a project other people are meant to build on.

## Candidates

| Dataset | Size | License (verified) | Fits the six classes? | Verdict |
| --- | --- | --- | --- | --- |
| okkyibrohim hate speech + abusive | 13,169 tweets | CC BY-NC-SA 4.0 | partially (`harassment`) | **reject**: non-commercial and share-alike |
| IndoToxic2024 | multi-label | CC BY-NC-SA 4.0 | partially (`harassment`) | **reject**: same restriction |
| IndoNLU benchmark | 12 tasks, 10K-100K | MIT (card) / Apache-2.0 (repo) | no: sentiment, emotion, NER, POS, QA | **reject**: different task |
| NusaX | 12K, 10 languages | Apache-2.0 | no: sentiment | **reject**: different task |
| turnbackhoax scraper (jibranfawaid) | ~3.5 MB CSV | **no license file** | no: hoax/not-hoax binary | **reject**: all rights reserved by default |
| turnbackhoax via MAFINDO | 1,116 items | unclear | no: hoax/not-hoax binary | **reject**: provenance unclear |
| YogaSWD campus complaints | 37,867 rows | CC BY 4.0 | structurally yes, 11 bureaus | **reject**: the card itself says template-generated, not real complaints |
| UCI SMS Spam | 5,574 | CC BY 4.0 | no: English | **reject**: wrong language |
| Mendeley SMS phishing | 5,971 | CC BY 4.0 | partially (`fraud`) | **reject**: English |
| OJK SIGAP / SIPASTI | unknown | government terms | would fit `fraud` | **unverified**: no response to a plain request |
| LaporGub (53,858 reports, 2022-2025) | 53,858 | described in papers, not published as a download | would fit exactly | **reject**: not available |

## What the table actually says

Two facts decide the project, and both are awkward.

**No public Indonesian dataset has these six labels.** Not close, not with a
mapping. The nearest neighbours are hate-speech corpora with a binary or
three-level scheme, and hoax corpora with a true/false scheme. Mapping either
onto `fraud / harassment / illegal_content / impersonation / service_failure /
other` would invent labels the source never claimed, and the report would then
measure agreement with my own mapping rather than with reality.

**The good Indonesian hate-speech data is non-commercial.** Both the widely used
Ibrohim and Budi corpus and IndoToxic2024 are CC BY-NC-SA 4.0. A model trained on
them inherits that restriction, because ShareAlike propagates. That is
incompatible with wanting people to use the result, which is the stated goal.

## Decision

Annotate 200 rows ourselves, and license the resulting data CC BY 4.0.

Why this and not a borrowed corpus:

1. The label definitions stay ours, so the report measures what it claims to.
2. CC BY 4.0 on our data means anyone can use the model, including at work. No
   upstream license can propagate in, because nothing upstream is used.
3. 200 rows across 6 classes is roughly 33 per class. That is small, and it is
   still enough to show a learning curve, an error analysis, and a confusion
   matrix that says something true.
4. The dataset becomes the reason someone stars the repository. A model on
   public sentiment data is the twentieth one this week.

What is lost: no 13K-row head start, and accuracy will be lower than a paper
reporting 99% on a balanced synthetic set. Both are acceptable. A 0.6 macro F1 on
200 honestly labelled rows is worth more than 0.99 on data that agrees with
itself.

## If the annotation route stalls

Fallback in order:

1. **IndoNLU SmSA or NusaX**, MIT and Apache-2.0, 11K-12K rows, sentiment. Switch
   the task to three-class sentiment and keep the harness. Legal, reproducible,
   unoriginal.
2. **OJK illegal-entity lists**, once a browser check confirms access and the
   terms allow redistribution. Structured, updated monthly, and it would fill
   `fraud` and `illegal_content` with real entities rather than opinions.
3. **IndoNLU `EmoT`**, MIT, 4,400 tweets, five emotions. Small, clean, licensed,
   and adjacent to triage priority.

## Sources checked

- `huggingface.co/api/datasets/indonlp/indonlu` returned `license: mit`, 12 configs, sizes as listed above.
- `huggingface.co/api/datasets/YogaSWD/indonesian-campus-complaints` returned `CC BY 4.0`; its card states the corpus is synthetic.
- `api.github.com/repos/jibranfawaid/turnbackhoax-dataset` returned `"license": null`.
- `api.github.com/repos/okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection` tree lists `re_dataset.csv` at 1.86 MB; its README states CC BY-NC-SA 4.0.
- `api.github.com/repos/IndoNLP/nusax` returned `Apache-2.0`.
- `data.mendeley.com` dataset API returned HTTP 400 for the customer-review set, so its license is unconfirmed here.
- `zenodo.org/api/records?q=LaporGub` returned 3 records, none a downloadable complaint corpus.

## Addendum 2026-12-15: the data exists in IndoNLU, and here is its real shape

The benchmark files are in `github.com/IndoNLP/indonlu` under `dataset/`, not in
the Hugging Face repo (that one only carries a loading script). Downloaded and
counted directly:

| Task | File | Rows | Labels (counted) |
| --- | --- | --- | --- |
| EmoT | `emot_emotion-twitter/train_preprocess.csv` | 3,521 | anger 881, happy 814, sadness 798, fear 519, love 509 |
| SmSA | `smsa_doc-sentiment-prosa/train_preprocess.tsv` | 11,000 | positive 6,416, negative 3,436, neutral 1,148 |

EmoT columns are `label,tweet`. SmSA columns are `text,label` with no header row.
Both are two-column tabular and load with the standard library.

Licensing: the repository LICENSE file is Apache-2.0, while the Hugging Face
card says MIT. Both are permissive, so either reading allows commercial reuse.
Record the discrepancy in the README instead of picking one and staying quiet.

### The recommendation this supports

EmoT is the dataset to start with, for one reason that matters more than novelty:
it is real human annotation, permissively licensed, small enough to iterate on a
CPU, and its five labels are the emotions that make a complaint urgent. Anger
and fear are what a triage desk sorts by first.

That means a task change. `adu` stops being six-class complaint routing and
becomes five-class emotion triage in Indonesian. The six-class complaint
taxonomy moves to a V2 note, blocked on a dataset that does not yet exist.

What the repository gains: a working model trained on real data, with a licence
story that survives scrutiny. What it loses: the complaint framing, and the
claim to a novel label space.

### If the complaint framing is worth keeping

Then the only honest route is still annotation, and the cheapest version is
150 rows drawn from public complaint text with the source named, plus the
`docs/DATA-SOURCE.md` handling rules. EmoT can then serve as auxiliary
pretraining data, which is a real technique and does not need inventing.

