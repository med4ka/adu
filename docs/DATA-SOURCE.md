# Data sources

Checked on 2026-12-15 from this machine. Each row records what the request
actually returned, because "the site exists" and "the site serves data to a
script" are different facts.

## Komdigi

| URL | Method | Result |
| --- | --- | --- |
| `https://aduankonten.id/` | PowerShell `Invoke-WebRequest` | HTTP 403 |
| `https://aduankonten.id/` | browser-grade fetch | 200, rendered |
| `https://aduankonten.id/api/aduans` | fetch | HTTP 404 |
| `https://www.komdigi.go.id/` | fetch | HTTP 403 |
| `https://jdih.komdigi.go.id/` | fetch | 200, 125 KB |

What the rendered page shows: a form asking for a domain or URL, a report
tracking lookup by code, and links to two OJK channels for financial fraud.
There is no listing of past reports and no public text to harvest.

Conclusion: aduankonten.id is a submission endpoint with private reports. It
cannot produce a text corpus. Its value here is vocabulary: the complaint types
it accepts, and the routing rule that sends financial fraud to OJK.

## National complaint portal

| URL | Result |
| --- | --- |
| `https://lapor.go.id/` | 200, 248 KB, client-rendered |
| `https://lapor.go.id/laporan` | HTTP 404 |

The page renders a report form with the fields title, body, date, location,
destination agency, category, and attachment. Statistics exist as a page, not as
an API. Reaching report text needs a real browser and a check of the terms of
use before any bulk fetch.

## OJK

| URL | Result |
| --- | --- |
| `https://www.ojk.go.id/id/kanal/konsumen/` | HTTP 404 |
| `https://sipasti.ojk.go.id/` | no response to a plain request |

Both need a browser check before anything else is assumed. OJK publishes lists
of illegal financial entities, which would map to the `fraud` and
`illegal_content` classes, so it is worth one more attempt with Playwright
before falling back to annotation.

## BPS

`https://webapi.bps.go.id/` answers 200 and requires a registered API key.
`https://www.bps.go.id/` answers 403 to scripted requests. Useful if a future
class needs a volume signal, not for complaint text.

## What this means for the dataset

Three routes, in order of preference:

1. **A source that publishes complaint text.** None of the portals above do, at
   the time of checking. This is the finding that changes the project plan, and
   it is better to know now than after a week of scraper work.
2. **Annotation.** Collect text from public places where people already complain
   in writing, then label 200 rows across six classes. Slow and honest.
3. **Reuse an existing public Indonesian dataset** with a compatible label set,
   and report the mapping. Fastest, but the label definitions belong to someone
   else and must be documented as such.

Route 2 is the one that produces a dataset nobody else has, which is the reason
to publish this repository at all.

## Rules for whoever adds a fetcher

- Check `robots.txt` before the first request and record the result here.
- One page per request, with a delay. No parallel sweep.
- Store raw pages under `data/raw/`, which is gitignored, and commit only
  fixtures small enough to review.
- Do not commit anything containing a name, phone number, address, or account
  number. Personal data in a public repository is a liability that outlives the
  project.
