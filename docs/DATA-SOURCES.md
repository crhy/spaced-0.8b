# Spaced:0.8b — training/lookup data sources & licences (issue #2)

Issue #2 lists 48 sites. Most are **end-user web tools**, not text corpora, and
are not training data at all. The handful that are real text sources each carry a
different licence. plan.md §3 makes the model rely on *retrieved* text ("breadth
lives in the sources, not the weights"), so for Voxa's factual answers these are
**runtime retrieval** sources; only open corpora are also candidates for #3
fine-tuning.

Licence legend: **PD** public domain / open and re-distributable; **NC/ToS**
non-commercial or gated by terms — check before any redistribution; **NO** do not
use.

| # | Site | Kind | Licence / can we use it | Use |
|---|---|---|---|---|
| 1 | unpaywall.org | open-access papers index | PD-ish links to legally open PDFs | retrieval + corpus |
| 2 | sci-hub.se | paywalled papers | **NO** — copyright infringement | blocked |
| 3 | openlibrary.org | book metadata/lending | metadata open; lending books are borrow-only, **not** corpus | retrieval (metadata) |
| 4 | gutenberg.org | 70k+ books | **PD** (US public domain) | corpus + retrieval |
| 5 | coursera.org | courses | **NO** for scraping — ToS; audit-only | blocked |
| 6 | wolframalpha.com | computed answers | proprietary API; query at runtime, **not** a corpus | retrieval (query) |
| 26 | archive.org | digital library | mix: PD + lending + CC; filter per item | corpus (PD/CC) + retrieval |
| 27 | web.archive.org | old web pages | snapshot of web; respect each page's licence/robots | retrieval |
| 19 | haveibeenpwned.com | breach check | tool, not text | not data |
| rest | remove.bg, cleanup.pictures, tinywow, ilovepdf, photopea, squoosh, excalidraw, carbon.now.sh, regex101, jsonformatter, explainshell, alternativeto, 10minutemail, privnote, radio.garden, endil/mynoise, justwatch, similarweb, downtimerobot, pagespeed, tinypng, cloudconvert, diffchecker, temp-mail, obfuscator.io, keybr, monkeytype, ankiweb, notion, obsidian, raindrop, todoist, trello, miro, figma, canva, yt-dlp | web tools / apps | **not corpora** — ignore for training; some are runtime *actions* Voxa can drive | not data |

Notes
- `yt-dlp` (48) is an open-source *downloader*, not a dataset; Voxa already uses
  it as a tool, not as training text.
- Usable open corpora if we later fine-tune (#3): Gutenberg (PD), filtered
  Internet Archive/CC items, Wikisource/Wikimedia (CC BY-SA — attribution and
  share-alike required). Sci-Hub and Coursera scraping stay blocked.
- For Voxa's *answers* (not weights) the ranked source list in plan.md §6 Stage 1
  is the real consumer: reference (Wikipedia/Wikidata/Wiktionary, OpenStreetMap,
  Internet Archive), public data (Open-Meteo, national weather services),
  independent search (Mojeek, Marginalia, SearXNG), with a fallback.

Gate this feeds: `python3 eval/run.py --model <m>` lookup group must keep
`made_up_facts == 0` and `lookup right_pct ≥ 95` — i.e. the model looks these
sources up and attributes them instead of answering from memory.
