# Plan: web version of the tracker

Written: 2026-12-24

**Goal:** make the tracker readable on [subhamdivakar.com](https://subhamdivakar.com/attention-timeline/mechanisms/), beside the existing [attention timeline](https://subhamdivakar.com/attention-timeline/), and keep it current as this repo changes.

## Decisions

- **It lives under the timeline**, at `/attention-timeline/mechanisms/`. The timeline tells why each paper appeared; the guides show what each mechanism changes.
- **This repo is the only source.** The pages are generated from the newest snapshot and `details/`, so nothing is written twice.
- **The two are linked both ways** by arXiv ID, or by title where the timeline has no ID. They also share read marks.
- **Unchecked guides say so** on the site, as they do here.

## Done

- [x] `scripts/build_web.py` and `web/`: a list with search and filters, a five-question comparison, and a page for each guide
- [x] Timeline: a Mechanisms section, "Guide" tags, and a guide link in each paper's panel
- [x] Research page: a card that opens the list
- [x] `scripts/publish.py` rebuilds the web version
- [x] Link at the top of the README

## Next

- [ ] Commit and deploy the site, then push this repo, so the README link works from the start
- [ ] Check the remaining guides against their papers; each one updates on the site at the next publish
- [ ] Consider adding timeline entries for important mechanisms that are only in the tracker

How to update it: [web version note](../notes/2026-12-24-web-version.md).
