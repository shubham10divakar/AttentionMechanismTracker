# Keeping the web version up to date

1. Edit the newest file in `snapshots/`, and any guide in `details/`.
2. Run `python scripts/publish.py`. It updates the README and rebuilds the pages in the website folder.
3. In the website repo (showcasehub), commit, then run `npm run deploy:vps`.

**First time on a computer:** run `python scripts/build_web.py PATH_TO_SHOWCASEHUB` once. The path is saved in `.site-path`, which git ignores.

**After adding papers to the timeline:** run `python scripts/build_web.py`, so they link to their guides.

## Good to know

- Do not edit `public/attention-timeline/mechanisms/` in the website repo. Each build replaces it.
- To change how the pages look, edit `web/`.
- Links must name the file (`swin/index.html`, not `swin/`). The live server does not open `index.html` for a folder, so a short address gets the main site instead, which sends it on. Test with a server that behaves the same way.
- A new guide needs a last line saying whether its equations were checked, a row in the five-question comparison, and a diagram from `details/patterns/` (or an entry in `THUMBS` in `scripts/build_web.py`). The build stops and names what is missing.
- A guide's web address comes from its file name without the date, so renaming a guide breaks links to it.

The reasons behind this setup are in the [plan](../plans/2026-12-24-web-version.md).
