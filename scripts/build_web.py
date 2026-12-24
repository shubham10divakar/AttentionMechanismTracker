"""Build the web version of the tracker from the newest snapshot and the guides.

Usage: python scripts/build_web.py [SITE_FOLDER]

SITE_FOLDER is the showcasehub checkout. Give it once: it is remembered in .site-path,
which git ignores. After that, scripts/publish.py runs this build by itself.

Output goes to SITE_FOLDER/public/attention-timeline/mechanisms/ and is replaced on every build.
Links name index.html because the live server does not look for it in a folder.
Templates are in web/. Only the Markdown that the guides really use is supported; anything the
build cannot place (a missing guide, an unknown link) stops it before a file is written.
"""
import hashlib
import html
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB, CONFIG = ROOT / "web", ROOT / ".site-path"
REPO = "https://github.com/shubham10divakar/AttentionMechanismTracker"
DOMAINS = {"## 1.": ("core", "Shared basics"), "## 2.": ("llm", "Language models"), "## 3.": ("cv", "Computer vision")}
KINDS = [
    ("Yes", "Core attention is there", "What changes is who takes part, or what is added around it."),
    ("Changed", "One step is replaced", "Recognisable, but the score, the softmax or the pairing is different."),
    ("Gate", "Only a gate", "Learned weights rescale the input. Nothing is matched."),
    ("No", "No attention weights", "Called attention, but nothing is weighted."),
]
# Thumbnails for the guides that do not embed one of the shared pattern diagrams.
THUMBS = {"scaled-dot-product": "patterns/full.svg", "se-net": "patterns/channel.svg", "cbam": "patterns/gate2d.svg",
          "gam": "patterns/gate2d.svg", "non-local": "patterns/i-all.svg", "spatial-transformer": "cv/images/stn-grid.svg"}
esc = html.escape


def slug_of(name):
    return re.sub(r"^\d{4}-\d{2}-\d{2}-|\.md$", "", Path(name).name)


def cells_of(line):
    """Split a table row, ignoring bars inside code and math."""
    parts = re.findall(r"(?:`[^`]*`|[^|`])+|(?<=\|)(?=\|)", line.strip().strip("|"))
    return [p.strip() for p in parts]


def rows_under(text, heading):
    """The table rows (without header and rule) of the section that starts with heading."""
    section = re.split(r"^## ", text, flags=re.M)
    body = next(s for s in section if ("## " + s).startswith(heading))
    return [cells_of(x) for x in body.splitlines() if x.startswith("|")][2:]


def anchor(text):
    return re.sub(r"[^\w\- ]", "", re.sub(r"[`*$]", "", text).lower()).replace(" ", "-")


class Page:
    """Markdown to HTML for one source file. root is the relative path back to the list page."""

    def __init__(self, source, root, slugs):
        self.source, self.root, self.slugs, self.images = source, root, slugs, set()

    def link(self, target):
        if re.match(r"https?://", target):
            return target
        path, _, frag = target.partition("#")
        frag = "#" + frag if frag else ""
        if not path:
            return frag
        full = (self.source.parent / path).resolve()
        if full.name == "README.md":
            return self.root + "index.html"
        if full.name.endswith("five-questions.md"):
            return self.root + "index.html?view=five"
        if full.suffix == ".md" and slug_of(full) in self.slugs:
            return f"{self.root}{slug_of(full)}/index.html{frag}"
        if full.suffix == ".svg" and full.exists():
            rel = full.relative_to(ROOT / "details").as_posix()
            self.images.add(rel)
            return f"{self.root}img/{rel}"
        if full.exists() and full.is_relative_to(ROOT):
            return f"{REPO}/blob/main/{full.relative_to(ROOT).as_posix()}{frag}"
        raise SystemExit(f"Not built: {self.source.name} links to {target}, which has no page")

    def inline(self, text):
        kept = []

        def keep(value):
            kept.append(value)
            return f"\0{len(kept) - 1}\0"

        def image(m):
            src = self.link(m[2])
            cls = ' class="pat"' if "/patterns/" in src else ""
            return keep(f'<img{cls} src="{esc(src)}" alt="{esc(m[1])}" loading="lazy">')

        def link(m):
            out = ' target="_blank" rel="noopener"' if m[2].startswith("http") else ""
            return keep(f'<a href="{esc(self.link(m[2]))}"{out}>') + m[1] + keep("</a>")

        text = re.sub(r"\$`([^`]*)`\$", lambda m: keep(f'<span class="m">{esc(m[1])}</span>'), text)
        text = re.sub(r"`([^`]+)`", lambda m: keep(f"<code>{esc(m[1])}</code>"), text)
        text = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)\)", image, text)
        text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, text)
        text = esc(text, quote=False)
        text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"(?<![\w*])\*([^*\s](?:[^*]*[^*\s])?)\*(?![\w*])", r"<em>\1</em>", text)
        while "\0" in text:
            text = re.sub(r"\0(\d+)\0", lambda m: kept[int(m[1])], text)
        return text

    def table(self, lines):
        rows = [cells_of(x) if x.strip("| ") else [""] * (x.count("|") - 1) for x in lines]
        def tr(cells, tag):
            return "<tr>" + "".join(f"<{tag}>{self.inline(c)}</{tag}>" for c in cells) + "</tr>"
        head = f"<thead>{tr(rows[0], 'th')}</thead>" if any(rows[0]) else ""
        return f'<div class="scroll"><table>{head}<tbody>{"".join(tr(r, "td") for r in rows[2:])}</tbody></table></div>'

    def render(self, text):
        out, lines, i = [], text.splitlines(), 0
        while i < len(lines):
            line = lines[i]
            if line.startswith("```"):
                end = lines.index("```", i + 1)
                body = esc("\n".join(lines[i + 1:end]), quote=False)
                out.append(f'<div class="M">{body}</div>' if line == "```math"
                           else f'<pre tabindex="0"><code>{body}</code></pre>')
                i = end + 1
            elif m := re.match(r"(#{2,4}) (.+)", line):
                n = len(m[1])
                out.append(f'<h{n} id="{esc(anchor(m[2]))}">{self.inline(m[2])}</h{n}>')
                i += 1
            elif line.startswith("|"):
                start = i
                while i < len(lines) and lines[i].startswith("|"):
                    i += 1
                out.append(self.table(lines[start:i]))
            elif m := re.match(r"(- |\d+\. )", line):
                tag, mark = ("ul", r"- ") if m[1] == "- " else ("ol", r"\d+\. ")
                items = []
                while i < len(lines) and lines[i].strip():
                    if re.match(mark, lines[i]):
                        items.append(re.sub("^" + mark, "", lines[i]))
                    elif lines[i].startswith("  "):
                        items[-1] += " " + lines[i].strip()
                    else:
                        break
                    i += 1
                out.append(f"<{tag}>" + "".join(f"<li>{self.inline(x)}</li>" for x in items) + f"</{tag}>")
            elif line.strip():
                para = [line]
                i += 1
                while i < len(lines) and lines[i].strip() and not re.match(r"```|#{2,4} |\||- |\d+\. ", lines[i]):
                    para.append(lines[i])
                    i += 1
                out.append(f"<p>{self.inline(' '.join(para))}</p>")
            else:
                i += 1
        return "\n".join(out)


def read_mechanisms(text):
    mechs = []
    for heading, (dom, _) in DOMAINS.items():
        for row in rows_under(text, heading):
            if dom == "core":
                row.insert(1, "")
            _, family, name, year, ref, check, change, core, guide = row
            source = ROOT / "details" / re.search(r"details/([^)]+)", guide)[1]
            body = source.read_text(encoding="utf-8")
            ax = re.search(r"\[(\d{4}\.\d{4,5})\]", ref)
            title = re.search(r"^\| Title \| \[?(.+?)(?:\]\(.*)? \|$", body, flags=re.M)
            pattern = re.search(r"\((?:\.\./)?(patterns/[\w-]+\.svg)\)", body)
            slug, last = slug_of(source), body.strip().splitlines()[-1].strip("*")
            if core not in {k[0] for k in KINDS}:
                raise SystemExit(f"Not built: {name} has core attention '{core}'")
            if not pattern and slug not in THUMBS:
                raise SystemExit(f"Not built: {name} needs a pattern diagram or an entry in THUMBS")
            if "checked" not in last:
                raise SystemExit(f"Not built: the last line of {source.name} does not say if it was checked")
            mechs.append(dict(dom=dom, family=family, name=name, year=year, ref=ref, ax=ax and ax[1], confirmed=check == "ok",
                              change=change, core=core, source=source, body=body, slug=slug, status=last,
                              checked="have not yet been checked" not in last, title=title[1] if title else name,
                              thumb=pattern[1] if pattern else THUMBS[slug]))
    twice = [s for s, n in Counter(m["slug"] for m in mechs).items() if n > 1]
    if twice:
        raise SystemExit(f"Not built: two guides share the address {twice[0]}")
    return mechs


def match_timeline(page, mechs):
    """Timeline paper id -> guide slug, matched by arXiv ID, or by title where the timeline has no ID."""
    plain = lambda s: re.sub(r"[^a-z0-9]", "", re.sub(r"\(.*?\)", "", s).lower())
    by_ax = {m["ax"]: m for m in mechs if m["ax"]}
    by_title = {plain(m["title"]): m for m in mechs}
    links = {}
    for chunk in re.split(r"^(?=\{id:')", page.read_text(encoding="utf-8"), flags=re.M)[1:]:
        pid = re.match(r"\{id:'([^']+)'", chunk)[1]
        title = re.search(r",ti:'((?:\\.|[^'\\])*)'", chunk)[1].replace("\\'", "'")
        ax = re.search(r",ax:'([\d.]+)'", chunk)
        m = by_ax.get(ax[1]) if ax else by_title.get(plain(title))
        if m:
            links[pid] = m["slug"]
            m.setdefault("tl", pid)
    return links


def fill(template, **values):
    return re.sub(r"@@(\w+)@@", lambda m: values[m[1]], template)


def thumb(m, root):
    view = "" if not m["thumb"].startswith("patterns/") else \
        "#svgView(viewBox(0,90,480,170))" if m["thumb"].endswith("i-time.svg") else \
        "#svgView(viewBox(88,44,300,265))" if m["thumb"].endswith("channel.svg") else "#svgView(viewBox(112,45,268,264))"
    return f'<img src="{root}img/{m["thumb"]}{view}" alt="" width="104" height="92" loading="lazy">'


def data(m):
    find = " ".join([m["name"], m["title"], m["family"], m["change"], m["year"], m["ax"] or ""]).lower()
    return (f'data-slug="{m["slug"]}" data-tl="{m.get("tl", "")}" data-dom="{m["dom"]}" data-core="{m["core"]}" '
            f'data-find="{esc(find)}"')


def list_page(text, mechs, page):
    kinds = Counter(m["core"] for m in mechs)
    updated = re.search(r"\*\*Last updated:\*\* (\S+)", text)[1]
    searched = re.search(r"\*\*Last checked for new papers:\*\* (\S+)", text)[1]
    five_src = sorted((ROOT / "details").glob("*-five-questions.md"))[-1]
    answers = {}
    for line in five_src.read_text(encoding="utf-8").splitlines():
        if m := re.match(r"\| \[[^\]]+\]\(([^)]+)\) \|", line):
            answers[slug_of(m[1])] = cells_of(line)[2:]
    missing = [m["name"] for m in mechs if len(answers.get(m["slug"], [])) != 5]
    if missing:
        raise SystemExit(f"Not built: no five answers for {', '.join(missing)}")

    groups = []
    for dom, label in DOMAINS.values():
        mine = [m for m in mechs if m["dom"] == dom]
        fams = "".join(
            f'<div class="fam">{f"<h3>{esc(fam)}</h3>" if fam else ""}<div class="grid">' + "".join(
                f'<a class="mech c-{m["core"].lower()}" href="{m["slug"]}/index.html" {data(m)}>{thumb(m, "")}<span>'
                f'<span class="t">{esc(m["name"])}</span><span class="d">{esc(m["change"])}</span>'
                f'<span class="k">{m["year"]}<span class="tag">{m["core"]}</span>'
                f'{"" if m["checked"] else "Equations unchecked"}</span></span></a>'
                for m in mine if m["family"] == fam) + "</div></div>"
            for fam in dict.fromkeys(m["family"] for m in mine))
        groups.append(f'<section class="dom" id="{dom}"><h2>{label}</h2>{fams}</section>')

    def chips(key, options):
        return "".join(f'<button class="chip {c}" data-set="{key}" data-v="{v}" aria-pressed="false">'
                       f'{"<i></i>" if c else ""}{t} <span class="k">{n}</span></button>' for v, t, n, c in options)

    doms = Counter(m["dom"] for m in mechs)
    five = "".join(f'<tr {data(m)}><td><a href="{m["slug"]}/index.html">{esc(m["name"])}</a></td>'
                   + "".join(f"<td>{page.inline(a)}</td>" for a in answers[m["slug"]]) + "</tr>" for m in mechs)
    inbox = [r for r in rows_under(text, "## Inbox") if len(r) > 4]
    reading = rows_under(text, "## 4.")
    checked = sum(m["checked"] for m in mechs)
    return f"""<main>
<section class="hero"><div class="w">
  <h1>What does each attention mechanism actually change?</h1>
  <p class="lede">{len(mechs)} mechanisms from language models and computer vision, each with a short guide: the idea, the maths, who can look at whom, and what it costs. The small grids show who attends to whom. The <a href="../index.html">timeline</a> tells the story of why each one appeared.</p>
  <ul class="kinds">{"".join(f'<li class="c-{k.lower()}"><b>{esc(t)}: {kinds[k]}</b>{esc(d)}</li>' for k, t, d in KINDS)}</ul>
</div></section>
<section class="ctl"><div class="w">
  <div class="row" role="group" aria-label="Filter">{chips("dom", [(d, t, doms[d], "") for d, t in DOMAINS.values()])}<span class="k">Core attention?</span>{chips("core", [(k, k, kinds[k], "c-" + k.lower()) for k, _, _ in KINDS])}</div>
  <div class="row"><input id="q" type="search" placeholder="Search name, paper, idea or arXiv ID" aria-label="Search mechanisms">
    <button class="chip" data-set="view" data-v="cards" aria-pressed="true">Cards</button><button class="chip" data-set="view" data-v="five" aria-pressed="false">Five questions, side by side</button>
    <label class="tog"><input type="checkbox" id="unread"> Unread only</label><span class="k" id="count" aria-live="polite">{len(mechs)} mechanisms</span></div>
</div></section>
<div class="w"><p class="empty" id="none" hidden>No mechanisms match. Clear the search or a filter.</p>
<div id="cards">{"".join(groups)}</div>
<div id="five" class="scroll" tabindex="0" hidden><table><thead><tr><th>Mechanism</th><th>Queries, keys, values</th><th>Similarity score</th><th>Normalisation</th><th>Who can interact</th><th>Cost</th></tr></thead><tbody>{five}</tbody></table></div></div>
<section class="band"><div class="w"><h2>New papers, not sorted yet</h2>
  <p>Found in the last search on {searched}. Descriptions come from abstracts or search results, so read the paper before relying on them.</p>
  {f'<div class="scroll"><table><thead><tr><th>Found</th><th>Paper</th><th>arXiv</th><th>Domain</th><th>What changes</th></tr></thead><tbody>' + "".join("<tr>" + "".join(f"<td>{page.inline(c)}</td>" for c in r[:5]) + "</tr>" for r in inbox) + "</tbody></table></div>" if inbox else "<p>Nothing waiting.</p>"}
</div></section>
<section class="plain"><div class="w"><h2>Related reading</h2><div class="scroll"><table><thead><tr><th>Paper</th><th>arXiv</th><th>Why it matters</th></tr></thead><tbody>{"".join(f"<tr><td>{page.inline(r[1])}</td><td>{page.inline(r[2])}</td><td>{page.inline(r[4])}</td></tr>" for r in reading)}</tbody></table></div></div></section>
</main>
<footer><div class="w">
  <p><b>How far to trust it.</b> {checked} of {len(mechs)} guides have been checked, against the paper or by running the code. The other {len(mechs) - checked} were written from general knowledge and are marked "Equations unchecked": confirm those before citing.</p>
  <p>Read marks stay in this browser and are shared with the timeline where a paper is on both. Last updated {updated}. Source: <a href="{REPO}">AttentionMechanismTracker on GitHub</a>.</p>
</div></footer>"""


def guide_page(m, before, after, page):
    # The page has its own title and way back, so drop the first heading and the "Back to the full list" line.
    body = re.sub(r"\A# (.+)\n+(?:\[Back to.*\n)?", "", m["body"])
    title = re.match(r"# (.+)", m["body"])[1]
    paper = f'<a class="btn pri" href="https://arxiv.org/abs/{m["ax"]}" target="_blank" rel="noopener">arXiv {m["ax"]}</a>' if m["ax"] else ""
    tl = f'<a class="btn" href="../../index.html#p-{m["tl"].replace(".", "-")}">Its story on the timeline</a>' if "tl" in m else ""
    unsure = "" if m["confirmed"] else " The arXiv ID has not been confirmed either." if m["ax"] and not m["checked"] \
        else " The arXiv ID has not been confirmed." if m["ax"] else ""
    family = m["family"] or "Shared basics"
    side = lambda x, a, b: f'<a href="../{x["slug"]}/index.html">{a}{esc(x["name"])}{b}</a>' if x else "<span></span>"
    return title, f"""<main class="w guide c-{m["core"].lower()}">
<div class="k">{dict(DOMAINS.values())[m["dom"]]} · {esc(family)} · {m["year"]} · Core attention: {m["core"]}</div>
<h1>{page.inline(title)}</h1>
<div class="row">{paper}{tl}<button class="btn" id="mark" data-slug="{m["slug"]}" data-tl="{m.get("tl", "")}" aria-pressed="false">Mark as read</button></div>
<p class="status{"" if m["checked"] else " warn"}">{page.inline(m["status"])}{unsure}</p>
{page.render(body.strip().rsplit(chr(10), 1)[0])}
<nav class="pn" aria-label="Other mechanisms">{side(before, "← ", "")}{side(after, "", " →")}</nav>
</main>
<footer><div class="w"><p>Part of <a href="../index.html">Attention mechanisms</a>. Spotted a mistake? <a href="{REPO}/issues">Report it on GitHub</a>.</p></div></footer>"""


def build(site):
    timeline = site / "public" / "attention-timeline" / "index.html"
    if not timeline.exists():
        raise SystemExit(f"Not built: {timeline} not found. Is {site} the showcasehub folder?")
    text = sorted((ROOT / "snapshots").glob("*-attention-tracker.md"))[-1].read_text(encoding="utf-8")
    mechs = read_mechanisms(text)
    links = match_timeline(timeline, mechs)
    slugs = {m["slug"] for m in mechs}
    assets = {n: (WEB / n).read_text(encoding="utf-8") for n in ("style.css", "app.js")}
    version = hashlib.sha256("".join(assets.values()).encode()).hexdigest()[:8]
    template = (WEB / "page.html").read_text(encoding="utf-8")

    images, files = {m["thumb"] for m in mechs}, dict(assets)
    page = Page(ROOT / "details" / "x.md", "", slugs)
    files["index.html"] = fill(template, title="Attention mechanisms", path="index.html", root="./", version=version,
                               description=f"{len(mechs)} attention mechanisms from language models and computer vision, "
                                           "with the maths, who attends to whom, and the cost of each.",
                               body=list_page(text, mechs, page))
    for i, m in enumerate(mechs):
        page = Page(m["source"], "../", slugs)
        title, body = guide_page(m, mechs[i - 1] if i else None, mechs[i + 1] if i + 1 < len(mechs) else None, page)
        files[f'{m["slug"]}/index.html'] = fill(template, title=esc(f"{title} | Attention mechanisms"), root="../",
                                                path=m["slug"] + "/index.html", version=version, body=body,
                                                description=esc(f'{m["name"]}: {m["change"]}. The idea, the maths and the cost.'))
        images |= page.images
    kinds = Counter(m["core"] for m in mechs)
    entries = lambda d: ",".join(f"{k!r}:{v!r}" for k, v in d.items())
    files["links.js"] = ("// Generated: which timeline papers have a mechanism guide, and how many guides of each kind there are.\n"
                         f"window.MECH={{total:{len(mechs)},kinds:{{{entries(kinds)}}},links:{{{entries(links)}}}}};\n")

    # Everything rendered, so it is safe to replace the old output.
    out = timeline.parent / "mechanisms"
    if out.exists():
        if any(out.iterdir()) and not (out / "links.js").exists():
            raise SystemExit(f"Not built: {out} holds files this script did not make")
        shutil.rmtree(out)
    for name, content in files.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_text(content, encoding="utf-8", newline="\n")
    for rel in images:
        (out / "img" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "details" / rel, out / "img" / rel)
    print(f"Web version: {len(mechs)} guides, {len(links)} linked from the timeline, written to {out}")


def main():
    if len(sys.argv) > 1 and Path(sys.argv[0]).name == "build_web.py":
        site = Path(sys.argv[1]).resolve()
        build(site)
        CONFIG.write_text(str(site), encoding="utf-8")
    elif CONFIG.exists():
        build(Path(CONFIG.read_text(encoding="utf-8").strip()))
    else:
        sys.exit("Give the showcasehub folder once: python scripts/build_web.py PATH")


if __name__ == "__main__":
    main()
