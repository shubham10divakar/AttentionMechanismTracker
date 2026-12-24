"""Check the newest dated snapshot and publish it as README.md.

Usage: python scripts/publish.py          check, refresh counts, write README.md
       python scripts/publish.py --check  check only, write nothing

Once scripts/build_web.py knows the website folder, publishing also rebuilds the web version there.

Snapshots are named YYYY-MM-DD-attention-tracker.md, so the last name is newest.
"""
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import build_web

ROOT = Path(__file__).resolve().parent.parent
NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})-[a-z0-9-]+\.md$")
SECTIONS = {"## 1.": "shared basics", "## 2.": "LLM", "## 3.": "CV"}


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def main():
    errors = []
    for folder in ("snapshots", "updates", "notes", "plans", "details"):
        for p in (ROOT / folder).rglob("*.md"):
            m = NAME.match(p.name)
            try:
                date.fromisoformat(m.group(1))
            except (AttributeError, ValueError):
                errors.append(f"{p.relative_to(ROOT)}: name must start with a valid YYYY-MM-DD date")
            body = p.read_text(encoding="utf-8")
            if body.count("```") % 2:
                errors.append(f"{p.relative_to(ROOT)}: a code or math block is not closed")
            for target in re.findall(r"\]\(([^)#:\s]+)(?:#[^)]*)?\)", body):
                if not (p.parent / target).exists():
                    errors.append(f"{p.relative_to(ROOT)}: broken link {target}")

    snaps = sorted((ROOT / "snapshots").glob("*-attention-tracker.md"))
    if not snaps:
        sys.exit("No snapshot found in snapshots/")
    latest = snaps[-1]
    text = latest.read_text(encoding="utf-8")

    counts, section, width, fenced = Counter(), "", None, False
    for n, line in enumerate(text.splitlines(), 1):
        if line.startswith("```"):
            fenced = not fenced
        if fenced:
            continue
        if line.startswith("## "):
            section = line
        if not line.startswith("|"):
            width = None
            continue
        cells = split_row(line)
        if width is None:
            width = len(cells)
        elif len(cells) != width:
            errors.append(f"line {n}: {len(cells)} columns, expected {width}")
        if re.match(r"^\[[ ~xc]\]$", cells[0]):
            for key, label in SECTIONS.items():
                if section.startswith(key):
                    counts[label] += 1

    links = re.findall(r"\[(\d{4}\.\d{4,5})\]\(https://arxiv\.org/abs/(\d{4}\.\d{4,5})\)", text)
    errors += [f"link text {a} points to {b}" for a, b in links if a != b]
    errors += [f"{i} is listed {k} times" for i, k in Counter(a for a, _ in links).items() if k > 1]

    if errors:
        sys.exit("Not published:\n- " + "\n- ".join(errors))

    total = sum(counts.values())
    summary = f"**{total} mechanisms:** " + ", ".join(f"{counts[v]} {v}" for v in SECTIONS.values())
    text, hits = re.subn(r"<!-- counts -->.*?<!-- /counts -->",
                         f"<!-- counts -->{summary}<!-- /counts -->", text, flags=re.S)
    if hits != 1:
        sys.exit("Not published: the counts marker must appear exactly once")
    print(f"{latest.name}: {summary}")
    if "--check" in sys.argv:
        return
    latest.write_text(text, encoding="utf-8", newline="\n")
    (ROOT / "README.md").write_text(text.replace("](../", "]("), encoding="utf-8", newline="\n")
    print("README.md updated")
    if build_web.CONFIG.exists():
        build_web.main()
    else:
        print("Web version not rebuilt: run python scripts/build_web.py SITE_FOLDER once to set it up")


if __name__ == "__main__":
    main()
