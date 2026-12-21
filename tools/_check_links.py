"""Check that relative Markdown links and images point to existing files."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
bad = 0
count = 0
files = [ROOT / "README.md"] + [ROOT / name for name in (
    "CONTRIBUTING.md", "CODE_OF_CONDUCT.md", "SECURITY.md", "SUPPORT.md",
    "CREDITS.md", "CHANGELOG.md")] + sorted((ROOT / "docs").glob("*.md"))
for md in files:
    if not md.exists():
        print("missing doc", md)
        bad += 1
        continue
    text = md.read_text(encoding="utf-8")
    for target in LINK.findall(text):
        target = target.strip().split(" ")[0].strip("<>")
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target = target.split("#")[0]
        if not target:
            continue
        count += 1
        path = (md.parent / target).resolve()
        if not path.exists():
            bad += 1
            print(f"BROKEN {md.relative_to(ROOT)} -> {target}")
print(f"Checked {count} relative links in {len(files)} files; broken: {bad}")
sys.exit(1 if bad else 0)
