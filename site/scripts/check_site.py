#!/usr/bin/env python3
"""Check the built page: local links and anchors resolve, no root-absolute links (the page lives under /tonetether/),
every data-v key exists in the generated FACTS, and the data files are present."""
import re
import sys
from pathlib import Path

dist = Path(sys.argv[1]).resolve()
bad = []

index = dist / "index.html"
if not index.exists():
    sys.exit("missing index.html")
for name in ("results.js", "facts.js", "cite.js"):
    if not (dist / "data" / name).exists():
        bad.append(f"missing data/{name}")

facts = (dist / "data" / "facts.js").read_text(encoding="utf-8") if (dist / "data" / "facts.js").exists() else ""
facts_keys = set(re.findall(r'"([A-Za-z0-9]+)":', facts))
for html in dist.rglob("*.html"):
    text = html.read_text(encoding="utf-8")
    ids = set(re.findall(r'\sid="([^"]+)"', text))
    for key in re.findall(r'data-v="([A-Za-z0-9]+)"', text):
        if key not in facts_keys:
            bad.append(f"{html.name}: data-v '{key}' not in FACTS")
    for url in re.findall(r'\s(?:href|src)="([^"]+)"', text):
        if url.startswith(("http://", "https://", "mailto:", "data:")):
            continue
        if url.startswith("#"):
            if url[1:] and url[1:] not in ids:
                bad.append(f"{html.name}: missing anchor {url}")
            continue
        if url.startswith("/"):
            bad.append(f"{html.name}: root-absolute {url} breaks under /tonetether/")
            continue
        target = (html.parent / url.split("#")[0].split("?")[0]).resolve()
        if not target.exists():
            bad.append(f"{html.name}: missing {url}")

if bad:
    print("\n".join(bad))
    sys.exit(1)
print(f"page ok: {dist}")
