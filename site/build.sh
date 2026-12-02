#!/usr/bin/env bash
# Generate the page data from results/ and CITATION.cff, copy the page into site/dist/, check it.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run -q --no-project --with pyyaml python site/scripts/gen_data.py
rm -rf site/dist && mkdir -p site/dist
cp -R site/home/. site/dist/
find site/dist \( -name '*.md' -o -name '.DS_Store' \) -delete
uv run -q --no-project python site/scripts/check_site.py site/dist
