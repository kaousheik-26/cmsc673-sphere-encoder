#!/usr/bin/env bash
# Build (and optionally publish) the project website for GitHub Pages.
#
# The site is the repository tree itself (so pages can link to figures, videos and the existing result pages at
# their repo paths) plus the contents of website/ copied to the site root (index.html, projects/, assets/).
#
# Usage (from the repository root, on an up-to-date main):
#   bash website/build.sh                 # build into _site/ and print a local preview command
#   bash website/build.sh --publish       # build and push _site/ as the `gh-pages` branch (force-pushed, one commit)
#
# Preview locally: python -m http.server -d _site 8000   then open http://localhost:8000
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=_site
rm -rf "$OUT" && mkdir -p "$OUT"
git archive HEAD | tar -x -C "$OUT"            # tracked files only (no workspace/, caches, local edits)
rm -rf "$OUT/website"
cp -r website/index.html website/projects website/assets "$OUT/"
rm -f "$OUT/projects/_TEMPLATE.html"            # authoring template, not a page
# the image-restoration results page is stored as a body fragment (serve.py adds <!DOCTYPE>, <head>, charset);
# write the wrapped version so it renders the same as a static file
python3 -c "import sys; sys.path.insert(0, '02_image_restoration/inverse'); from serve import wrap_page; \
p = sys.argv[1]; s = open(p, encoding='utf-8').read(); open(p, 'w', encoding='utf-8').write(wrap_page(s))" \
  "$OUT/02_image_restoration/inverse/index.html"
touch "$OUT/.nojekyll"                          # serve folders starting with _ and skip Jekyll processing
echo "built $OUT ($(du -sh "$OUT" | cut -f1))"

if [[ "${1:-}" == "--publish" ]]; then
  SRC=$(git rev-parse --short HEAD)
  REMOTE=$(git remote get-url origin)
  cd "$OUT"
  git init -q -b gh-pages
  git add -A
  git -c user.name="$(git -C .. config user.name)" -c user.email="$(git -C .. config user.email)" \
      commit -q -m "Website build from main@$SRC"
  git push -q -f "$REMOTE" gh-pages
  echo "pushed gh-pages (from main@$SRC)"
else
  echo "preview: python -m http.server -d $OUT 8000"
fi
