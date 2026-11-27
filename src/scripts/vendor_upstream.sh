#!/usr/bin/env bash
# Re-fetch the authors' repository into upstream/, at the pinned commit by
# default.  Pass a ref to follow something else and re-pin.
set -euo pipefail

REF="${1:-}"
PINNED="1abbd5f0e287caf9bda70e7bc655d0a499ac8401"
URL="https://github.com/Simple-Robotics/guided-flow-policy"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

git clone --quiet "$URL" "$TMP/gfp"
cd "$TMP/gfp"
if [ -z "$REF" ]; then git checkout --quiet "$PINNED"; else git checkout --quiet "$REF"; fi
COMMIT="$(git rev-parse HEAD)"
DATE="$(git log -1 --format=%cd --date=short)"
cd "$HERE"

# keep our provenance note, replace everything else
cp -f upstream/UPSTREAM.md "$TMP/UPSTREAM.md" 2>/dev/null || true
rm -rf upstream
rsync -a --exclude '.git' "$TMP/gfp/" upstream/
cp -f "$TMP/UPSTREAM.md" upstream/UPSTREAM.md 2>/dev/null || true

echo "vendored $URL @ $COMMIT ($DATE) -> upstream/"
if [ "$COMMIT" != "$PINNED" ]; then
  echo "NOTE: this is not the pinned commit. Update UPSTREAM_COMMIT in"
  echo "      gfp_eta/upstream.py, PINNED here, and upstream/UPSTREAM.md."
fi
