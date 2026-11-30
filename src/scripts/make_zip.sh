#!/usr/bin/env bash
# Build the one-file upload: the project (code, the authors' vendored repo,
# notebooks, survey tables) as Offline_RL_GFP/... inside a zip.
#   bash src/scripts/make_zip.sh [output.zip]
# Upload it next to a notebook (Colab: the Files panel, i.e. /content; a pod:
# the notebook's folder or /workspace) and Run all: the first cell finds it.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${1:-$REPO/../Offline_RL_GFP.zip}"
OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/Offline_RL_GFP"
cd "$REPO"
cp -r README.md requirements.txt src notebooks temperature_analysis latent_flow_matching "$TMP/Offline_RL_GFP/"
mkdir -p "$TMP/Offline_RL_GFP/output/latent"
cp output/latent/*.csv "$TMP/Offline_RL_GFP/output/latent/" 2>/dev/null || true
cp output/README.md "$TMP/Offline_RL_GFP/output/"
if [ -d output/pretrained ]; then          # pretrained agents, so a notebook can skip pretraining
    cp -r output/pretrained "$TMP/Offline_RL_GFP/output/"
fi
rm -f "$TMP/Offline_RL_GFP/notebooks/00_minari_pilot_eta_analysis.ipynb"   # 1.7 MB of old outputs
find "$TMP" -name __pycache__ -prune -exec rm -rf {} +
rm -f "$OUT"
(cd "$TMP" && zip -qr "$OUT" Offline_RL_GFP)
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
