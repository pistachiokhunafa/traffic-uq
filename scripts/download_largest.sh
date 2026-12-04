#!/usr/bin/env bash
# Download LargeST (Kaggle: liuxu77/largest, CC BY-NC 4.0) into data/raw/largest.
# Needs a Kaggle API token in ~/.kaggle/ and the `kaggle` CLI (from the project venv).
# Usage: scripts/download_largest.sh [KAGGLE_BIN]   e.g. ../../.venv/bin/kaggle
set -euo pipefail
KAGGLE="${1:-kaggle}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HERE/data/raw/largest"
mkdir -p "$DEST"
FILES="ca_meta.csv ca_rn_adj.npy ca_his_raw_2017.h5 ca_his_raw_2018.h5 ca_his_raw_2019.h5 ca_his_raw_2020.h5 ca_his_raw_2021.h5"
for f in $FILES; do
  if [ -f "$DEST/$f" ]; then echo "skip $f (exists)"; continue; fi
  echo "$(date '+%H:%M:%S') downloading $f"
  "$KAGGLE" datasets download liuxu77/largest -f "$f" -p "$DEST" -q
  if [ -f "$DEST/$f.zip" ]; then
    unzip -o -q "$DEST/$f.zip" "$f" -d "$DEST" && rm "$DEST/$f.zip"
  fi
  ls -l "$DEST/$f"
done
echo "$(date '+%H:%M:%S') all done"
