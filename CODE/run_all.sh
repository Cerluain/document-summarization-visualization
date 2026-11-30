#!/usr/bin/env bash
# Run the full pipeline end to end. Usage (from the repo root):  bash CODE/run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python}"

echo "== 1/6 preprocess (raw + cleaned text)";   "$PY" preprocess.py
echo "== 2/6 embed (TF-IDF+LSA, SBERT)";         "$PY" embed.py
echo "== 3/6 cluster (k-selection, K-Means, Ward)"; "$PY" cluster.py
echo "== 4/6 evaluate (16 setups)";              "$PY" evaluate.py
echo "== 5/6 summarize (c-TF-IDF + extractive)"; "$PY" summarize.py
echo "== 6/6 figures + dashboard";              "$PY" figures.py && "$PY" dashboard.py

echo "Done. Results in EVALUATIONS/results, figures in EVALUATIONS/figures,"
echo "open EVALUATIONS/dashboard/cluster_explorer.html in a browser."
