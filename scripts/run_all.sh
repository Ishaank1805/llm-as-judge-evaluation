#!/usr/bin/env bash
# Orchestrate the full pipeline. Idempotent — every LLM call is cached.
# Run from the project root:
#   bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=python

# ---------------------------------------------------------------------------
# Sanity: Gemini key + dataset
# ---------------------------------------------------------------------------
if [ -z "${GEMINI_KEY_1:-}${GEMINI_KEY_2:-}${GEMINI_KEY_3:-}${GEMINI_KEY_4:-}${GEMINI_KEY_5:-}${GEMINI_KEY_6:-}${GEMINI_API_KEY:-}" ]; then
  echo "No Gemini key found. Set at least one of:" >&2
  echo "  GEMINI_KEY_1, GEMINI_KEY_2, ..., GEMINI_KEY_6, GEMINI_API_KEY" >&2
  echo "Get keys at https://aistudio.google.com/apikey" >&2
  exit 1
fi

if [ ! -f data/mt_dataset.json ]; then
  echo ">> Building dataset (data/build_dataset.py)..."
  $PY data/build_dataset.py
fi

if [ ! -f data/human_annotations.json ]; then
  echo ">> No human annotations found."
  echo "   Either:"
  echo "     (a) fill data/human_annotations_template.csv and run"
  echo "         python data/csv_to_json.py"
  echo "     (b) generate simulated annotations:"
  echo "         python data/build_simulated_annotations.py"
  echo "   Defaulting to (b) so the pipeline runs end-to-end."
  $PY data/build_simulated_annotations.py
fi

run() {
  echo
  echo "=========================================================="
  echo ">> $1"
  echo "=========================================================="
  $PY "$1"
}

run scripts/01_human_eval.py
run scripts/02_judge_direct.py
run scripts/03_judge_pairwise.py
run scripts/04_judge_rubric.py
run scripts/05_prompt_sensitivity.py
run scripts/06_meta_eval.py
run scripts/07_bias_analysis.py
run scripts/08_adversarial.py
run scripts/09_extension_cot.py
run scripts/10_make_figures.py
run scripts/11_fill_report.py

echo
echo "Done. Build the report:"
echo "  cd report && pdflatex report.filled.tex && \\"
echo "    bibtex report.filled && pdflatex report.filled.tex && \\"
echo "    pdflatex report.filled.tex"
