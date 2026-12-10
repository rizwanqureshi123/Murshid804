#!/usr/bin/env bash
set -euo pipefail

# Stage 4: Full 3-Phase Uncontaminated 2021-2025 Prospective Evaluation (Phases I, II, III).
# Requires local Kev-4B server running on http://127.0.0.1:8009 (or pass KEV_URL).
#
# Usage:
#   bash scripts/run_stage4_all_phases.sh          # runs Phases I and III (Phase II already done)
#   PHASES="I II III" bash scripts/run_stage4_all_phases.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

if [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
fi

PHASES="${PHASES:-I III}"
MAX_TRIALS="${MAX_TRIALS:-1500}"
KEV_URL="${KEV_URL:-http://127.0.0.1:8009}"
KEV_MODEL="${KEV_MODEL:-kev-latest}"

for PHASE in ${PHASES}; do
  echo "================================================================"
  echo "Stage 4 Prospective 2021-2025 Pipeline | Phase ${PHASE}"
  echo "================================================================"

  RAW_CSV="results/extended_cohort/phase_${PHASE}_extended_raw.csv"
  python scripts/download_extended_ctgov.py \
    --phase "${PHASE}" \
    --start-date 2021-01-01 \
    --end-date 2025-12-31 \
    --max-trials "${MAX_TRIALS}" \
    --require-smiles \
    --output-dir results/extended_cohort

  LAB_DIR="results/extended_labeled/phase_${PHASE}_2021_2025"
  python scripts/label_extended_trials.py \
    --input-csv "${RAW_CSV}" \
    --search-pubmed-nct \
    --fetch-pubmed \
    --adjudicate-with-kev \
    --min-kev-confidence 0.70 \
    --provider local \
    --base-url "${KEV_URL}" \
    --model "${KEV_MODEL}" \
    --output-dir "${LAB_DIR}"

  python scripts/run_stage4_prospective_eval.py \
    --phase "${PHASE}" \
    --prospective-csv "${LAB_DIR}/labeled_for_eval.csv" \
    --device cuda \
    --kev-base-url "${KEV_URL}" \
    --kev-model "${KEV_MODEL}"
done

echo "All requested Stage 4 prospective phases (${PHASES}) completed."
