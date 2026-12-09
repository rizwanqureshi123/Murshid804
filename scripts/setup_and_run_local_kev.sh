#!/usr/bin/env bash
set -euo pipefail

# Step 3: Run free, open-source local Kev (Jev-compatible System One model) on your GPU ($0 API cost).
#
# Usage:
#   # Terminal 1 (starts local Kev-4B or Kev-9B server on port 8009):
#   bash scripts/setup_and_run_local_kev.sh serve
#
#   # Terminal 2 (runs 5-scale multiscale Kev decision layer on Phase I hybrid signals):
#   PHASE=I bash scripts/setup_and_run_local_kev.sh eval

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

ACTION="${1:-help}"
KEV_DIR="${KEV_DIR:-$HOME/kev}"
KEV_RUN="${KEV_RUN:-jaredpalmer/kev-4b}"
KEV_PORT="${KEV_PORT:-8009}"
PHASE="${PHASE:-I}"

case "${ACTION}" in
  serve)
    if ! command -v uv >/dev/null 2>&1; then
      echo "Installing uv (required by jaredpalmer/kev)..."
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$PATH"
    fi
    if [ ! -d "${KEV_DIR}" ]; then
      git clone https://github.com/jaredpalmer/kev.git "${KEV_DIR}"
    fi
    cd "${KEV_DIR}"
    uv sync --extra serve
    echo "Starting local open-source Kev (${KEV_RUN}) on http://127.0.0.1:${KEV_PORT} ..."
    KEV_DTYPE=bf16 uv run --extra serve python -m kev.serve --run "${KEV_RUN}" --port "${KEV_PORT}"
    ;;

  eval)
    cd "${PROJECT_DIR}"
    if [ -f ".venv/bin/activate" ]; then
      source .venv/bin/activate
    fi
    HYB_DIR="results/multiscale_hybrid/phase_${PHASE}"
    VAL_SIG="${HYB_DIR}/valid_hybrid_signals.json"
    TEST_SIG="${HYB_DIR}/test_hybrid_signals.json"
    if [ ! -f "${TEST_SIG}" ]; then
      VAL_SIG="results/multiseed/protein_hint_v2_phase_${PHASE}/valid_signals_seed1.json"
      TEST_SIG="results/multiseed/protein_hint_v2_phase_${PHASE}/test_signals_seed1.json"
    fi
    echo "Running local Kev decision layer on Phase ${PHASE} using ${TEST_SIG}"
    python scripts/run_jev_decision_layer.py \
      --phase "${PHASE}" \
      --provider local \
      --base-url "http://127.0.0.1:${KEV_PORT}" \
      --model kev-latest \
      --valid-signals "${VAL_SIG}" \
      --test-signals "${TEST_SIG}" \
      --output-dir "results/kev_local/phase_${PHASE}"
    ;;

  *)
    echo "Usage:"
    echo "  Terminal 1: KEV_RUN=jaredpalmer/kev-4b bash scripts/setup_and_run_local_kev.sh serve"
    echo "  Terminal 2: PHASE=I bash scripts/setup_and_run_local_kev.sh eval"
    echo "  (For 9B on RTX PRO 4500 32GB: KEV_RUN=jaredpalmer/kev-9b)"
    ;;
esac
