#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

if [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
fi

PHASE="${PHASE:-I}"
DEVICE="${DEVICE:-cpu}"
EPOCHS="${EPOCHS:-10}"
SENTENCE_EMB="${SENTENCE_EMB:-vendor/hint/data/sentence2embedding_phase_${PHASE}_pubmedbert.pkl}"
PROTEIN_EMB="${PROTEIN_EMB:-vendor/hint/data/nctid2protein_embedding_phase_${PHASE}.pkl}"
OUT_DIR="results/multiseed/protein_hint_phase_${PHASE}"

mkdir -p "${OUT_DIR}"

for seed in 1 2 3 4 5; do
  echo "========================================"
  echo "Training Protein-HINT Phase ${PHASE} | seed=${seed} | device=${DEVICE}"
  echo "========================================"
  TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  python scripts/train_protein_hint.py \
    --phase "${PHASE}" \
    --seed "${seed}" \
    --epochs "${EPOCHS}" \
    --device "${DEVICE}" \
    --sentence-embeddings "${SENTENCE_EMB}" \
    --protein-embeddings "${PROTEIN_EMB}" \
    --output-dir "${OUT_DIR}" \
    2>&1 | tee "${OUT_DIR}/training_seed${seed}.log"
done

echo "Protein-HINT Phase ${PHASE} seeds 1-5 completed successfully."
