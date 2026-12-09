#!/usr/bin/env bash
set -euo pipefail

# End-to-end Phase II / Phase III controlled benchmark runner:
#   1. PubMedBERT protocol embeddings (GPU)
#   2. ChEMBL + UniProt + ESM-2 target protein embeddings (GPU)
#   3. Open Targets + STRING multiscale biological features (Scales 3-5)
#   4. 5-seed Protein-HINT v2 (+Protein only, controlled)
#   5. Stage 3A Multiscale 5-Scale Hybrid + Scale Ablation Table
#
# Usage:
#   PHASE=II bash scripts/run_multiphase_benchmark.sh
#   PHASE=III bash scripts/run_multiphase_benchmark.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

if [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
fi

PHASE="${PHASE:-II}"
EPOCHS="${EPOCHS:-5}"
SENT_PKL="vendor/hint/data/sentence2embedding_phase_${PHASE}_pubmedbert.pkl"
PROT_PKL="vendor/hint/data/nctid2protein_embedding_phase_${PHASE}.pkl"
MS_JSON="results/multiscale_cache/phase_${PHASE}_multiscale.json"
V2_DIR="results/multiseed/protein_hint_v2_phase_${PHASE}"

echo "=== [Phase ${PHASE}] Step 1: PubMedBERT protocol embeddings ==="
if [ ! -f "${SENT_PKL}" ]; then
  python scripts/build_pubmedbert_embeddings.py --phase "${PHASE}" --device cuda
else
  echo "Reusing cached ${SENT_PKL}"
fi

echo "=== [Phase ${PHASE}] Step 2: Protein target ESM-2 embeddings ==="
if [ ! -f "${PROT_PKL}" ]; then
  python scripts/build_protein_embeddings.py --phase "${PHASE}" --device cuda
else
  echo "Reusing cached ${PROT_PKL}"
fi

echo "=== [Phase ${PHASE}] Step 3: Multiscale Scales 3-5 (Open Targets + STRING) ==="
if [ ! -f "${MS_JSON}" ]; then
  python scripts/build_multiscale_features.py --phase "${PHASE}"
else
  echo "Reusing cached ${MS_JSON}"
fi

echo "=== [Phase ${PHASE}] Step 4: 5-seed Protein-HINT v2 (+Protein controlled) ==="
mkdir -p "${V2_DIR}"
for seed in 1 2 3 4 5; do
  if [ -f "${V2_DIR}/evaluation_seed${seed}.json" ]; then
    echo "Skipping seed ${seed} (already exists)"
    continue
  fi
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  python scripts/train_protein_hint_v2.py \
    --phase "${PHASE}" \
    --seed "${seed}" \
    --epochs "${EPOCHS}" \
    --device cpu \
    --disable-multiscale \
    --sentence-embeddings "${SENT_PKL}" \
    --protein-embeddings "${PROT_PKL}" \
    --output-dir "${V2_DIR}" \
    2>&1 | tee "${V2_DIR}/training_seed${seed}.log"
done

python scripts/summarize_multiseed_results.py "protein_hint_v2_phase_${PHASE}"

echo "=== [Phase ${PHASE}] Step 5: Stage 3A Multiscale 5-Scale Hybrid & Ablations ==="
python scripts/run_multiscale_hybrid.py \
  --phase "${PHASE}" \
  --gnn-dir "${V2_DIR}"
