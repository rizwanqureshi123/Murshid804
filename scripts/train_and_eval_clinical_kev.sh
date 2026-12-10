#!/usr/bin/env bash
set -euo pipefail

# LoRA fine-tune Clinical-Kev-4B on pre-2014 TOP multi-phase biological dossiers
# and evaluate on TOP Phases I-III + Stage 4 Prospective 2021-2025!
#
# Usage:
#   1) Train (~12-18 min on RTX PRO 4500 GPU; stop kev.serve on 8009 first to free VRAM!):
#        bash scripts/train_and_eval_clinical_kev.sh train
#   2) Serve fine-tuned Clinical-Kev-4B (Terminal 1, port 8010):
#        bash scripts/train_and_eval_clinical_kev.sh serve
#   3) Evaluate across Phases I, II, III (Terminal 2):
#        bash scripts/train_and_eval_clinical_kev.sh eval

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
KEV_DIR="${KEV_DIR:-$HOME/kev}"
OUT_RUN="${OUT_RUN:-$KEV_DIR/runs/clinical-kev-4b}"
PORT="${PORT:-8010}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-2e-5}"
ACTION="${1:-help}"

case "${ACTION}" in
  train)
    cd "${PROJECT_DIR}"
    if [ -f ".venv/bin/activate" ]; then
      source .venv/bin/activate
    fi
    echo "=== Step 1: Exporting pre-2014 TOP train/valid 5-scale dossiers to JSONL ==="
    python scripts/prepare_kev_lora_dataset.py --phases I II III

    TRAIN_JSONL="${PROJECT_DIR}/results/clinical_kev_data/clinical_kev_train.jsonl"
    echo "=== Step 2: LoRA fine-tuning Clinical-Kev-4B from jaredpalmer/kev-4b ==="
    cd "${KEV_DIR}"
    HELP_TXT="$(uv run python -m kev.train --help 2>&1 || true)"
    EXTRA_FLAGS=""
    if echo "${HELP_TXT}" | grep -q -- "--max_state_tokens"; then
      EXTRA_FLAGS="${EXTRA_FLAGS} --max_state_tokens 768"
    fi
    for GC_FLAG in --gradient_checkpointing --grad_checkpointing --grad_checkpoint --grad-checkpoint --gradient-checkpointing; do
      if echo "${HELP_TXT}" | grep -q -- "${GC_FLAG}"; then
        EXTRA_FLAGS="${EXTRA_FLAGS} ${GC_FLAG}"
        break
      fi
    done
    if echo "${HELP_TXT}" | grep -q -- "--p_none"; then
      EXTRA_FLAGS="${EXTRA_FLAGS} --p_none 0 --p_none_distract 0 --p_distract 0"
    fi
    echo "Using kev.train flags: ${EXTRA_FLAGS}"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python -m kev.train \
      --data "${TRAIN_JSONL}" \
      --base Qwen/Qwen3.5-4B-Base \
      --init_from jaredpalmer/kev-4b \
      --epochs "${EPOCHS}" \
      --lr "${LR}" \
      --batch 1 \
      --accum 8 \
      --dtype bf16 \
      --device cuda \
      --out "${OUT_RUN}" \
      ${EXTRA_FLAGS}
    echo "=== Clinical-Kev-4B LoRA checkpoint saved to ${OUT_RUN} ==="
    ;;

  serve)
    cd "${KEV_DIR}"
    echo "Serving fine-tuned Clinical-Kev-4B (${OUT_RUN}) on http://127.0.0.1:${PORT} ..."
    KEV_DTYPE=bf16 uv run --extra serve python -m kev.serve --run "${OUT_RUN}" --port "${PORT}"
    ;;

  eval)
    cd "${PROJECT_DIR}"
    if [ -f ".venv/bin/activate" ]; then
      source .venv/bin/activate
    fi
    for PHASE in I II III; do
      echo "=== Evaluating fine-tuned Clinical-Kev-4B on TOP Phase ${PHASE} ==="
      HYB_DIR="results/multiscale_hybrid/phase_${PHASE}"
      python scripts/run_jev_decision_layer.py \
        --phase "${PHASE}" \
        --provider local \
        --base-url "http://127.0.0.1:${PORT}" \
        --model clinical-kev-4b \
        --valid-signals "${HYB_DIR}/valid_hybrid_signals.json" \
        --test-signals "${HYB_DIR}/test_hybrid_signals.json" \
        --output-dir "results/clinical_kev_4b/phase_${PHASE}"
    done
    ;;

  *)
    echo "Usage:"
    echo "  bash scripts/train_and_eval_clinical_kev.sh train   # Step 1: export JSONL + LoRA fine-tune"
    echo "  bash scripts/train_and_eval_clinical_kev.sh serve   # Step 2 (Terminal 1): serve on port 8010"
    echo "  bash scripts/train_and_eval_clinical_kev.sh eval    # Step 3 (Terminal 2): evaluate Phases I-III"
    ;;
esac
