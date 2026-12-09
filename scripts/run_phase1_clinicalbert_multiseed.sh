#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/Documents/Clinical_Trail"
source .venv/bin/activate

mkdir -p results/multiseed/clinicalbert
cd vendor/hint

for seed in 1 2 3 4 5
do
    echo "========================================"
    echo "Starting Clinical-BERT training seed: $seed"
    echo "========================================"
    CUDA_VISIBLE_DEVICES="" \
    HINT_SEED="$seed" \
    HINT_SENTENCE_EMBEDDINGS="data/sentence2embedding_phase_I_clinicalbert.pkl" \
    HINT_MODEL_PATH="../../results/multiseed/clinicalbert/model_seed${seed}.ckpt" \
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    python HINT/learn_phaseI.py \
      2>&1 | tee "../../results/multiseed/clinicalbert/training_seed${seed}.log"
    cp results/nctid2predict.pkl \
      "../../results/multiseed/clinicalbert/predictions_seed${seed}.pkl"
    cd ../..

    python scripts/evaluate_hint_predictions.py \
      --phase I \
      --predictions "results/multiseed/clinicalbert/predictions_seed${seed}.pkl" \
      --output "results/multiseed/clinicalbert/evaluation_seed${seed}.json"

    cd vendor/hint
done

echo "clinicalbert seeds 1–5 completed successfully."
