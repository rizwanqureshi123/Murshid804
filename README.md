# Murshid804 — Protein-HINT + TypeSafe Jev Clinical Trial Outcome Prediction

An extension of **HINT** (*Hierarchical Interaction Network for Clinical-Trial-Outcome Predictions*, Fu et al., *Patterns* 2022, [PMC9024011](https://pmc.ncbi.nlm.nih.gov/articles/PMC9024011/)) that introduces two core research novelties:

1. **Protein Dimension (`Protein-HINT`):** Expands HINT's 13-node interaction graph to **16 nodes** by adding a target-protein modality (mapped from trial drugs via ChEMBL + UniProt and embedded with **ESM-2**), explicit **Drug–Target Interaction (`DTI`)** and **Target–Disease (`protein_disease`)** Highway nodes, cross-modal missing-protein imputation, and validation-fitted temperature scaling.
2. **TypeSafe Jev Decision Layer (`System One`):** Layers **TypeSafe AI's Jev** structured decision classifier (`Noul`, `Choice`, `Score`) on top of `Protein-HINT`'s calibrated probabilities and graph attention signals for pass/fail decision-making, risk attribution, validation-fitted hybrid fusion, and confidence-gated triage (`PASS` / `FAIL` / `BORDERLINE_REVIEW`).

---

## Baseline Reproduction (Phase I, 5 Seeds)

Already reproduced in `results/phaseI_text_encoder_comparison.md`:

| Metric | BioBERT | Clinical-BERT | PubMedBERT | Published HINT | Baseline |
|---|---:|---:|---:|---:|---:|
| PR-AUC | `0.6429 ± 0.0104` | `0.6431 ± 0.0090` | **`0.6472 ± 0.0091`** | `0.567 ± 0.010` | `0.5534` prevalence |
| ROC-AUC | `0.5775 ± 0.0173` | `0.5770 ± 0.0093` | **`0.5842 ± 0.0116`** | `0.576 ± 0.008` | `0.5000` random |
| F1 @ 0.5 | `0.6591 ± 0.0143` | `0.6523 ± 0.0154` | `0.6645 ± 0.0262` | `0.665 ± 0.010` | `0.7125` all-positive |
| Brier score | `0.2496 ± 0.0056` | `0.2487 ± 0.0038` | `0.2508 ± 0.0067` | Not reported | `0.2471` constant |

---

## Architecture Overview

```
Drug SMILES ──► MPNN (ADMET-pretrained) ──┬──► A, D, M, E, T ──► PK ─────────────┐
                                          ├──► DTI (mol ⊙ prot) ─────────────────┼──► final ──► Temperature-Scaled p_HINT
Target Protein ──► ESM-2 + Imputation ────┼──► protein_disease (prot ⊙ dis) ──┐  │                 │
Disease ICD-10 ──► GRAM Hierarchy ────────┼──► risk_disease ──────────────────┼──► augment_inter ──┘
Eligibility Text ─► PubMedBERT ───────────┴──► 4-modal INTERACTION ───────────┘                    │
                                                                                                   ▼
Trial Context + Target Proteins + Protein-HINT Signals ──► TypeSafe Jev (System One) ──► PASS / FAIL / BORDERLINE_REVIEW
```

---

## Quickstart (Pop!_OS & Collaborators)

### 1. Clone & Install
```bash
git clone https://github.com/rizwanqureshi123/Murshid804.git
cd Murshid804
# Activate your Python 3.12 + PyTorch + RDKit environment, then install extras:
pip install -r requirements_murshid804.txt
```

### 2. Build Text Embeddings (if not already cached locally)
```bash
python scripts/build_phase1_pubmedbert_embeddings.py
```

### 3. Build Protein Target Embeddings (ChEMBL + UniProt + ESM-2)
```bash
python scripts/build_protein_embeddings.py \
  --phase I \
  --esm-model facebook/esm2_t12_35M_UR50D \
  --device cuda
```
- Caches all ChEMBL/UniProt lookups incrementally under `results/protein_cache/` so interrupted runs resume automatically.
- Supports custom/biologic protein mappings via `--custom-protein-map path/to/targets.tsv`.
- Supports extended-timeline splits via `--data-dir path/to/extended_splits`.

### 4. Train & Evaluate Protein-HINT (Single Seed or 5-Seed)
```bash
# Single seed (CPU is typically faster for HINT's per-molecule sequential MPNN; pass --device cuda to use GPU)
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python scripts/train_protein_hint.py \
  --phase I \
  --seed 1 \
  --epochs 10 \
  --device cpu

# 5-seed benchmark
chmod +x scripts/run_phase1_protein_hint_multiseed.sh
PHASE=I DEVICE=cpu bash scripts/run_phase1_protein_hint_multiseed.sh
```

### 5. Run the TypeSafe Jev Decision Layer
Set either `TYPESAFE_API_KEY` (direct TypeSafe API) or `OPENROUTER_API_KEY` (`--provider openrouter`), then run:

```bash
export TYPESAFE_API_KEY="your-key-here"

python scripts/run_jev_decision_layer.py \
  --phase I \
  --provider typesafe \
  --model jev-latest \
  --valid-signals results/multiseed/protein_hint_phase_I/valid_signals_seed1.json \
  --test-signals results/multiseed/protein_hint_phase_I/test_signals_seed1.json
```

To verify the entire Jev + fusion + triage pipeline offline with zero API calls first:
```bash
python scripts/run_jev_decision_layer.py --phase I --dry-run --limit 50
```

---

## Repository Layout
- `src/murshid804/protein_mapping.py` — Drug name/InChIKey → ChEMBL → UniProt target mapper
- `src/murshid804/protein_encode.py` — ESM-2 sequence embedder & `ProteinEmbeddingEncoder` (with cross-modal imputation)
- `src/murshid804/protein_hint_model.py` — 16-node `ProteinHINTModel` + temperature scaling + signal exporter
- `src/murshid804/jev_classifier.py` — TypeSafe AI Jev System One wrapper, response cache, and validation-fitted fusion
- `src/murshid804/evaluation.py` — PR-AUC, ROC-AUC, F1, Brier, ECE, 1000× bootstrap CIs, and selective triage curves
- `scripts/` — End-to-end runnable CLI scripts & multi-seed runners
- `tests/` — Verification suite (`python3 -m unittest discover -s tests`)
