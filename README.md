# Murshid804 — Multiscale Biological Reasoning & System One Decision Layer for Clinical Trial Outcome Prediction

An open-source, reproducible extension of **HINT** (*Hierarchical Interaction Network for Clinical-Trial-Outcome Predictions*, Fu et al., *Patterns* 2022, [PMC9024011](https://pmc.ncbi.nlm.nih.gov/articles/PMC9024011/)) introducing three core research contributions across all three clinical trial phases (**TOP `N = 12,477`**) and an uncontaminated **2021–2025 prospective cohort**:

1. **Protein Target Modality (`Protein-HINT v2`):** Maps trial drugs to protein targets via batched ChEMBL + UniProt lookups, embeds sequences with **ESM-2** (`facebook/esm2_t12_35M_UR50D`, train-only SVD `480 → 32`), adds leak-free Bayesian target priors, and fuses them via a zero-initialized gated residual onto HINT's 13-node interaction graph.
2. **5-Scale Multiscale Biological Reasoning (`Stage 3A`):** Integrates five orthogonal biological scales — **Scale 1** (Molecular ADMET/RDKit/Morgan), **Scale 2** (Target Protein ESM-2 + priors), **Scale 3** (Reactome Pathways + STRING PPI), **Scale 4** (Open Targets Organ Safety Liabilities + gnomAD LoF constraint), and **Scale 5** (Open Targets Target–Disease Genetics + Tractability + Clinical Protocol) — into a calibrated hybrid ensemble.
3. **Open-Source System One Decision Layer (`Stage 3B`, Local `Kev-4B`, \$0 API cost):** Stacks five decomposed biological-scale scores from local `jaredpalmer/kev-4b` (Apache 2.0) for improved discrimination, calibration, biological failure-scale attribution, and confidence-gated clinical triage (`PASS` / `FAIL` / `BORDERLINE_REVIEW`).
4. **Validated Automated Prospective Labeling (`Stage 4`, 2021–2025):** Tiered ClinicalTrials.gov v2 + PubMed NCT-ID + `Kev-4B` adjudication + right-censoring pipeline achieving **`95.60%` accuracy / Cohen's $\kappa = 0.8484$** (*Almost Perfect Agreement*) on blind held-out IQVIA ground truth.

---

## Verified Benchmark Results (TOP Phases I–III, `N = 3,427` Test Trials)

> **Methodological Note:** Upstream `HINT` (`vendor/hint/HINT/model.py`, lines 98–100) binarizes predictions *before* calling `average_precision_score()`, deflating published PR-AUC (`*`). All Murshid804 PR-AUC values report true continuous Average Precision.

| Phase (Test $N$, Prev. $\pi$) | Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| **Phase I** (`627`, `0.553`) | Published HINT (*Patterns* 2022) | `0.567*` | `0.576` | `0.665` | — | — |
| | Reproduced Stock HINT | `0.579*` | `0.5813` | `0.5983` | — | — |
| | PubMedBERT HINT (5-seed mean) | `0.6472` | `0.5842` | `0.6645` | `0.2508` | — |
| | Protein-HINT v2 (5-seed ens) | **`0.6533`** | `0.5920` | `0.6788` | `0.2427` | `0.0498` |
| | Murshid804 Hybrid (`v2` + 5-Scale) | `0.6490` | `0.5983` | `0.6790` | **`0.2416`** | **`0.0489`** |
| | **Murshid804 + 5-Scale `Kev-4B` Stack** | `0.6460` | **`0.6031`** | **`0.6824`** | `0.2418` | `0.0543` |
| **Phase II** (`1,654`, `0.555`) | Published HINT (*Patterns* 2022) | — | `0.645` | `0.620` | — | — |
| | Reproduced Stock HINT | `0.611*` | `0.6231` | `0.6368` | — | — |
| | Protein-HINT v2 (5-seed ens) | `0.6977` | `0.6501` | **`0.6589`** | `0.2314` | **`0.0300`** |
| | Murshid804 Hybrid (`v2` + 5-Scale) | `0.7079` | `0.6505` | `0.6350` | **`0.2303`** | `0.0364` |
| | **Murshid804 + 5-Scale `Kev-4B` Stack** | **`0.7106`** | **`0.6523`** | `0.6204` | `0.2316` | `0.0586` |
| **Phase III** (`1,146`, `0.750`) | Published HINT (*Patterns* 2022) | — | `0.723` | `0.847` | — | — |
| | Reproduced Stock HINT | `0.797*` | `0.6877` | `0.8111` | — | — |
| | Protein-HINT v2 (5-seed ens) | `0.8820` | `0.7270` | `0.8312` | `0.1727` | `0.0740` |
| | Murshid804 Hybrid (`v2` + 5-Scale) | `0.8794` | `0.7241` | `0.8320` | `0.1721` | `0.0757` |
| | **Murshid804 + 5-Scale `Kev-4B` Stack** | **`0.8879`** | **`0.7423`** | **`0.8398`** | **`0.1658`** | **`0.0525`** |

### Stage 4: Blind Labeler Audit & Uncontaminated Prospective 2021–2025 Validation

- **Blind Automated Labeler Validation (`N = 627` held-out IQVIA Phase I trials):**
  - Tier 1 Deterministic: **`95.49%` accuracy**, `91.30%` precision, **Cohen's $\kappa = 0.8475$** (`133` trials)
  - Tier 2 Local `Kev-4B`: **`95.92%` accuracy**, `87.50%` precision, **Cohen's $\kappa = 0.8506$** (`49` ambiguous trials)
  - Combined: **`95.60%` accuracy (`174/182`)**, **Cohen's $\kappa = 0.8484$**
- **Uncontaminated Prospective Phase II Cohort (`2021–2025`, `N = 119` labeled from `1,200` CT.gov v2 trials; 0% overlap with TOP; frozen pre-2014 models):**

| Frozen Pre-2014 Model Evaluated on 2021–2025 Phase II ($\pi = 0.269$) | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier |
|---|---:|---:|---:|---:|
| Zero-Shot LLM (`Kev-4B`) | `0.3014` | `0.4429` | `0.3830` | `0.3715` |
| Standard Mol + Clinical (`GBDT Scale 1+5`) | `0.4351` | `0.6279` | `0.4545` | `0.2433` |
| + Protein Target (`GBDT + Scale 2 ESM-2`) | `0.4436` | `0.6268` | `0.4444` | `0.2534` |
| **Murshid804 All 5 Biological Scales (`GBDT Scales 1–5`)** | **`0.4538`** | **`0.6458`** | `0.4565` | `0.2461` |
| **Murshid804 + 5-Scale `Kev-4B` Stack** | `0.4498` | `0.6239` | **`0.4634`** | **`0.2373`** |

---

## Quickstart (Pop!_OS & Collaborators)

### 1. Install Dependencies
```bash
git clone https://github.com/rizwanqureshi123/Murshid804.git
cd Murshid804
pip install -r requirements_murshid804.txt
```

### 2. Run Full Multiphase Benchmark (Stages 1–3A: PubMedBERT + ESM-2 + Open Targets/STRING + 5-Seed v2 + Hybrid)
```bash
bash scripts/run_multiphase_benchmark.sh II
bash scripts/run_multiphase_benchmark.sh III
```

### 3. Run Local Open-Source `Kev-4B` Decision Layer (Stage 3B, \$0 API Cost)
```bash
# Terminal 1 (starts local Kev-4B server on GPU, port 8009):
bash scripts/setup_and_run_local_kev.sh serve

# Terminal 2 (evaluates Phases I, II, III):
PHASE=I bash scripts/setup_and_run_local_kev.sh eval
PHASE=II bash scripts/setup_and_run_local_kev.sh eval
PHASE=III bash scripts/setup_and_run_local_kev.sh eval
```

### 4. Run Stage 4: Download, Label & Prospectively Evaluate 2021–2025 Trials
```bash
# Download fresh post-2021 Phase II trials (0% overlap with TOP)
python scripts/download_extended_ctgov.py --phase II --start-date 2021-01-01 --end-date 2025-12-31 --max-trials 1200 --require-smiles

# Auto-label with Tier-1 + PubMed NCT-ID search + local Kev-4B
python scripts/label_extended_trials.py \
  --input-csv results/extended_cohort/phase_II_extended_raw.csv \
  --search-pubmed-nct --fetch-pubmed --adjudicate-with-kev \
  --min-kev-confidence 0.70 --provider local --base-url http://127.0.0.1:8009 --model kev-latest \
  --output-dir results/extended_labeled/phase_II_2021_2025

# Evaluate frozen pre-2014 Murshid804 + 5-Scale Kev-4B prospectively
python scripts/run_stage4_prospective_eval.py \
  --phase II --prospective-csv results/extended_labeled/phase_II_2021_2025/labeled_for_eval.csv \
  --device cuda --kev-base-url http://127.0.0.1:8009 --kev-model kev-latest
```

---

## Repository Layout
- `src/murshid804/protein_mapping.py` — Batched ChEMBL + UniProt drug→target mapper
- `src/murshid804/protein_encode.py` — ESM-2 sequence embedder & cross-modal imputation
- `src/murshid804/protein_hint_v2.py` — Lean 13-node `ProteinHINTv2Model` with SVD ESM-2, Bayesian priors, zero-init residual, and 1D temperature scaling
- `src/murshid804/multiscale_bio.py` — Open Targets v4 GraphQL + STRING DB PPI fetcher (Scales 3–5)
- `src/murshid804/multiscale_hybrid.py` — Stage 3A leak-free 5-scale biological feature extractor & signal aggregator
- `src/murshid804/jev_classifier.py` — System One decision layer (`local` Kev/Clef, TypeSafe, OpenRouter) + 5-scale biological dossiers
- `src/murshid804/outcome_labeling.py` — Tiered CT.gov v2 + PubMed + `Kev-4B` outcome labeling, censoring, and blind validation metrics
- `src/murshid804/evaluation.py` — PR-AUC, ROC-AUC, F1, Brier, ECE, 1000× bootstrap CIs, and selective triage curves
- `scripts/` — End-to-end runnable CLI & benchmark scripts
- `tests/` — Verification suite (`python3 -m unittest discover -s tests`)
