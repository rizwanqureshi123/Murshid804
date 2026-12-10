# Murshid804 — Multiscale Biological Reasoning & Calibrated System One Decision Models for Clinical Trial Outcome Prediction

**[Interactive Project Page](https://rizwanqureshi123.github.io/Murshid804/)** · **[Manuscript Draft](manuscript/paper.md)** · **[LaTeX Source](manuscript/main.tex)** · **[Authors & Citation](AUTHORS.md)**

**Authors:** Rizwan Qureshi¹ (MIT) & Amgad Muneer² (The University of Texas MD Anderson Cancer Center)

An open-source, reproducible extension of **HINT** (*Hierarchical Interaction Network for Clinical-Trial-Outcome Predictions*, Fu et al., *Patterns* 2022, [PMC9024011](https://pmc.ncbi.nlm.nih.gov/articles/PMC9024011/)) evaluated across all three clinical trial phases (**TOP `N = 12,477`**; **`3,427`** held-out test trials) and an uncontaminated **2021–2025 prospective cohort (`N = 322`, `0%` overlap with TOP)**:

1. **Protein Target Modality (`Protein-HINT v2`):** Maps trial drugs to protein targets via batched ChEMBL + UniProt lookups, embeds sequences with **ESM-2** (`facebook/esm2_t12_35M_UR50D`, train-only SVD `480 → 32`), adds exact **leave-one-out (LOO)** empirical-Bayes target priors, and fuses them via a zero-initialized gated residual onto HINT's 13-node interaction graph.
2. **5-Scale Multiscale Biology + Scale 5+ Strictly Pre-Start Protocol (`Stage 3A`):** Integrates five orthogonal biological scales — **Scale 1** (Molecular ADMET/RDKit/Morgan), **Scale 2** (Target Protein ESM-2 + LOO priors), **Scale 3** (Reactome Pathways + STRING PPI), **Scale 4** (Open Targets Organ Safety Liabilities + gnomAD LoF constraint), and **Scale 5 / 5+** (Open Targets Target–Disease Genetics + ICD-10 LOO priors + 20 strictly pre-start ClinicalTrials.gov v2 protocol design features + PubMedBERT protocol SVD) — into a calibrated hybrid ensemble.
3. **Domain-Adapted Open-Source System One (`Stage 3B`, LoRA `Clinical-Kev-4B`, \$0 API cost):** LoRA fine-tunes `jaredpalmer/kev-4b` (prefill-only Qwen3.5-4B pointer head, Apache 2.0) strictly on pre-2014 TOP training trials (`0` test or prospective overlap) and stacks five decomposed biological-scale scores for state-of-the-art discrimination, calibration (`0.0158` Phase II ECE), biological failure-scale attribution, and confidence-gated clinical triage (`93.43%` Phase III accuracy).
4. **Validated Automated Prospective Labeling (`Stage 4`, 2021–2025) & Dual-Process Copilot (`System 1 + System 2`):** Tiered ClinicalTrials.gov v2 + PubMed NCT-ID + `Kev-4B` adjudication + right-censoring pipeline validated blindly against IQVIA ground truth (**`95.60%` accuracy / Cohen's $\kappa = 0.8484$**), paired with a grounded natural-language reasoning & Q&A interface (`scripts/murshid804_copilot.py`).

---

## Verified Benchmark Results (TOP Phases I–III, `N = 3,427` Test Trials)

> **Methodological Note:** Upstream `HINT` (`vendor/hint/HINT/model.py`, lines 98–100) binarizes predictions *before* calling `average_precision_score()`, deflating published PR-AUC (`*`). All Murshid804 PR-AUC values report true continuous Average Precision. Zero-leakage audit verified `0` NCT-ID overlap between `clinical_kev_train.jsonl` and all TOP test and 2021–2025 prospective splits.

| Phase (Test $N$, Prev. $\pi$) | Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| **Phase I** (`627`, `0.553`) | Published HINT (*Patterns* 2022) | `0.567*` | `0.576` | `0.665` | — | — |
| | Base Zero-Shot `Kev-4B` | `0.6003` | `0.5657` | `0.7120` | `0.2718` | `0.1599` |
| | Protein-HINT v2 (5-seed ens) | `0.6533` | `0.5920` | `0.6788` | `0.2427` | `0.0498` |
| | LoRA `Clinical-Kev-4B` (Zero-Shot) | `0.6650` | `0.6560` | **`0.7159`** | `0.3180` | `0.2941` |
| | Murshid804 LOO Hybrid (Scales 1–5+) | `0.7150` | `0.6808` | `0.7105` | `0.2242` | **`0.0283`** |
| | **Murshid804 + LoRA `Clinical-Kev-4B` Stack** | **`0.7170`** | **`0.6939`** | `0.7128` | **`0.2204`** | `0.0454` |
| **Phase II** (`1,654`, `0.555`) | Published HINT (*Patterns* 2022) | — | `0.645` | `0.620` | — | — |
| | Base Zero-Shot `Kev-4B` | `0.6203` | `0.5861` | `0.7192` | `0.2705` | `0.1719` |
| | Protein-HINT v2 (5-seed ens) | `0.6977` | `0.6501` | `0.6589` | `0.2314` | `0.0300` |
| | LoRA `Clinical-Kev-4B` (Zero-Shot) | `0.7429` | `0.7002` | `0.7184` | `0.3114` | `0.2884` |
| | Murshid804 LOO Hybrid (Scales 1–5+) | `0.7609` | `0.7082` | `0.6863` | `0.2161` | `0.0331` |
| | **Murshid804 + LoRA `Clinical-Kev-4B` Stack** | **`0.7933`** | **`0.7514`** | **`0.7195`** | **`0.2007`** | **`0.0158`** |
| **Phase III** (`1,146`, `0.750`) | Published HINT (*Patterns* 2022) | — | `0.723` | `0.847` | — | — |
| | Base Zero-Shot `Kev-4B` | `0.8080` | `0.6130` | `0.8190` | `0.2240` | `0.1450` |
| | Protein-HINT v2 (5-seed ens) | `0.8820` | `0.7270` | `0.8312` | `0.1727` | `0.0740` |
| | LoRA `Clinical-Kev-4B` (Zero-Shot) | `0.9085` | `0.7885` | `0.8580` | `0.1817` | `0.1383` |
| | Murshid804 LOO Hybrid (Scales 1–5+) | `0.8930` | `0.7547` | `0.8423` | `0.1643` | `0.0684` |
| | **Murshid804 + LoRA `Clinical-Kev-4B` Stack** | **`0.9232`** | **`0.8239`** | **`0.8783`** | **`0.1373`** | **`0.0356`** |

- **Exact Paired DeLong Significance:**
  - Biological Scales 2–5 over Mol+Clinical (Phase II, LOO): **`+0.0106` ROC-AUC (`p = 0.0325*`)**; strictly **time-invariant biology** (dropping Open Targets `tractability`) preserves or exceeds performance across all phases (`0.5889` Ph I, `0.6476` Ph II, `0.7085` Ph III).
  - Standalone LoRA `Clinical-Kev-4B` vs. Base Zero-Shot `Kev-4B`: **`+0.0904` (`p = 1.18e-4`)** Ph I · **`+0.1141` (`p = 1.65e-16`)** Ph II · **`+0.1755` (`p = 8.55e-22`)** Ph III.
  - Full Stack vs. Base Zero-Shot `Kev-4B`: **`+0.1282` (`p = 2.94e-6`)** Ph I · **`+0.1653` (`p = 1.64e-25`)** Ph II · **`+0.2109` (`p = 3.04e-28`)** Ph III.
- **Confidence-Gated Clinical Triage (Phase III):** **`93.43%` accuracy (`F1 = 0.9660`, Brier `0.0719`)** on top `25.2%` (`289/1,146`); **`89.58%` accuracy** on `54.4%` (`624/1,146`).

---

## Oncology Deep-Dive (`N = 1,153` Held-Out Cancer Trials) & Stage 4 Prospective 2021–2025

- **Oncology across Phases I–III:** Phase I **`0.6535`** (`n=303`), Phase II **`0.7062`** (`n=649`), Phase III **`0.7969`** (`n=201`); pooled **`0.7056`** ROC-AUC.
  - **Solid Tumors (`n=845`):** **`0.7006`** (`p = 3.46e-7***`) | **Hematologic (`n=308`):** **`0.7413`** (`p = 4.26e-4***`)
  - **Organ Subtypes:** Genitourinary **`0.8361`** (`n=68`), Breast **`0.7724`** (`p = 5.89e-4***`, `n=131`), Lung/Thoracic **`0.7166`** (`p = 0.0011**`, `n=172`), Combination Oncology **`0.7151`** (`p = 6.60e-10***`, `n=766`), Industry Oncology **`0.7435`** (`p = 9.24e-7***`), Academic/NIH Oncology **`0.6650`** (`p = 3.41e-4***`).
- **Blind Automated Labeler Audit (`N = 627` IQVIA Phase I):** Tier 1 **`95.49%` acc ($\kappa = 0.8475$)**, Tier 2 local `Kev-4B` **`95.92%` acc ($\kappa = 0.8506$)**, Combined **`95.60%` acc (`174/182`, $\kappa = 0.8484$)**.
- **Uncontaminated Prospective 2021–2025 Generalization (`N = 322`, `0%` TOP overlap, frozen pre-2014 models):**

| Prospective 2021–2025 Cohort | Base Zero-Shot `Kev-4B` | Mol + Clinical | Grounded 5-Scale Bio | LoRA `Clinical-Kev-4B` (ZS) | **Murshid804 + LoRA `Clinical-Kev-4B` Stack** |
|---|---:|---:|---:|---:|---:|
| **Phase II (`N = 119`, $\pi = 0.269$)** | `0.4429` ROC | `0.6279` ROC | **`0.6458` ROC** (`p=0.0257*`) | `0.5242` ROC | **`0.6487` ROC / `0.4689` PR** |
| **Phase III (`N = 171`)** | `0.6159` ROC | `0.7001` ROC | `0.7024` ROC | `0.7209` ROC | **`0.7722` ROC / `0.7951` PR** |

---

## Quickstart

```bash
# 1. Install dependencies & run all 24 automated unit tests
pip install -r requirements_murshid804.txt
python3 -m unittest discover -s tests -v

# 2. Launch the Dual-Process (System 1 + System 2) Clinical Trial Copilot Web UI
python scripts/murshid804_copilot.py --serve --port 8080
# Or instant CLI grounded mechanistic report:
python scripts/murshid804_copilot.py --nctid NCT02488525

# 3. Train & evaluate LoRA Clinical-Kev-4B (local GPU, $0 API cost)
bash scripts/train_and_eval_clinical_kev.sh train
bash scripts/train_and_eval_clinical_kev.sh serve   # Terminal 1 (port 8010)
bash scripts/train_and_eval_clinical_kev.sh eval    # Terminal 2 (TOP I-III + Stage 4)

# 4. Generate all 6 Nature vector figures, DeLong & Oncology tables, and Overleaf .zip
python scripts/run_deep_subgroup_audit.py
python scripts/generate_publication_package.py
```

---

## Repository Layout
- `src/murshid804/protein_mapping.py` & `protein_encode.py` — Batched ChEMBL/UniProt resolver + ESM-2 sequence embedder
- `src/murshid804/protein_hint_v2.py` — Lean 13-node `ProteinHINTv2Model` with SVD ESM-2, LOO target priors, zero-init residual, and 1D temperature scaling
- `src/murshid804/multiscale_bio.py` & `multiscale_hybrid.py` — Open Targets v4 + STRING DB v12 + Stage 3A leak-free LOO 5-scale hybrid
- `src/murshid804/protocol_enrichment.py` — Strictly pre-start ClinicalTrials.gov v2 protocol design + LOO sponsor priors (Scale 5+)
- `src/murshid804/jev_classifier.py` — Local System One `Kev-4B` / `Clinical-Kev-4B` wrapper with SHA-256 content-hashed cache invalidation
- `src/murshid804/reasoning_interface.py` — Dual-Process System 1 + System 2 grounded LLM reasoning & Q&A engine
- `src/murshid804/outcome_labeling.py` — Blindly validated ($\kappa = 0.8484$) CT.gov v2 + PubMed + `Kev-4B` outcome labeling & right-censoring
- `src/murshid804/stats_and_plots.py`, `subgroup_analysis.py`, `evaluation.py` — Exact Sun & Xu DeLong tests, paired bootstrap CIs, tie-safe AP, Oncology deep-dive, and selective triage
- `docs/index.html` — Live interactive GitHub Pages project site
- `manuscript/` — LaTeX (`main.tex`, `references.bib`) and Markdown (`paper.md`) publication manuscripts
- `tests/` — 24/24 automated unit tests (`python3 -m unittest discover -s tests -v`)
