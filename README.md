# Murshid804 — Predicting Clinical Trial Outcomes by Integrating Multiscale Biology and Protocols with an Adapted Language Model

**[Interactive Project Page](https://rizwanqureshi123.github.io/Murshid804/)** · **[Manuscript Draft](manuscript/paper.md)** · **[LaTeX Source](manuscript/main.tex)** · **[Authors & Citation](AUTHORS.md)**

**Authors:** Rizwan Qureshi$^{1,2,*,\dagger}$ (MGH / MIT), Amgad Muneer$^{3,\dagger}$ (MD Anderson), Aizan Zafar$^{4}$ (UCF), Sheheryar Khan$^{5}$ (COMSATS), & Jia Wu$^{3,6,7,*}$ (MD Anderson)  
<sub>$^{1}$Pediatric Surgical Research Laboratories, Massachusetts General Hospital, Boston, MA, USA · $^{2}$PRISM (Precision, Sex-Based Medicine), Massachusetts Institute of Technology (MIT), Cambridge, MA, USA · $^{3}$Department of Imaging Physics, $^{6}$Institute for Data Science in Oncology, $^{7}$Department of Thoracic/Head and Neck Medical Oncology, The University of Texas MD Anderson Cancer Center, Houston, TX, USA · $^{4}$University of Central Florida, Orlando, FL, USA · $^{5}$Department of Electrical Engineering, COMSATS University Islamabad, Pakistan · $^{\dagger}$Equal contribution · $^{*}$Corresponding authors (`rqureshi3@mgh.harvard.edu`; `JWu11@mdanderson.org`)</sub>

An open-source, reproducible extension of **HINT** (*Hierarchical Interaction Network for Clinical-Trial-Outcome Predictions*, Fu et al., *Patterns* 2022, [PMC9024011](https://pmc.ncbi.nlm.nih.gov/articles/PMC9024011/)) evaluated across all three clinical trial phases (**TOP `N = 12,477`**; **`3,427`** held-out test trials) and an uncontaminated **2021–2025 prospective cohort (`N = 322`, `0%` overlap with TOP)**:

1. **Protein Target Modality (`Protein-HINT v2`):** Maps trial drugs to protein targets via batched ChEMBL + UniProt lookups, embeds sequences with **ESM-2** (`facebook/esm2_t12_35M_UR50D`, train-only SVD `480 → 32`), adds exact **leave-one-out (LOO)** empirical-Bayes target priors, and fuses them via a zero-initialized gated residual onto HINT's 13-node interaction graph.
2. **5-Scale Multiscale Biology + Scale 5+ Strictly Pre-Start Protocol (`Stage 3A`):** Integrates five orthogonal biological scales — **Scale 1** (Molecular ADMET/RDKit/Morgan), **Scale 2** (Target Protein ESM-2 + LOO priors), **Scale 3** (Reactome Pathways + STRING PPI), **Scale 4** (Open Targets Organ Safety Liabilities + gnomAD LoF constraint), and **Scale 5 / 5+** (Open Targets Target–Disease Genetics + ICD-10 LOO priors + 20 strictly pre-start ClinicalTrials.gov v2 protocol design features + PubMedBERT protocol SVD) — into a calibrated hybrid ensemble.
3. **Domain-Adapted Open-Source System One (`Stage 3B`, LoRA `Clinical-Kev-4B`, \$0 API cost):** LoRA fine-tunes `jaredpalmer/kev-4b` (prefill-only Qwen3.5-4B pointer head, Apache 2.0) strictly on pre-2014 TOP training trials (`0` test or prospective overlap), fits all calibration and 5-scale stacking weights strictly on clean non-overlapping validation trials (excluding all `106` cross-phase-exposed validation NCT IDs), and delivers state-of-the-art discrimination, calibration (`0.0182` Phase II ECE), biological failure-scale attribution, and confidence-gated clinical triage (`95.69%` Phase III accuracy on top `22.2%`, `92.39%` on `51.6%`).
4. **Validated Automated Prospective Labeling (`Stage 4`, 2021–2025) & Dual-Process Copilot (`System 1 + System 2`):** Tiered ClinicalTrials.gov v2 + PubMed NCT-ID + `Kev-4B` adjudication + right-censoring pipeline validated blindly against IQVIA ground truth (**`95.60%` accuracy / Cohen's $\kappa = 0.8484$**), accompanied by a 100% blinded 295-trial human adjudication kit (`scripts/exp3_blinded_adjudication_kit.py`) and a grounded natural-language reasoning & Q&A interface (`scripts/murshid804_copilot.py`).

---

## Verified Benchmark Results (TOP Phases I–III, `N = 3,427` Test Trials)

> **Methodological Note:** Upstream `HINT` (`vendor/hint/HINT/model.py`, lines 98–100) binarizes predictions *before* calling `average_precision_score()`, deflating published PR-AUC (`*`). All Murshid804 PR-AUC values report true continuous Average Precision. Zero-leakage audit verified `0` NCT-ID overlap between `clinical_kev_train.jsonl` and all TOP test and 2021–2025 prospective splits, and all 5-Scale Stack numbers below are fitted strictly on clean validation splits excluding all `106` cross-phase-exposed validation NCT IDs (`75` Ph I, `395` Ph II, `331` Ph III; Experiment 1).

| Phase (Test $N$, Prev. $\pi$) | Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| **Phase I** (`627`, `0.553`) | Published HINT (*Patterns* 2022) | `0.567*` | `0.576` | `0.665` | — | — |
| | Base Zero-Shot `Kev-4B` | `0.6003` | `0.5657` | `0.7120` | `0.2718` | `0.1599` |
| | Protein-HINT v2 (5-seed ens) | `0.6533` | `0.5920` | `0.6788` | `0.2427` | `0.0498` |
| | LoRA `Clinical-Kev-4B` (Zero-Shot) | `0.6650` | `0.6560` | **`0.7159`** | `0.3180` | `0.2941` |
| | Murshid804 LOO Hybrid (Scales 1–5+) | **`0.7150`** | `0.6808` | `0.7105` | `0.2242` | **`0.0283`** |
| | **Murshid804 + LoRA `Clinical-Kev-4B` Stack (Clean Val)** | `0.7079` | **`0.6852`** | `0.7139` | **`0.2220`** | `0.0385` |
| **Phase II** (`1,654`, `0.555`) | Published HINT (*Patterns* 2022) | — | `0.645` | `0.620` | — | — |
| | Base Zero-Shot `Kev-4B` | `0.6203` | `0.5861` | **`0.7192`** | `0.2705` | `0.1719` |
| | Protein-HINT v2 (5-seed ens) | `0.6977` | `0.6501` | `0.6589` | `0.2314` | `0.0300` |
| | LoRA `Clinical-Kev-4B` (Zero-Shot) | `0.7429` | `0.7002` | `0.7184` | `0.3114` | `0.2884` |
| | Murshid804 LOO Hybrid (Scales 1–5+) | `0.7609` | `0.7082` | `0.6863` | `0.2161` | `0.0331` |
| | **Murshid804 + LoRA `Clinical-Kev-4B` Stack (Clean Val)** | **`0.7908`** | **`0.7476`** | `0.7141` | **`0.2021`** | **`0.0182`** |
| **Phase III** (`1,146`, `0.750`) | Published HINT (*Patterns* 2022) | — | `0.723` | `0.847` | — | — |
| | Base Zero-Shot `Kev-4B` | `0.8080` | `0.6130` | `0.8190` | `0.2240` | `0.1450` |
| | Protein-HINT v2 (5-seed ens) | `0.8820` | `0.7270` | `0.8312` | `0.1727` | `0.0740` |
| | LoRA `Clinical-Kev-4B` (Zero-Shot) | `0.9085` | `0.7885` | `0.8580` | `0.1817` | `0.1383` |
| | Murshid804 LOO Hybrid (Scales 1–5+) | `0.8930` | `0.7547` | `0.8423` | `0.1643` | `0.0684` |
| | **Murshid804 + LoRA `Clinical-Kev-4B` Stack (Clean Val)** | **`0.9231`** | **`0.8234`** | **`0.8764`** | **`0.1379`** | **`0.0353`** |

- **Exact Paired DeLong Significance:**
  - Biological Scales 2–5 over Mol+Clinical (Phase II, LOO): **`+0.0106` ROC-AUC (`p = 0.0325*`)**; strictly **time-invariant biology** (dropping Open Targets `tractability`) preserves or exceeds performance across all phases (`0.5889` Ph I, `0.6476` Ph II, `0.7085` Ph III).
  - Standalone LoRA `Clinical-Kev-4B` vs. Base Zero-Shot `Kev-4B`: **`+0.0904` (`p = 1.18e-4`)** Ph I · **`+0.1141` (`p = 1.65e-16`)** Ph II · **`+0.1755` (`p = 8.55e-22`)** Ph III.
  - Clean-Val 5-Scale Stack vs. Base Zero-Shot `Kev-4B`: **`+0.1195` (`p = 5.39e-6`)** Ph I · **`+0.1614` (`p = 2.72e-24`)** Ph II · **`+0.2104` (`p = 2.54e-28`)** Ph III.
  - Clean-Val 5-Scale Stack vs. Stage 3A Hybrid: **`+0.0394` (`p = 1.01e-10`)** Ph II · **`+0.0687` (`p = 7.00e-12`)** Ph III.
- **Confidence-Gated Clinical Triage (Phase III, Clean Val Stack):** **`95.69%` accuracy (`F1 = 0.9780`, Brier `0.0421`)** on top `22.2%` (`255/1,146`); **`92.39%` accuracy (`F1 = 0.9604`)** on `51.6%` (`591/1,146`); **`89.26%` accuracy** on `67.5%` (`773/1,146`).

---

## Reviewer Stress-Test Audits (Protocol Mutability, Trial-IDs, Cold-Start & Biological Generalization)

| Robustness Config (Clean Val + Retrained Stage 3A) | Phase I AUROC / AP / ECE | Phase II AUROC / AP / ECE | Phase III AUROC / AP / ECE |
|---|---:|---:|---:|
| **A.** Original Murshid804 (Full Protocol + NCT ID) | `0.6852 / 0.7079 / 0.0385` | `0.7476 / 0.7908 / 0.0182` | `0.8234 / 0.9231 / 0.0353` |
| **B.** Exclude Time-Dependent Protocol Fields | `0.6786 / 0.7039 / 0.0313` | `0.7355 / 0.7843 / 0.0282` | `0.8103 / 0.9156 / 0.0349` |
| **C.** Exclude Explicit Trial IDs (No NCT ID) | **`0.6865 / 0.7108 / 0.0233`** | `0.7376 / 0.7878 / 0.0360` | `0.8159 / 0.9194 / 0.0342` |
| **D. Exclude Both (Immutable Proto + No NCT ID)** | **`0.6733 / 0.7027 / 0.0355`** | **`0.7249 / 0.7808 / 0.0479`** | **`0.8047 / 0.9132 / 0.0271`** |
| **B0.** Zero CT.gov Protocol + No NCT ID (Pure TOP+Bio) | `0.6304 / 0.6643 / 0.0748` | `0.6731 / 0.7360 / 0.0439` | `0.7747 / 0.9079 / 0.0416` |
| **E1.** Strict De-ID (No NCT, Drugs→`[DRUG_k]`, No Title/Summary/Sponsor) | `0.6495 / 0.6826 / 0.0363` | `0.6964 / 0.7471 / 0.0615` (`+0.0131`, `p=0.0011`) | `0.7629 / 0.9003 / 0.0471` (`+0.0175`, `p=0.0056`) |
| **E2.** Strict De-ID + Masked Targets (E1 + Targets→`[TARGET_k]`) | `0.6461 / 0.6842 / 0.0471` | `0.6965 / 0.7467 / 0.0640` (`+0.0132`, `p=0.0012`) | `0.7689 / 0.9032 / 0.0436` (`+0.0235`, `p=0.00043`) |

- **LLM Temporal Contamination vs. Leakage-Free Reasoning Convergence (Experiments 8 & 9):** Masking entity names on pre-cutoff TOP Phase III drops standalone `Clinical-Kev-4B` from `0.7885 → 0.6529`, while on a strictly **post-`Qwen3.5-4B`-release** cohort (`2026-03-01` to `2026-12-31`, Tier-1 objective CT.gov v2 outcomes only, `0%` TOP overlap, `0%` LLM self-labeling; Phase II `N=122`, Phase III `N=107`), standalone `Clinical-Kev-4B` scores **`0.6601`** (standard) and **`0.6534`** (de-identified) in Phase III — converging with TOP Config E1 (`0.6529`) and lifting frozen Phase III tabular AUROC from `0.6101 → 0.6705` (standard) and **`0.6903`** (de-identified; completed p-value only `N=95`: `0.6210 → 0.6695`).

- **Strict Cold-Start Unseen Molecules & Targets (Full Stack):** Unseen pre-2014 drugs (`N=217`, 0% SMILES overlap): **`0.7897` ROC-AUC** (`p = 2.04e-6***`); unseen pre-2014 targets (`N=112`, 0% UniProt overlap): **`0.7691` ROC-AUC** (Phase III **`0.8692`**).
- **Stratified Biological Generalization (`GBDT Scales 1–5` vs. `Scale 1+5`, Experiment 4):** Largest biological gains on **Phase II Unseen Protein Targets** (`N=54`, **`+0.1221` ROC-AUC**, `p = 0.0491*`), **Phase II Mapped Targets** (`N=105`, **`+0.0561`**, `p = 0.00031***`), and **Non-Oncology** (`N=2,274`, `+0.0093`, `p = 0.0326*`), with a near-zero negative control on unmapped targets (`+0.0020`, `p = 0.552` ns) and transparent reporting of unfavorable tabular-only strata (Phase I unseen drugs `N=48`, `-0.1699`; Phase III oncology `N=201`, `-0.0386` ns, where the full stack recovers to `0.7324` and `0.7969`).
- **Decision Curve Analysis & Within-Design Stratification:** Phase II Net Benefit **`+0.1910`** at `p_t=0.60` (`+20.2` futile trials avoided/100); Phase III Net Benefit **`+0.3717`** at `p_t=0.75` (`+12.4` avoided/100); strong discrimination within every design stratum (`0.7973` RCT, `0.7307` Single-Arm, `0.7996` Blinded, `0.7516` Open-Label, `0.8080` Controlled, `0.8166` Multinational; all `p <= 1e-10`).

---

## Oncology Deep-Dive (`N = 1,153` Held-Out Cancer Trials) & Stage 4 Prospective 2021–2025

- **Oncology across Phases I–III:** Phase I **`0.6535`** (`n=303`), Phase II **`0.7062`** (`n=649`), Phase III **`0.7969`** (`n=201`); pooled **`0.7056`** ROC-AUC.
  - **Solid Tumors (`n=845`):** **`0.7006`** (`p = 3.46e-7***`) | **Hematologic (`n=308`):** **`0.7413`** (`p = 4.26e-4***`)
  - **Organ Subtypes:** Genitourinary **`0.8361`** (`n=68`), Breast **`0.7724`** (`p = 5.89e-4***`, `n=131`), Lung/Thoracic **`0.7166`** (`p = 0.0011**`, `n=172`), Combination Oncology **`0.7151`** (`p = 6.60e-10***`, `n=766`), Industry Oncology **`0.7435`** (`p = 9.24e-7***`), Academic/NIH Oncology **`0.6650`** (`p = 3.41e-4***`).
- **Blind Automated Labeler Audit (`N = 627` IQVIA Phase I):** Tier 1 **`95.49%` acc ($\kappa = 0.8475$)**, Tier 2 local `Kev-4B` **`95.92%` acc ($\kappa = 0.8506$)**, Combined **`95.60%` acc (`174/182`, $\kappa = 0.8484$)**.
- **Uncontaminated Prospective 2021–2025 Generalization (`N = 322` records / `295` unique trials, `0%` TOP overlap, frozen pre-2014 models):**

| Prospective 2021–2025 Cohort | Base Zero-Shot `Kev-4B` | Mol + Clinical | Grounded 5-Scale Bio | LoRA `Clinical-Kev-4B` (ZS) | **Murshid804 + LoRA `Clinical-Kev-4B` Stack** |
|---|---:|---:|---:|---:|---:|
| **Phase II (`N = 119`, $\pi = 0.269$)** | `0.4429` ROC | `0.6279` ROC | **`0.6458` ROC** (`p=0.0257*`) | `0.5242` ROC | **`0.6487` ROC / `0.4689` PR** |
| **Phase III (`N = 171`)** | `0.6159` ROC | `0.7001` ROC | `0.7024` ROC | `0.7209` ROC | **`0.7722` ROC / `0.7951` PR** |

---

## Quickstart

```bash
# 1. Install dependencies & run all 26 automated unit tests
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

# 4. Run reviewer stress tests (Experiments 1-4) & regenerate Nature figures + Overleaf .zip
python scripts/exp1_corrected_calibration_stacking.py --bootstrap 1000
python scripts/exp4_biological_generalization.py --bootstrap 1000
python scripts/run_deep_subgroup_audit.py
python scripts/generate_publication_package.py
```

---

## Repository Layout
- `src/murshid804/protein_mapping.py` & `protein_encode.py` — Batched ChEMBL/UniProt resolver + ESM-2 sequence embedder
- `src/murshid804/protein_hint_v2.py` — Lean 13-node `ProteinHINTv2Model` with SVD ESM-2, LOO target priors, zero-init residual, and 1D temperature scaling
- `src/murshid804/multiscale_bio.py` & `multiscale_hybrid.py` — Open Targets v4 + STRING DB v12 + Stage 3A leak-free LOO 5-scale hybrid
- `src/murshid804/protocol_enrichment.py` — Strictly pre-start ClinicalTrials.gov v2 protocol design + LOO sponsor priors (Scale 5+, supporting `full` / `immutable` / `none` modes)
- `src/murshid804/jev_classifier.py` — Local System One `Kev-4B` / `Clinical-Kev-4B` wrapper with SHA-256 content-hashed cache invalidation and `--omit-nctid` support
- `src/murshid804/reasoning_interface.py` — Dual-Process System 1 + System 2 grounded LLM reasoning & Q&A engine
- `src/murshid804/outcome_labeling.py` — Blindly validated ($\kappa = 0.8484$) CT.gov v2 + PubMed + `Kev-4B` outcome labeling & right-censoring
- `src/murshid804/stats_and_plots.py`, `subgroup_analysis.py`, `evaluation.py` — Exact Sun & Xu DeLong tests, paired bootstrap CIs, tie-safe AP, Oncology deep-dive, DCA, and selective triage
- `scripts/exp1_corrected_calibration_stacking.py` … `exp9_post_cutoff_2026_eval.py` — Reviewer stress-test & LLM leakage-audit suite (Experiments 1–9)
- `docs/index.html` — Live interactive GitHub Pages project site
- `manuscript/` — LaTeX (`main.tex`, `references.bib`) and Markdown (`paper.md`) publication manuscripts
- `tests/` — 30/30 automated unit tests (`python3 -m unittest discover -s tests -v`)

---

## Citation & Acknowledgements

```bibtex
@article{qureshi2026murshid804,
  title={Predicting clinical trial outcomes by integrating multiscale biology and protocols with an adapted language model},
  author={Qureshi, Rizwan and Muneer, Amgad and Zafar, Aizan and Khan, Sheheryar and Wu, Jia},
  year={2026},
  note={Murshid804 open-source repository: https://github.com/rizwanqureshi123/Murshid804}
}
```

The Cancer Prevention and Research Institute of Texas partially supported this work (RP240117).

---

## License & Third-Party Data Terms

- **Original Murshid804 code:** Licensed under the [Apache License 2.0](LICENSE).
- **Third-party benchmark data (`vendor/hint/`):** The Trial Outcome Prediction (TOP) benchmark files redistributed for reproducibility under `vendor/hint/` remain governed by the upstream HINT/TOP license (**Non-Commercial Use Only** — commercial use requires separate upstream authorization).
- **External public databases & pretrained models:** Full attribution and license terms for ClinicalTrials.gov v2, PubMed, ChEMBL, UniProtKB, Open Targets, Reactome, STRING, gnomAD, ESM-2, PubMedBERT, and Qwen3.5/Kev-4B are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
