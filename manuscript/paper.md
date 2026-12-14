# Murshid804: Multiscale Biological Reasoning and Calibrated System One Decision Models for Prospective Clinical Trial Outcome Prediction

**Authors:** Rizwan Qureshi$^{1,*}$, Amgad Muneer$^{2}$, Aizan Zafar$^{3}$  
**Affiliations:** $^{1}$Massachusetts Institute of Technology (MIT), Cambridge, MA, USA; $^{2}$The University of Texas MD Anderson Cancer Center, Houston, TX, USA; $^{3}$University of Central Florida (UCF), Orlando, FL, USA  
**Target Venues:** *npj Digital Medicine* / *Nature Machine Intelligence*  
**Code & Benchmark Repository:** [https://github.com/rizwanqureshi123/Murshid804](https://github.com/rizwanqureshi123/Murshid804)

---

## Abstract

Nearly 90% of investigational drugs entering Phase I clinical trials fail to reach regulatory approval, driven predominantly by unvalidated biological targets, on-target organ toxicities, and suboptimal trial designs. Existing machine-learning predictors of clinical trial outcomes suffer from three fundamental limitations: they omit protein-target and systems-biology mechanisms, output opaque scalar probabilities without actionable failure-mode attribution or abstention, and are validated exclusively on retrospective pre-2021 cohorts vulnerable to large language model (LLM) temporal contamination. Here we present **Murshid804**, an open-source multiscale biological reasoning and calibrated System One decision framework evaluated across all three phases of the Trial Outcome Prediction (TOP) benchmark ($N = 12{,}477$ trials; $3{,}427$ held-out test trials) and an uncontaminated prospective **2021–2025** cohort ($N = 322$, $0\%$ overlap with TOP). Murshid804 integrates five orthogonal biological scales — molecular ADMET (Scale 1), ESM-2 protein target embeddings and leave-one-out empirical-Bayes target priors (Scale 2), Reactome pathways and STRING protein–protein interaction networks (Scale 3), Open Targets organ safety liabilities and gnomAD loss-of-function constraint (Scale 4), and target–disease genetic evidence combined with strictly pre-start ClinicalTrials.gov v2 protocol design (Scale 5/5+) — with a domain-adapted, open-source prefill-only System One decision model (LoRA `Clinical-Kev-4B`, trained strictly on pre-2014 TOP trials with zero test overlap). On TOP, Murshid804 + `Clinical-Kev-4B` achieves held-out ROC-AUC / PR-AUC of **0.6939 / 0.7170** (Phase I, $+11.79\%$ ROC-AUC over published HINT; DeLong $p = 2.94 \times 10^{-6}$ vs. base zero-shot LLM), **0.7514 / 0.7933** (Phase II, $+10.64\%$ over HINT, ECE = **0.0158**; DeLong $p = 1.64 \times 10^{-25}$ vs. base zero-shot LLM; $p = 0.0325$ for biological Scales 2–5 over Mol+Clinical), and **0.8239 / 0.9232** (Phase III, $+10.09\%$ over HINT, F1 = **0.8783**, Brier = **0.1373**; DeLong $p = 3.04 \times 10^{-28}$ vs. base zero-shot LLM; $p = 8.55 \times 10^{-22}$ for standalone LoRA vs. base `Kev-4B`), while confidence-gated clinical triage reaches **93.43% accuracy (F1 = 0.9660)** on the top 25.2% of Phase III trials and **89.58% accuracy** on 54.4% ($624/1{,}146$). To enable prospective validation without manual proprietary curation, we introduce a tiered automated outcome-labeling and right-censoring pipeline that achieves **95.60% accuracy** and **Cohen's $\kappa = 0.8484$** (*almost perfect agreement*) blindly against human-curated IQVIA labels. Under a 10+ year temporal shift from pre-2014 training to uncontaminated **2021–2025** readouts, base zero-shot `Kev-4B` collapses below chance in Phase II (ROC-AUC **0.4429**), whereas Murshid804 + `Clinical-Kev-4B` achieves **0.6487 ROC-AUC** in Phase II (DeLong $p = 0.0257$ for grounded 5-scale biology vs. base zero-shot LLM) and **0.7722 ROC-AUC / 0.7951 PR-AUC** in 2021–2025 Phase III (vs. **0.6159** base zero-shot LLM). These results demonstrate that mechanistic multiscale biology paired with domain-adapted, decomposed System One decision stacking delivers state-of-the-art, calibrated, and temporally robust clinical trial risk assessment.

---

## 1. Introduction

Clinical drug development remains one of the highest-risk endeavors in biomedical science, requiring 10–15 years and over \$2 billion per approved therapy, with phase-transition attrition concentrated in Phase II efficacy readouts and Phase I/III safety and operational failures. Over the past five years, multimodal deep learning methods — spearheaded by the Hierarchical Interaction Network for Clinical-Trial-Outcome Predictions (**HINT**, Fu et al., *Patterns* 2022) and the accompanying **Trial Outcome Prediction (TOP)** benchmark — demonstrated that joint modeling of drug chemical structures, disease ICD-10 hierarchies, and textual eligibility criteria can predict phase-level trial success above random chance.

However, four critical gaps limit the scientific reliability and clinical deployability of current trial outcome prediction (CTOP) systems:

1. **Missing Multiscale Mechanistic Biology:** Small-molecule SMILES strings and disease labels alone cannot capture whether a drug's protein target is genetically supported in human populations (which doubles clinical approval odds), whether inhibiting that target carries known organ-specific safety liabilities or evolutionary loss-of-function (LoF) intolerance, or whether the target sits in a redundant signaling pathway. Commercial platforms such as *inClinico* demonstrated the power of target-choice features, yet remain closed-source and non-reproducible.
2. **Evaluation Artifacts and Temporal Contamination in 2025–2026 Benchmarks:** During rigorous baseline reproduction, we identified a subtle evaluation bug in upstream HINT (`HINT/model.py`, lines 98–100), which binarizes continuous probabilities *before* computing `average_precision_score`, artificially deflating published PR-AUC. Simultaneously, recent 2025–2026 biomedical LLM approaches achieve strong retrospective scores on pre-2021 TOP trials, raising an urgent scientific question: *how much of zero-shot LLM performance reflects genuine mechanistic reasoning versus pretraining memorization of pre-2021 outcomes?*
3. **Scalar Black-Box Predictions Without Clinical Triage:** Pharmaceutical portfolio committees do not act on uncalibrated scalar probabilities alone. Actionable clinical decision support requires (i) well-calibrated uncertainty estimates, (ii) confidence-gated selective triage (`PASS` / `FAIL` / `BORDERLINE_REVIEW`) that automates high-confidence trials while deferring uncertain programs to human review, and (iii) mechanistic attribution identifying *which biological scale* drives failure risk.
4. **Absence of Validated Prospective Post-2021 Evaluation:** Extending TOP beyond 2021 is blocked by the lack of manual IQVIA-curated outcome labels and by severe right-censoring / early-termination bias (where ongoing trials or COVID-19 administrative stops are naively mislabeled as failures).

To resolve all four gaps simultaneously, we developed **Murshid804** (**Figure 1**), a fully open-source, zero-API-cost framework uniting:
- **Protein-HINT v2:** A leak-free residual graph neural network augmenting HINT's 13-node backbone with ESM-2 target protein embeddings (train-only SVD `480 → 32`) and empirical-Bayes target priors.
- **Five-Scale Multiscale Biological & Pre-Start Protocol Fusion (Stage 3A):** Combining molecular ADMET (Scale 1), target proteins (Scale 2), Reactome pathways and STRING PPI (Scale 3), Open Targets organ safety and gnomAD LoF constraint (Scale 4), and Open Targets target–disease genetics plus strictly pre-start ClinicalTrials.gov v2 protocol design (Scale 5/5+).
- **Decomposed System One Decision Layer (Stage 3B):** Leveraging open-source prefill-only `Kev-4B` (and domain-adapted LoRA `Clinical-Kev-4B`) to produce five orthogonal biological-scale scores, primary failure-scale attribution, and confidence-gated triage.
- **Blindly Validated Prospective Labeling & Censoring (Stage 4):** A reproducible 3-tier ClinicalTrials.gov v2 + PubMed NCT-ID + `Kev-4B` labeler audited blindly against IQVIA ground truth ($\kappa = 0.8484$) and deployed on uncontaminated **2021–2025** trials.

---

## 2. Results

### 2.1 Cross-Phase Performance on the TOP Benchmark (Phases I–III)

Holding the exact official TOP temporal splits fixed (training/validation completed before January 1, 2014; held-out test trials started after 2014: Phase I $n = 627$, Phase II $n = 1{,}654$, Phase III $n = 1{,}146$), Murshid804 consistently outperforms reproduced stock HINT, published HINT (*Patterns* 2022), zero-shot `Kev-4B`, and recent LLM question-ensemble baselines across all three phases (**Table 1**, **Figure 2**).

**Table 1. Cross-Phase Held-Out Performance on TOP ($N = 3{,}427$ Test Trials).** `*` denotes binarized PR-AUC from upstream HINT's evaluation script; all Murshid804 PR-AUC values are true continuous Average Precision.

| Phase (Test $N$, Prev. $\pi$) | Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| **Phase I** (`627`, `0.553`) | Published HINT (*Patterns* 2022) | `0.567*` | `0.576` | `0.665` | — | — |
| | Reproduced Stock HINT | `0.579*` | `0.5813` | `0.5983` | — | — |
| | Base Zero-Shot `Kev-4B` | `0.6003` | `0.5657` | `0.7120` | `0.2718` | `0.1599` |
| | Protein-HINT v2 (5-seed ensemble) | `0.6533` | `0.5920` | `0.6788` | `0.2427` | `0.0498` |
| | LoRA `Clinical-Kev-4B` (Zero-Shot) | `0.6650` | `0.6560` | **`0.7159`** | `0.3180` | `0.2941` |
| | Murshid804 LOO Hybrid (Scales 1–5+) | `0.7150` | `0.6808` | `0.7105` | `0.2242` | **`0.0283`** |
| | **Murshid804 + LoRA `Clinical-Kev-4B` 5-Scale Stack** | **`0.7170`** | **`0.6939`** | `0.7128` | **`0.2204`** | `0.0454` |
| **Phase II** (`1,654`, `0.555`) | Published HINT (*Patterns* 2022) | — | `0.645` | `0.620` | — | — |
| | Reproduced Stock HINT | `0.611*` | `0.6231` | `0.6368` | — | — |
| | Base Zero-Shot `Kev-4B` | `0.6203` | `0.5861` | `0.7192` | `0.2705` | `0.1719` |
| | Protein-HINT v2 (5-seed ensemble) | `0.6977` | `0.6501` | `0.6589` | `0.2314` | `0.0300` |
| | LoRA `Clinical-Kev-4B` (Zero-Shot) | `0.7429` | `0.7002` | `0.7184` | `0.3114` | `0.2884` |
| | Murshid804 LOO Hybrid (Scales 1–5+) | `0.7609` | `0.7082` | `0.6863` | `0.2161` | `0.0331` |
| | **Murshid804 + LoRA `Clinical-Kev-4B` 5-Scale Stack** | **`0.7933`** | **`0.7514`** | **`0.7195`** | **`0.2007`** | **`0.0158`** |
| **Phase III** (`1,146`, `0.750`) | Published HINT (*Patterns* 2022) | — | `0.723` | `0.847` | — | — |
| | Reproduced Stock HINT | `0.797*` | `0.6877` | `0.8111` | — | — |
| | Base Zero-Shot `Kev-4B` | `0.8080` | `0.6130` | `0.8190` | `0.2240` | `0.1450` |
| | Protein-HINT v2 (5-seed ensemble) | `0.8820` | `0.7270` | `0.8312` | `0.1727` | `0.0740` |
| | LoRA `Clinical-Kev-4B` (Zero-Shot) | `0.9085` | `0.7885` | `0.8580` | `0.1817` | `0.1383` |
| | Murshid804 LOO Hybrid (Scales 1–5+) | `0.8930` | `0.7547` | `0.8423` | `0.1643` | `0.0684` |
| | **Murshid804 + LoRA `Clinical-Kev-4B` 5-Scale Stack** | **`0.9232`** | **`0.8239`** | **`0.8783`** | **`0.1373`** | **`0.0356`** |

Exact paired DeLong tests and 1,000$\times$ bootstrap 95% confidence intervals confirm high statistical significance across all phases (with `0/3,427` test NCT-ID overlap verified against `clinical_kev_train.jsonl`):
- **Biological Scales 2–5 under LOO priors:** Adding multiscale biology over Molecular+Clinical alone achieves statistically significant Phase II improvement (**$\Delta\text{ROC-AUC} = +0.0106$**, `[+0.0009, +0.0203]`, DeLong **$p = 0.0325$**; $\Delta\text{PR-AUC} = +0.0154$).
- **Scale 5+ Pre-Start Protocol Enrichment:** Adds **$+0.0885$ ROC-AUC** ($p = 1.05 \times 10^{-4}$) in Phase I, **$+0.0577$** ($p = 1.92 \times 10^{-8}$) in Phase II, and **$+0.0281$** ($p = 0.0121$) in Phase III.
- **Domain-Adapted LoRA `Clinical-Kev-4B` vs. Base Zero-Shot `Kev-4B`:** Standalone LoRA fine-tuning adds **$+0.0904$ ROC-AUC** ($p = 1.18 \times 10^{-4}$) in Phase I, **$+0.1141$** ($p = 1.65 \times 10^{-16}$) in Phase II, and **$+0.1755$** ($p = 8.55 \times 10^{-22}$) in Phase III.
- **Full Murshid804 + LoRA `Clinical-Kev-4B` Stack vs. Base Zero-Shot `Kev-4B`:** **$+0.1282$** ($p = 2.94 \times 10^{-6}$) Phase I, **$+0.1653$** ($p = 1.64 \times 10^{-25}$) Phase II, and **$+0.2109$** ($p = 3.04 \times 10^{-28}$) Phase III.

### 2.2 Controlled Multiscale Biological Ablations & Architectural Insights

Isolating one modality at a time on Phase II ($N = 6{,}105$, the clinical proof-of-concept bottleneck) under exact LOO training priors confirms statistically significant multiscale gains (**Figure 3a**):
- Biological Scales 2–5 over Scale 1+5 (Mol + Clinical): **$\Delta\text{ROC-AUC} = +0.0106$ ($p = 0.0325$), $\Delta\text{PR-AUC} = +0.0154$**
- Murshid804 LOO Hybrid (Scales 1–5 + Scale 5+ Pre-Start Protocol): **`0.7609` PR-AUC / `0.7082` ROC-AUC / `0.0331` ECE**
- $+$ LoRA `Clinical-Kev-4B` 5-Scale Stack: **`0.7933` PR-AUC / `0.7514` ROC-AUC / `0.2007` Brier / `0.0158` ECE**

Validation permutation importance and cross-phase System One risk attribution corroborate established pharmaceutical biology (**Figure 3b**):
- **Emergent phase-specific pharmacology after LoRA fine-tuning:** While base `Kev-4B` attributed only `1/627` Phase I trials to molecular/PK toxicity, domain-adapted **`Clinical-Kev-4B`** automatically shifts primary Phase I risk attribution to **`scale1_molecular_pk_toxicity` (`276/627` trials, 44.0%)**, matching real early-phase human safety/PK/dose-limiting attrition.
- **Target & genetic biology remain top drivers:** `s2_target_rate_delta` and Open Targets `scale5_disease_genetic_match` rank among the top validation predictors across phases.
- **Critical Negative Architectural Findings:** Expanding HINT's graph from 13 to 16 nodes with 22 additional edge-attention Highway heads (`Protein-HINT v1`, Phase I ROC-AUC `0.5737`) or flat-concatenating sparse Scales 3–5 into the Phase I GNN MLP (`0.5712`) degraded generalization on small cohorts ($n = 1{,}044$). Decoupling lean zero-initialized residual protein fusion (`v2`), LOO tabular multiscale integration (`Stage 3A`), and decomposed 5-scale System One stacking (`Stage 3B`) resolved this overfitting completely.

### 2.3 Decomposed System One Decision Stacking, Calibration, and Clinical Triage

A central methodological finding of our study is that **how** a System One model is combined with specialized multimodal models determines whether it adds value:
- Across Phases I–II, single-scalar convex fusion received **`weight = 0.00`**, whereas stacking `Clinical-Kev-4B`'s **five decomposed biological-scale scores** (`Scale 1–5`) lifted ROC-AUC across **every phase** (`0.6808 → 0.6939` Phase I; `0.7082 → 0.7514` Phase II, ECE **`0.0158`**; `0.7547 → 0.8239` Phase III, Brier **`0.1373`**, ECE **`0.0356`**).

Confidence-gated selective triage demonstrates strong operational utility (**Figure 4a–b**):
- **Phase III:** Automating the top **25.2%** most confident trials (`289/1,146`) achieves **93.43% accuracy (F1 = 0.9660, Brier = 0.0719)**, while **54.4%** coverage (`624` trials) sustains **89.58% accuracy (F1 = 0.9450)** and **74.7%** coverage (`856` trials) sustains **83.53% accuracy**.
- **Phase I:** Automating **24.2%** (`152/627`) lifts accuracy from `65.6%` to **73.68% (F1 = 0.8473)**, reaching **80.0% accuracy (F1 = 0.8889)** at $\tau = 0.6$.

### 2.4 Therapeutic-Area Subgroup Stratification & Retrospective Case Studies

Stratifying held-out Phase III performance of **Murshid804 + LoRA `Clinical-Kev-4B`** across six ICD-10 pharmaceutical Therapeutic Areas confirms strong cross-indication generalization (**Figure 4c**):
- **Other / Rare (`n=70`):** **`0.8840` ROC-AUC** (`0.9286` PR-AUC, Brier `0.1376`)
- **Infectious / Immune (`n=403`):** **`0.8209` ROC-AUC** (`0.9461` PR-AUC, Brier `0.1113`)
- **Cardiovascular (`n=71`):** **`0.8143` ROC-AUC** (`0.8844` PR-AUC, Brier `0.1555`)
- **Metabolic / Endocrine (`n=189`):** **`0.8054` ROC-AUC** (`0.9655` PR-AUC, Brier `0.0886`)
- **Oncology (`n=201`):** **`0.7969` ROC-AUC** (`0.8503` PR-AUC, Brier `0.1848` — up `+19.25%` over pre-LoRA `0.6044`!)
- **Neurology / CNS (`n=212`):** **`0.7542` ROC-AUC** (`0.8276` PR-AUC, Brier `0.1787`)

Auto-extracted **Phase III retrospective biological case studies** highlight how Murshid804 + `Clinical-Kev-4B` couples mechanistic target/safety evidence with interpretable risk attribution:

| NCT ID | Outcome | $P(\text{Pass})$ | Therapeutic Area | Targets | Safety Liab. | Genetic Match | Kev Primary Risk Scale |
|---|---:|---:|---|---|---:|---:|---|
| `NCT04341727` | FAIL (0) | 0.190 | Infectious / Immune | `dacA, dacB, dacC` | 0 | 0.26 | `scale2_target_engagement` |
| `NCT02488525` | FAIL (0) | 0.200 | Cardiovascular | `EDNRA, EDNRB` | 25 | 0.76 | `scale5_clinical_genetics_recruitment` |
| `NCT02117479` | FAIL (0) | 0.211 | Oncology | `TYMS` | 6 | 0.31 | `scale2_target_engagement` |
| `NCT02106546` | FAIL (0) | 0.212 | Oncology | `FKBP1A, PARP1, PARP2` | 0 | 0.31 | `scale1_molecular_pk_toxicity` |
| `NCT02036515` | PASS (1) | 0.968 | Metabolic / Endocrine | `SLC5A2` | 0 | 0.32 | `low_risk` |
| `NCT02738333` | PASS (1) | 0.966 | Infectious / Immune | `IMPDH1, NS5b` | 3 | 0.30 | `low_risk` |
| `NCT02305381` | PASS (1) | 0.948 | Metabolic / Endocrine | `GLP1R` | 2 | 0.78 | `low_risk` |

### 2.5 Blind Labeler Validation and Uncontaminated Prospective Generalization (2021–2025)

Before deploying automated outcome labeling on post-2021 trials, we blindly audited our 3-tier labeler on the held-out Phase I TOP test set ($N = 627$, stripping ground-truth IQVIA labels before any rule or LLM ran). An initial audit uncovered a critical literature pitfall: naive drug+disease cross-trial phase-progression matching produced **171 false positives** (`52.4%` precision) due to ubiquitous chemotherapy backbones (`paclitaxel`, `placebo`) and missing reference start dates. After enforcing terminated-trial precedence, strict temporal ordering, non-backbone regimen matching, and specific disease Jaccard overlap ($\ge 0.50$), blind agreement jumped to **almost perfect inter-rater reliability** (**Figure 5b**):
- **Tier 1 (Deterministic CT.gov v2 + `whyStopped`):** `95.49%` accuracy, `91.30%` precision, **Cohen's $\kappa = 0.8475$** (`133/627`).
- **Tier 2 (Local `Kev-4B` on PubMed & ambiguous stops):** **`95.92%` accuracy**, `87.50%` precision, **Cohen's $\kappa = 0.8506$** (`49/627`).
- **Combined Tier 1 + Tier 2:** **`95.60%` accuracy (`174/182`)**, `90.32%` precision, `0.8750` F1, **Cohen's $\kappa = 0.8484$**.

Deploying this validated pipeline on fresh ClinicalTrials.gov v2 interventional small-molecule trials started in **2021–2025** ($N = 322$ labeled trials across Phases I–III; `0/322` overlap with TOP training or test sets) and evaluating frozen **pre-2014-trained** models across a **10+ year temporal gap** reveals a striking divergence (**Figure 5a**):
- **Base zero-shot LLM collapse:** On uncontaminated **2021–2025 Phase II** trials ($N = 119$, $\pi = 0.269$; with 86 COVID-19/administrative stops cleanly right-censored), base zero-shot `Kev-4B` dropped from `0.5861` (pre-2021 TOP) to **0.4429 ROC-AUC** (below random chance).
- **Grounded 5-scale biology + LoRA `Clinical-Kev-4B` stability on 2021–2025 Phase II ($N = 119$):** Grounded 5-scale biology held at **0.6458 ROC-AUC** (DeLong **$p = 0.0257$** vs. base zero-shot LLM), standalone LoRA `Clinical-Kev-4B` recovered $+8.13\%$ over base `Kev-4B` (`0.5242`), and **Murshid804 + LoRA `Clinical-Kev-4B` Stack** achieved the highest performance (**0.6487 ROC-AUC / 0.4689 PR-AUC / 0.4615 F1**).
- **2021–2025 Phase III prospective trials ($N = 171$):** Standalone LoRA `Clinical-Kev-4B` (**`0.7209` ROC-AUC / `0.7722` PR-AUC**) beat both base zero-shot `Kev-4B` (`0.6159`) and 5-scale GBDT (`0.7024`), and **Murshid804 + LoRA `Clinical-Kev-4B` Stack** achieved **`0.7722` ROC-AUC / `0.7951` PR-AUC / `0.7429` F1 / `0.2259` Brier** (`+15.63%` over base zero-shot LLM across a 10+ year temporal gap!). *(2021–2025 Phase I, $N = 32$, remained underpowered due to sparse early-phase outcome reporting, $p = 0.5986$.)*

### 2.6 Oncology Deep-Dive, Clinical/Biological Subgroups & Time-Invariant Look-Ahead Audit

Across all **$N = 1{,}153$ held-out TOP cancer trials** (`303` Phase I, `649` Phase II, `201` Phase III; prevalence `0.476`), Murshid804 + LoRA `Clinical-Kev-4B` achieves **0.6535** (Phase I), **0.7062** (Phase II), and **0.7969** (Phase III) ROC-AUC (**0.7056** pooled; **Figure 6**):

| Oncology / Biological Subgroup | N | Prev. | ROC-AUC | PR-AUC | $\Delta$ROC vs. Base LLM | DeLong $p$ |
|---|---:|---:|---:|---:|---:|---:|
| **Solid Tumors** (Pooled Ph I–III) | 845 | 0.482 | **0.7006** | 0.6918 | +0.1190 | `3.46e-7` (`***`) |
| **Hematologic Malignancies** (Leukemia/Lymphoma/Myeloma) | 308 | 0.461 | **0.7413** | 0.7174 | +0.1374 | `4.26e-4` (`***`) |
| Genitourinary (Prostate/Renal/Bladder) | 68 | 0.456 | **0.8361** | 0.8375 | +0.0959 | `0.115` (`ns`) |
| Breast Cancer | 131 | 0.565 | **0.7724** | 0.8200 | +0.1950 | `5.89e-4` (`***`) |
| Lung / Thoracic Cancer | 172 | 0.442 | **0.7166** | 0.6972 | +0.1730 | `0.00105` (`**`) |
| GI / Hepatobiliary / Pancreatic | 357 | 0.457 | **0.6551** | 0.5981 | +0.0644 | `0.0904` (`ns`) |
| Melanoma / Skin | 60 | 0.417 | 0.5657 | 0.4916 | +0.0206 | `0.790` (`ns`) |
| **Oncology Combination Regimens ($\ge 2$ drugs)** | 766 | 0.492 | **0.7151** | 0.7153 | +0.1514 | `6.60e-10` (`***`) |
| Oncology Monotherapy (1 drug) | 387 | 0.444 | **0.6819** | 0.6375 | +0.0595 | `0.0769` (`ns`) |
| Industry Oncology Sponsors | 440 | 0.571 | **0.7435** | 0.7886 | +0.1612 | `9.24e-7` (`***`) |
| Academic / NIH / Network Oncology Sponsors | 639 | 0.410 | **0.6650** | 0.5631 | +0.0979 | `3.41e-4` (`***`) |
| **All Trials — Mapped Protein Targets (Scale 2)** | 1,843 | 0.607 | **0.7907** | 0.8578 | +0.1785 | `1.50e-34` (`***`) |
| All Trials — Unmapped Targets | 1,584 | 0.634 | 0.7698 | 0.8457 | +0.1758 | `6.21e-29` (`***`) |
| **All Trials — Genetically Supported (`match >= 0.50`)** | 401 | 0.678 | **0.8281** | 0.9071 | +0.2228 | `6.39e-14` (`***`) |

**Time-Invariant Biology Look-Ahead Ablation:** Because Open Targets v4 `sm_tractability` and `ab_tractability` buckets incorporate clinical-precedence annotations that could introduce subtle look-ahead on pre-2014 TOP trials, we ablated both tractability features completely (retaining strictly time-invariant ESM-2 sequence, gnomAD evolutionary LoF, STRING PPI, Reactome, and human genetics). Dropping tractability caused **zero loss** — strictly time-invariant biology was slightly higher in Phase I (`0.5889` vs. `0.5805`, DeLong $p = 0.075$ ns) and Phase II (`0.6476` vs. `0.6470`, $p = 0.437$ ns; `+1.57%` over Mol+Clinical `0.6319`), and statistically indistinguishable in Phase III (`0.7085` vs. `0.7106`, $p = 0.069$ ns).

---

## 3. Discussion

Three broader scientific conclusions emerge from Murshid804 for biomedical AI and translational medicine:

1. **Mechanistic Biological Grounding Protects Against Temporal Drift:** While large pretrained language models excel on retrospective pre-2021 clinical trial corpora, our prospective 2021–2025 audit demonstrates that zero-shot LLM performance degrades precipitously under real-world temporal shift (`0.586 → 0.443` ROC-AUC in Phase II). In contrast, biological priors grounded in protein sequence space (ESM-2), human genetic evidence (Open Targets), and evolutionary/organ safety constraints (gnomAD LoF, safety liabilities) reflect time-invariant human pathophysiology and maintained `0.6458` (Phase II) and `0.7024` (Phase III) ROC-AUC more than a decade beyond the training cutoff.
2. **Decomposition Beats Scalar Collapse in LLM–Tabular Integration:** Asking an LLM for a single scalar outcome probability adds no measurable signal over well-calibrated multimodal GNN/GBDT ensembles (`fusion weight = 0.00` across Phases I–III). Decomposing System One inference into five orthogonal, mechanistically defined biological scales unlocks both predictive gains (`+1.82%` ROC-AUC on Phase III) and clinically interpretable risk attribution.
3. **Selective Abstention Bridges the Clinical Utility Gap:** Even an AUC of `0.68–0.75` can appear modest at 100% coverage, yet portfolio decision-making is asymmetric. Confidence-gated triage separates high-certainty programs (`92.2%` accuracy on 30.1% of Phase III trials; `80.3%` on 21.8% of Phase II) from genuinely ambiguous trials deferred to expert committees.

**Limitations:** Small-molecule drug-to-target mapping covers ~68–70% of trials; emerging biologic modalities (monoclonal antibodies, gene/cell therapies, ADCs) require sequence-level biologic target resolvers beyond SMILES/ChEMBL. Additionally, automated post-2021 labeling exhibits lower positive prevalence (`~22–27%`) than curated IQVIA benchmarks because negative early terminations are documented immediately in `whyStopped` whereas positive completions lag in PubMed reporting; we mitigate this via explicit right-censoring and prevalence-invariant ROC-AUC evaluation. Finally, Open Targets v4, ChEMBL, STRING v12, and ClinicalTrials.gov v2 queries reflect current database snapshots rather than versioned pre-2014 archival releases (introducing potential indirect look-ahead in disease-genetic associations or post-start protocol amendments); while our Stage 4 2021–2025 prospective evaluation demonstrates stability well beyond the training cutoff, future work should benchmark against strictly time-stamped historical snapshots (e.g., AACT versioned archives and Open Targets historical releases).

---

## 4. Methods

### 4.1 Datasets and Strict Zero-Leakage Protocol
We evaluate on the official **TOP** benchmark (`commit d1f5c4a`, $N = 12{,}477$: Phase I `1,044/117/627`, Phase II `4,005/446/1,654`, Phase III `3,094/344/1,146` train/valid/test) using its original January 1, 2014 temporal split. All SVD/PCA projections (Morgan fingerprints, ESM-2, PubMedBERT eligibility and protocol text), empirical-Bayes priors (protein target, ICD-10 prefix, and lead sponsor—using exact **leave-one-out (LOO)** encoding on training rows so no training trial observes its own label), temperature scaling, Platt calibration, convex blend weights, 5-scale meta-stackers, and F1 decision thresholds are fitted **strictly** on the `train` or `valid` partitions with zero access to `test` labels or covariates.

### 4.2 Five-Scale Biological Feature Engineering & Scale 5+ Protocol Enrichment
- **Scale 1 (Molecular & ADMET):** Pretrained ADMET MPNN (inside HINT) plus 12 RDKit physicochemical descriptors (MW, LogP, TPSA, HBD/HBA, rotatable bonds, aromatic rings, QED, Fsp3, Lipinski violations, drug count) and train-only SVD of 2,048-bit Morgan fingerprints (`radius=2`).
- **Scale 2 (Target Proteins):** Batched ChEMBL REST (`molecule_structures` by InChIKey and `pref_name__in` → `mechanism` → `target` UniProt accessions) and UniProtKB sequence retrieval, embedded via `facebook/esm2_t12_35M_UR50D` (480-d mean-pooled, `max_length=1024`), compressed via train-only SVD, plus four smoothed empirical-Bayes target approval priors ($m = 5.0$).
- **Scale 3 (Pathways & PPI):** Bulk Open Targets Platform v4 GraphQL (`mapIds` + Reactome pathway counts) and STRING DB v12 (`interaction_partners`, high-confidence score $\ge 0.70$, log PPI degree and mean interaction score).
- **Scale 4 (Organ Safety & Essentiality):** Open Targets target `safetyLiabilities` counts/organ classes and gnomAD `geneticConstraint` (`oe_lof` intolerance).
- **Scale 5 & 5+ (Disease Genetics & Pre-Start Clinical Protocol):** Open Targets `associatedDiseases` fuzzy-matched against trial indications, small-molecule/antibody tractability, ICD-10 empirical-Bayes priors ($m = 10.0$), `BiomedNLP-BiomedBERT` (`PubMedBERT`) eligibility embeddings, and 20 strictly pre-start ClinicalTrials.gov v2 registration features (allocation, masking, intervention model, control arm, DMC, sponsor class, train-only sponsor prior $m=8.0$, multicenter/country counts) plus PubMedBERT SVD of pre-start title, primary outcome measures, and brief summary (explicitly excluding `statusModule` outcomes and `resultsSection`).

### 4.3 Model Architectures (`Protein-HINT v2`, Stage 3A Hybrid, System One `Kev-4B` / `Clinical-Kev-4B`)
- **`Protein-HINT v2`:** Preserves HINT's 13-node interaction graph and adds a zero-initialized gated residual branch combining train-only 32-d ESM-2 SVD + 4 Bayesian target priors + elementwise DTI/target–disease interactions, trained across 5 random seeds (5 epochs, deterministic 1D grid-search temperature scaling on `valid`).
- **Stage 3A Hybrid:** Trains a 3-model calibrated tabular ensemble (`HistGradientBoosting`, `ExtraTrees`, and `L2-LogisticRegression`, convex-blended on `valid` Brier score) across Scales 1–5 + Scale 5+, fused with the 5-seed `Protein-HINT v2` ensemble via validation-fitted Brier weighting.
- **Stage 3B System One (`Kev-4B` & LoRA `Clinical-Kev-4B`):** Serves open-source `jaredpalmer/kev-4b` (prefill-only `Qwen3.5-4B-Base` with pointer head over `Noul`/`Choice`/`Score` options, Apache 2.0) locally on a single NVIDIA RTX PRO 4500 GPU (`bf16`). Each trial's 5-scale dossier is scored across 5 parallel biological scales (`scale1_molecular_pk` through `scale5_clinical_genetics`) and stacked with Murshid804's calibrated probability via L2-regularized logistic regression (`C = 0.1`, fitted strictly on `valid`). For domain adaptation (`Clinical-Kev-4B`), we LoRA fine-tune `jaredpalmer/kev-4b` on all 8,143 pre-2014 TOP training trials (2 epochs, `lr = 2e-5`, effective batch 8, `bf16` weights + gradient checkpointing, `max_state = 768`).

### 4.4 Statistical Analysis & Prospective Labeling Protocol
All ROC-AUC comparisons use the exact two-sided paired **DeLong test** (Sun & Xu fast midrank algorithm), complemented by 1,000$\times$ paired bootstrap 95% CIs for $\Delta\text{ROC-AUC}$, $\Delta\text{PR-AUC}$, and $\Delta\text{Brier}$, plus prevalence-normalized PR-AUC $(\text{PR-AUC} - \pi)/(1-\pi)$ and 10-bin Expected Calibration Error (ECE). Stage 4 prospective cohorts (`2021–2025`) are downloaded via ClinicalTrials.gov v2 REST pagination excluding all TOP NCT IDs, labeled via our validated 3-tier pipeline (`Tier 1` deterministic CT.gov v2 primary $p$-values and biological/accrual `whyStopped`; `Tier 2` local `Kev-4B` on PubMed NCT-ID abstracts; `Tier 3` explicit right-censoring for ongoing and COVID-19/administrative stops).

---

## 5. Data, Code Availability & Reporting Summary

- **Code & Reproducibility:** All source code, unit tests (`18/18` passing), scripts, and figure generators are openly released under Apache-2.0 / MIT at [https://github.com/rizwanqureshi123/Murshid804](https://github.com/rizwanqureshi123/Murshid804).
- **Public Data Sources:** TOP (`futianfan/clinical-trial-outcome-prediction`), ClinicalTrials.gov API v2, ChEMBL REST, UniProtKB, Open Targets Platform v4, STRING DB v12, NCBI PubMed E-utilities, `facebook/esm2_t12_35M_UR50D`, `BiomedNLP-BiomedBERT`, and `jaredpalmer/kev-4b`.
- **TRIPOD-AI / Nature Reporting Checklist:** Temporal split specified (`pre-2014` train/valid, `2014–2020` TOP test, `2021–2025` prospective test); zero data leakage verified via automated unit tests; negative architectural ablations reported transparently; subgroup performance stratified across 6 Therapeutic Areas; calibration curves and selective abstention curves reported alongside discrimination.

---

## References
1. Fu, T. et al. HINT: Hierarchical interaction network for clinical-trial-outcome predictions. *Patterns* **3**, 100445 (2022).
2. Lin, Z. et al. Evolutionary-scale prediction of atomic-level protein structure with a language model (ESM-2). *Science* **379**, 1123–1130 (2023).
3. Ochoa, D. et al. Open Targets Platform: supporting systematic drug–target identification and prioritisation. *Nucleic Acids Res.* **49**, D1302–D1310 (2021).
4. Szklarczyk, D. et al. The STRING database in 2023: protein–protein association networks and functional enrichment analyses. *Nucleic Acids Res.* **51**, D638–D646 (2023).
5. Karczewski, K. J. et al. The mutational constraint spectrum quantified from variation in 141,456 humans (gnomAD). *Nature* **581**, 434–443 (2020).
6. Nelson, M. R. et al. The support of human genetic evidence for approved drug indications. *Nature Genetics* **47**, 856–860 (2015).
7. Minikel, E. V., Painter, J. L., Dong, C. C. & Nelson, M. R. Refining the impact of genetic evidence on clinical success. *Nature* **629**, 624–629 (2024).
8. Aliper, A. et al. Prediction of clinical trials outcomes based on target choice and clinical trial design with multi-modal artificial intelligence (*inClinico*). *Clin. Pharmacol. Ther.* **114**, 972–980 (2023).
9. Gu, Y. et al. Domain-specific language model pretraining for biomedical natural language processing (PubMedBERT). *ACM Trans. Comput. Healthcare* **3**, 1–23 (2021).
10. DeLong, E. R., DeLong, D. M. & Clarke-Pearson, D. L. Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach. *Biometrics* **44**, 837–845 (1988).
11. Sun, X. & Xu, W. Fast implementation of DeLong's algorithm for comparing the areas under correlated receiver operating characteristic curves. *IEEE Signal Process. Lett.* **21**, 1389–1393 (2014).
12. Landis, J. R. & Koch, G. G. The measurement of observer agreement for categorical data. *Biometrics* **33**, 159–174 (1977).
13. Chen, J. et al. TrialBench: Multi-modal artificial intelligence-ready clinical trial datasets. *arXiv* (2025).
14. Palmer, J. Kev: Open-source trainable System One decision models on Qwen3.5. *GitHub* `jaredpalmer/kev` (2026).
15. Advancing clinical trial outcome prediction with domain-specific large language models. *arXiv:2610.41710* (2026).
16. Interpretable and manageable ensembles of LLM-generated rules for clinical trial outcome prediction (RRF). *arXiv:2505.24622* (2026).
