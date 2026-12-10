# Murshid804: Multiscale Biological Reasoning and Calibrated System One Decision Models for Prospective Clinical Trial Outcome Prediction

**Authors:** Rizwan Qureshi$^{1,*}$, Amgad Muneer$^{2}$  
**Affiliations:** $^{1}$Massachusetts Institute of Technology (MIT), Cambridge, MA, USA; $^{2}$The University of Texas MD Anderson Cancer Center, Houston, TX, USA  
**Target Venues:** *npj Digital Medicine* / *Nature Machine Intelligence*  
**Code & Benchmark Repository:** [https://github.com/rizwanqureshi123/Murshid804](https://github.com/rizwanqureshi123/Murshid804)

---

## Abstract

Nearly 90% of investigational drugs entering Phase I clinical trials fail to reach regulatory approval, driven predominantly by unvalidated biological targets, on-target organ toxicities, and suboptimal trial designs. Existing machine-learning predictors of clinical trial outcomes suffer from three fundamental limitations: they omit protein-target and systems-biology mechanisms, output opaque scalar probabilities without actionable failure-mode attribution or abstention, and are validated exclusively on retrospective pre-2021 cohorts vulnerable to large language model (LLM) temporal contamination. Here we present **Murshid804**, an open-source multiscale biological reasoning and calibrated System One decision framework evaluated across all three phases of the Trial Outcome Prediction (TOP) benchmark ($N = 12{,}477$ trials; $3{,}427$ held-out test trials) and an uncontaminated prospective **2021–2025** cohort ($0\%$ overlap with TOP). Murshid804 integrates five orthogonal biological scales — molecular ADMET (Scale 1), ESM-2 protein target embeddings and empirical-Bayes target priors (Scale 2), Reactome pathways and STRING protein–protein interaction networks (Scale 3), Open Targets organ safety liabilities and gnomAD loss-of-function constraint (Scale 4), and target–disease genetic evidence combined with strictly pre-start ClinicalTrials.gov v2 protocol design (Scale 5/5+) — with an open-source System One decision layer (`Kev-4B` and domain-adapted LoRA `Clinical-Kev-4B`). On TOP, Murshid804 achieves held-out ROC-AUC / PR-AUC of **0.6543 / 0.6909** (Phase I, $+7.83\%$ ROC-AUC over published HINT), **0.6847 / 0.7297** (Phase II, DeLong $p = 5.18 \times 10^{-5}$ for Scale 5+ addition; $p = 4.20 \times 10^{-9}$ vs. zero-shot LLM), and **0.7536 / 0.8921** (Phase III, DeLong $p = 0.013$; $p = 1.21 \times 10^{-12}$ vs. zero-shot LLM), while confidence-gated clinical triage reaches **92.17% accuracy (F1 = 0.9593)** on the top 30.1% of Phase III trials ($345/1{,}146$). To enable prospective validation without manual proprietary curation, we introduce a tiered automated outcome-labeling and right-censoring pipeline that achieves **95.60% accuracy** and **Cohen's $\kappa = 0.8484$** (*almost perfect agreement*) blindly against human-curated IQVIA labels. Under a 10+ year temporal shift from pre-2014 training to uncontaminated **2021–2025** Phase II readouts, zero-shot `Kev-4B` collapses below chance (ROC-AUC **0.4429**), whereas Murshid804's grounded 5-scale biological model suffers zero temporal decay (ROC-AUC **0.6458**, DeLong $p = 0.0257$ vs. zero-shot LLM; **0.7024** in 2021–2025 Phase III). These results demonstrate that mechanistic multiscale biology paired with decomposed System One decision stacking delivers state-of-the-art, calibrated, and temporally robust clinical trial risk assessment.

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
| | PubMedBERT HINT (5-seed mean) | `0.6472` | `0.5842` | `0.6645` | `0.2508` | — |
| | Protein-HINT v2 (5-seed ensemble) | `0.6533` | `0.5920` | `0.6788` | `0.2427` | `0.0498` |
| | Murshid804 (4 TOP fields + 5-Scale + `Kev-4B`) | `0.6460` | `0.6031` | `0.6824` | `0.2418` | `0.0543` |
| | **Murshid804 (+ Scale 5+ Pre-Start Protocol)** | **`0.6909`** | **`0.6543`** | `0.6954` | **`0.2302`** | `0.0533` |
| | Murshid804 + Scale 5+ + 5-Scale `Kev-4B` Stack | `0.6829` | `0.6496` | **`0.7102`** | `0.2313` | **`0.0480`** |
| | *LoRA Clinical-Kev-4B Stack* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* |
| **Phase II** (`1,654`, `0.555`) | Published HINT (*Patterns* 2022) | — | `0.645` | `0.620` | — | — |
| | Reproduced Stock HINT | `0.611*` | `0.6231` | `0.6368` | — | — |
| | Protein-HINT v2 (5-seed ensemble) | `0.6977` | `0.6501` | `0.6589` | `0.2314` | **`0.0300`** |
| | Murshid804 (4 TOP fields + 5-Scale + `Kev-4B`) | `0.7106` | `0.6523` | `0.6204` | `0.2316` | `0.0586` |
| | **Murshid804 (+ Scale 5+ Pre-Start Protocol)** | `0.7278` | **`0.6847`** | **`0.6590`** | **`0.2224`** | `0.0414` |
| | **Murshid804 + Scale 5+ + 5-Scale `Kev-4B` Stack** | **`0.7297`** | `0.6845` | `0.6530` | `0.2236` | `0.0512` |
| | *LoRA Clinical-Kev-4B Stack* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* |
| **Phase III** (`1,146`, `0.750`) | Published HINT (*Patterns* 2022) | — | `0.723` | `0.847` | — | — |
| | Reproduced Stock HINT | `0.797*` | `0.6877` | `0.8111` | — | — |
| | Protein-HINT v2 (5-seed ensemble) | `0.8820` | `0.7270` | `0.8312` | `0.1727` | `0.0740` |
| | Murshid804 (4 TOP fields + 5-Scale + `Kev-4B`) | `0.8879` | `0.7423` | `0.8398` | `0.1658` | **`0.0525`** |
| | Murshid804 (+ Scale 5+ Pre-Start Protocol) | `0.8921` | `0.7464` | **`0.8457`** | `0.1651` | `0.0615` |
| | **Murshid804 + Scale 5+ + 5-Scale `Kev-4B` Stack** | **`0.8921`** | **`0.7536`** | `0.8409` | **`0.1626`** | `0.0596` |
| | *LoRA Clinical-Kev-4B Stack* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* |

Exact paired DeLong tests and 1,000$\times$ bootstrap 95% confidence intervals confirm statistical significance:
- Adding strictly pre-start protocol design (**Scale 5+**) on top of 5-scale biology yields **$\Delta\text{ROC-AUC} = +0.0458$** (`[+0.0236, +0.0680]`, DeLong $p = 5.18 \times 10^{-5}$, $\Delta\text{Brier} = -0.0106$) in Phase II and **$+0.0288$** (`[+0.0061, +0.0515]`, $p = 0.013$, $\Delta\text{Brier} = -0.0091$) in Phase III.
- Murshid804 outperforms zero-shot `Kev-4B` by **$+0.0984$ ROC-AUC** ($p = 4.20 \times 10^{-9}$) in Phase II and **$+0.1406$ ROC-AUC** ($p = 1.21 \times 10^{-12}$) in Phase III.
- On Phase I, Murshid804 reaches **0.6543 ROC-AUC / 0.6909 PR-AUC**, exceeding both recent interpretable LLM question ensembles (`RRF`, 0.596 ROC-AUC) and 7B biomedical LLM probing/LoRA (`BioMistral-7B`, 0.613–0.653 ROC-AUC).

### 2.2 Controlled Multiscale Biological Ablations & Architectural Insights

Isolating one modality at a time on Phase II ($N = 6{,}105$, the clinical proof-of-concept bottleneck) reveals a **strictly monotonic PR-AUC progression** across biological scales (**Figure 3a**):
- Scale 1+5 (Molecular + Clinical only): `0.6948` PR-AUC / `0.6306` ROC-AUC
- $+$ Scale 2 (Target Protein ESM-2 + Priors): `0.6951` PR-AUC / `0.6315` ROC-AUC
- $+$ Scale 3 (Reactome Pathways + STRING PPI): `0.6968` PR-AUC
- $+$ Scale 4 (Open Targets Organ Safety + gnomAD LoF): `0.6979` PR-AUC
- All 5 Biological Scales (`GBDT Scales 1–5`): `0.7065` PR-AUC (`+0.0117`) / `0.6389` ROC-AUC
- Murshid804 Hybrid (`Protein-HINT v2` + 5-Scale Biology): `0.7079` PR-AUC / `0.6505` ROC-AUC
- $+$ Scale 5+ Pre-Start Protocol + 5-Scale `Kev-4B` Stack: **`0.7297` PR-AUC / `0.6847` ROC-AUC**

Validation permutation importance and cross-phase System One risk attribution corroborate established pharmaceutical biology (**Figure 3b**):
- **Target biology is consistently Top 2 across all phases:** `s2_target_rate_delta` ranks **#1 in Phase I** (`+0.0546`), **#2 in Phase II** (`+0.0251`), and **#2 in Phase III** (`+0.0359`), while `Protein-HINT v2`'s learned gated residual magnitude $|\alpha|$ doubles from Phase I (`0.085`) to Phase II (`0.174`).
- **Genetic validation peaks in pivotal efficacy trials:** Open Targets `scale5_disease_genetic_match` rises to **#3 overall in Phase III** (`+0.0055`), aligning with human-genetics clinical-approval literature.
- **Biological failure-scale attribution tracks drug-development attrition:** `Kev-4B` independently flags `scale2_target_engagement` as the dominant failure driver **peaking in Phase II (`56.9%`, `941/1,654` trials)** compared to Phase I (`39.6%`) and Phase III (`46.2%`).
- **Critical Negative Architectural Findings:** Expanding HINT's graph from 13 to 16 nodes with 22 additional edge-attention Highway heads (`Protein-HINT v1`, Phase I ROC-AUC `0.5737`) or flat-concatenating sparse Scales 3–5 into the Phase I GNN MLP (`0.5712`) degraded generalization on small cohorts ($n = 1{,}044$). Decoupling lean zero-initialized residual protein fusion (`v2`) from tree-based multiscale integration (`Stage 3A`) resolved this overfitting completely.

### 2.3 Decomposed System One Decision Stacking, Calibration, and Clinical Triage

A central methodological finding of our study is that **how** an LLM decision model is combined with specialized multimodal models determines whether it adds value:
- On **all three phases**, validation-fitted convex fusion of `Kev-4B`'s single scalar pass probability received **`weight = 0.00`**, even after Platt recalibration (`ECE = 0.0189` in Phase I).
- By contrast, stacking `Kev-4B`'s **five decomposed biological-scale scores** (`Scale 1–5`) improved ROC-AUC on **all three standard 4-field TOP phases** (`0.5983 → 0.6031` Phase I; `0.6505 → 0.6523` Phase II; `0.7241 → 0.7423` Phase III, with ECE dropping 31% from `0.0757 → 0.0525`) and lifted Scale 5+ Phase III further from `0.7464 → 0.7536` (**Brier `0.1626`**).

Confidence-gated selective triage demonstrates strong operational utility (**Figure 4a–b**):
- **Phase III:** Automating the top **30.1%** most confident trials (`345/1,146`) achieves **92.17% accuracy (F1 = 0.9593, Brier = 0.0768)**, while **55.9%** coverage (`640` trials) sustains **88.28% accuracy (F1 = 0.9372)** and the top `1.4%` achieves **100.0% accuracy (`16/16`)**.
- **Phase II:** Automating the top **21.8%** (`360/1,654`) yields **80.28% accuracy (F1 = 0.8368)** versus `62.6%` overall; **55.3%** coverage (`915` trials) yields **70.16% accuracy**.
- **Phase I:** Automating **38.3%** (`240/627`) lifts accuracy from `61.7%` to **71.67% (F1 = 0.7976)**.

### 2.4 Therapeutic-Area Subgroup Stratification & Retrospective Case Studies

Stratifying held-out performance across six ICD-10 pharmaceutical Therapeutic Areas confirms broad cross-indication generalization (**Figure 4c**):
- **Phase III:** Highest discrimination in **Other / Rare (`0.7930` ROC-AUC, $n=70$)** and **Metabolic / Endocrine (`0.7813` ROC-AUC, `0.9582` PR-AUC, Brier `0.0964`, $n=189$)**, followed by **Infectious / Immune (`0.7329`, $n=403$)**, **Neurology / CNS (`0.7254`, $n=212$)**, **Cardiovascular (`0.7114`, $n=71$)**, and **Oncology (`0.6044`, $n=201$)**.
- **Phase II:** Strongest in **Infectious / Immune (`0.7120`, $n=421$)**, **Other / Rare (`0.6814`, $n=133$)**, **Metabolic / Endocrine (`0.6537`, $n=153$)**, and **Oncology (`0.6466`, $n=649$)**.

Auto-extracted **Phase III retrospective biological case studies** highlight how Murshid804 couples mechanistic target/safety evidence with interpretable risk attribution:

| NCT ID | Outcome | $P(\text{Pass})$ | Therapeutic Area | Targets | Safety Liab. | Genetic Match | Kev Primary Risk Scale |
|---|---:|---:|---|---|---:|---:|---|
| `NCT02488525` | FAIL (0) | 0.200 | Cardiovascular | `EDNRA, EDNRB` | 25 | 0.76 | `scale5_clinical_genetics_recruitment` |
| `NCT02785939` | FAIL (0) | 0.201 | Oncology | `TUBA1A, TUBA3C, TUBA4A` | 0 | 0.31 | `scale2_target_engagement` |
| `NCT02775006` | FAIL (0) | 0.203 | Oncology | `TUBA1A, TUBA3C, TUBA4A` | 0 | 0.31 | `scale2_target_engagement` |
| `NCT02305381` | PASS (1) | 0.948 | Metabolic / Endocrine | `GLP1R` | 2 | 0.78 | `low_risk` |
| `NCT03136484` | PASS (1) | 0.946 | Metabolic / Endocrine | `GLP1R, SLC5A2` | 2 | 0.78 | `low_risk` |
| `NCT02607865` | PASS (1) | 0.945 | Metabolic / Endocrine | `GLP1R` | 2 | 0.78 | `low_risk` |

Notably, Murshid804 flagged cardiovascular failure `NCT02488525` (`EDNRA/EDNRB`, 25 Open Targets organ safety liabilities) and oncology tubulin failures `NCT02785939` / `NCT02775006` (weak disease-genetic match `0.31`, flagged at `scale2_target_engagement`), while confidently clearing modern cardiometabolic `GLP1R` / `SLC5A2` successes (`P = 0.945–0.948`, genetic match `0.78`, `low_risk`).

### 2.5 Blind Labeler Validation and Uncontaminated Prospective Generalization (2021–2025)

Before deploying automated outcome labeling on post-2021 trials, we blindly audited our 3-tier labeler on the held-out Phase I TOP test set ($N = 627$, stripping ground-truth IQVIA labels before any rule or LLM ran). An initial audit uncovered a critical literature pitfall: naive drug+disease cross-trial phase-progression matching produced **171 false positives** (`52.4%` precision) due to ubiquitous chemotherapy backbones (`paclitaxel`, `placebo`) and missing reference start dates. After enforcing terminated-trial precedence, strict temporal ordering, non-backbone regimen matching, and specific disease Jaccard overlap ($\ge 0.50$), blind agreement jumped to **almost perfect inter-rater reliability** (**Figure 5b**):
- **Tier 1 (Deterministic CT.gov v2 + `whyStopped`):** `95.49%` accuracy, `91.30%` precision, **Cohen's $\kappa = 0.8475$** (`133/627`).
- **Tier 2 (Local `Kev-4B` on PubMed & ambiguous stops):** **`95.92%` accuracy**, `87.50%` precision, **Cohen's $\kappa = 0.8506$** (`49/627`).
- **Combined Tier 1 + Tier 2:** **`95.60%` accuracy (`174/182`)**, `90.32%` precision, `0.8750` F1, **Cohen's $\kappa = 0.8484$**.

Deploying this validated pipeline on fresh ClinicalTrials.gov v2 interventional small-molecule trials started in **2021–2025** ($N = 322$ labeled trials across Phases I–III; $0\%$ overlap with TOP's $11{,}601$ NCT IDs) and evaluating frozen **pre-2014-trained** models across a **10+ year temporal gap** reveals a striking divergence (**Figure 5a**):
- **Zero-shot LLM collapse:** On uncontaminated **2021–2025 Phase II** trials ($N = 119$, $\pi = 0.269$; with 86 COVID-19/administrative stops cleanly right-censored), zero-shot `Kev-4B` dropped from `0.5861` (pre-2021 TOP) to **0.4429 ROC-AUC** (below random chance).
- **Zero temporal decay for grounded 5-scale biology:** Murshid804's frozen 5-scale biological model achieved **0.6458 ROC-AUC** (`+0.0179` over Mol+Clinical `0.6279`, **PR-AUC `0.4538` = $1.69\times$ base rate**), significantly outperforming zero-shot `Kev-4B` by **$+20.29\%$ ROC-AUC** (DeLong **$p = 0.0257$**).
- **2021–2025 Phase III prospective trials ($N = 171$):** Grounded 5-scale biology achieved **0.7024 ROC-AUC** (**PR-AUC `0.7545`**) versus `0.6159` for zero-shot `Kev-4B` (`+8.65%` ROC-AUC, DeLong $p = 0.1174$). *(2021–2025 Phase I, $N = 32$, remained underpowered due to sparse early-phase outcome reporting, $p = 0.5986$.)*
- *[PENDING: LoRA `Clinical-Kev-4B` prospective 2021–2025 comparison to be inserted upon completion of training.]*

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
