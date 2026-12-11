# Murshid804 Publication Statistical, Subgroup & Case-Study Package

Exact paired DeLong ROC-AUC tests, 1,000x paired bootstrap 95% CIs, prevalence-normalized PR-AUC, 6 Therapeutic-Area subgroup audits, and retrospective clinical case studies.

## Phase I (N = 627, prevalence = 0.553)

### Paired Statistical Significance (DeLong ROC-AUC + 1,000x Bootstrap)

| Comparison | Delta ROC-AUC (95% CI) | DeLong p | Sig | Delta PR-AUC (95% CI) | Delta Brier (95% CI) |
|---|---:|---:|:---:|---:|---:|
| `All_5_Scales_vs_Mol_Clinical` | -0.0021 [-0.0302, +0.0259] | 0.8807 | `ns` | +0.0027 [-0.0201, +0.0276] | -0.0006 [-0.0064, +0.0047] |
| `Protocol_Scale5p_vs_All_5_Scales` | +0.0885 [+0.0438, +0.1332] | 0.0001046 | `***` | +0.0665 [+0.0267, +0.1082] | -0.0185 [-0.0301, -0.0071] |
| `LoRA_Clinical_Kev_Stack_vs_Hybrid` | +0.0131 [-0.0091, +0.0354] | 0.2458 | `ns` | +0.0020 [-0.0265, +0.0299] | -0.0038 [-0.0096, +0.0020] |
| `LoRA_Clinical_Kev_vs_Base_ZeroShot_Kev` | +0.0904 [+0.0444, +0.1364] | 0.0001178 | `***` | +0.0647 [+0.0153, +0.1124] | +0.0462 [+0.0306, +0.0606] |
| `Best_Murshid804_vs_ZeroShot_Kev` | +0.1282 [+0.0745, +0.1820] | 2.937e-06 | `***` | +0.1166 [+0.0619, +0.1687] | -0.0514 [-0.0679, -0.0357] |

### Therapeutic-Area Subgroup Performance (Murshid804 + LoRA Clinical-Kev-4B Stack)

| Therapeutic Area | N | Prev. | PR-AUC | nPR-AUC | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Oncology | 303 | 0.442 | 0.5964 | 0.2765 | 0.6535 | 0.2397 |
| Infectious / Immune | 125 | 0.600 | 0.6818 | 0.2044 | 0.6157 | 0.2291 |
| Other / Rare | 62 | 0.710 | 0.7218 | 0.0416 | 0.5922 | 0.2025 |
| Neurology / CNS | 61 | 0.639 | 0.7796 | 0.3888 | 0.7226 | 0.1973 |
| Metabolic / Endocrine | 51 | 0.784 | 0.9125 | 0.5943 | 0.7455 | 0.1418 |
| Cardiovascular | 25 | 0.600 | 0.8513 | 0.6283 | 0.7533 | 0.2031 |

### Retrospective Biological Case Studies (Phase I)

| NCT ID | Outcome | P(Pass) | TA | Targets | Safety Liab. | Genetic Match | Kev Risk Scale |
|---|---:|---:|---|---|---:|---:|---|
| `NCT02070406` | FAIL (0) | 0.171 | Oncology | POLA1, POLD1, POLD2 | 3 | 0.00 | `scale1_molecular_pk_toxicity` |
| `NCT02728700` | FAIL (0) | 0.204 | Oncology | FKBP1A, IMPDH1, IMPDH2 | 3 | 0.27 | `scale1_molecular_pk_toxicity` |
| `NCT03113071` | FAIL (0) | 0.213 | Oncology | PDE2A, PDE3A, PDE4A | 18 | 0.00 | `scale1_molecular_pk_toxicity` |
| `NCT02009488` | PASS (1) | 0.927 | Metabolic / Endocrine | SLC5A2 | 0 | 0.32 | `low_risk` |
| `NCT02773381` | PASS (1) | 0.909 | Metabolic / Endocrine | GLP1R | 2 | 0.78 | `low_risk` |
| `NCT02212067` | PASS (1) | 0.898 | Metabolic / Endocrine | GLP1R | 2 | 0.78 | `low_risk` |

## Phase II (N = 1,654, prevalence = 0.555)

### Paired Statistical Significance (DeLong ROC-AUC + 1,000x Bootstrap)

| Comparison | Delta ROC-AUC (95% CI) | DeLong p | Sig | Delta PR-AUC (95% CI) | Delta Brier (95% CI) |
|---|---:|---:|:---:|---:|---:|
| `All_5_Scales_vs_Mol_Clinical` | +0.0106 [+0.0009, +0.0203] | 0.03253 | `*` | +0.0154 [+0.0037, +0.0265] | -0.0019 [-0.0038, +0.0001] |
| `Protocol_Scale5p_vs_All_5_Scales` | +0.0577 [+0.0376, +0.0778] | 1.919e-08 | `***` | +0.0470 [+0.0293, +0.0657] | -0.0150 [-0.0198, -0.0103] |
| `LoRA_Clinical_Kev_Stack_vs_Hybrid` | +0.0432 [+0.0315, +0.0550] | 5.87e-13 | `***` | +0.0324 [+0.0204, +0.0446] | -0.0154 [-0.0193, -0.0112] |
| `LoRA_Clinical_Kev_vs_Base_ZeroShot_Kev` | +0.1141 [+0.0870, +0.1412] | 1.648e-16 | `***` | +0.1225 [+0.0915, +0.1507] | +0.0409 [+0.0333, +0.0486] |
| `Best_Murshid804_vs_ZeroShot_Kev` | +0.1653 [+0.1343, +0.1963] | 1.644e-25 | `***` | +0.1730 [+0.1412, +0.2083] | -0.0698 [-0.0825, -0.0575] |

### Therapeutic-Area Subgroup Performance (Murshid804 + LoRA Clinical-Kev-4B Stack)

| Therapeutic Area | N | Prev. | PR-AUC | nPR-AUC | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Oncology | 649 | 0.456 | 0.6679 | 0.3894 | 0.7062 | 0.2167 |
| Infectious / Immune | 421 | 0.637 | 0.8690 | 0.6395 | 0.7967 | 0.1761 |
| Neurology / CNS | 214 | 0.533 | 0.7875 | 0.5452 | 0.7487 | 0.2043 |
| Metabolic / Endocrine | 153 | 0.712 | 0.8382 | 0.4373 | 0.7237 | 0.1800 |
| Other / Rare | 133 | 0.602 | 0.7699 | 0.4226 | 0.7057 | 0.2117 |
| Cardiovascular | 84 | 0.607 | 0.8283 | 0.5630 | 0.7112 | 0.2113 |

### Retrospective Biological Case Studies (Phase II)

| NCT ID | Outcome | P(Pass) | TA | Targets | Safety Liab. | Genetic Match | Kev Risk Scale |
|---|---:|---:|---|---|---:|---:|---|
| `NCT02581930` | FAIL (0) | 0.116 | Oncology | BTK | 1 | 0.00 | `scale2_target_engagement` |
| `NCT04439305` | FAIL (0) | 0.117 | Oncology | ABL1, BCR, EPHA2 | 12 | 0.30 | `scale5_clinical_genetics_recruitment` |
| `NCT03879811` | FAIL (0) | 0.134 | Oncology | PDCD1 | 0 | 0.28 | `scale5_clinical_genetics_recruitment` |
| `NCT02292719` | PASS (1) | 0.958 | Infectious / Immune | CYP3A4, CYP3A43, CYP3A5 | 19 | 0.30 | `low_risk` |
| `NCT02461589` | PASS (1) | 0.950 | Metabolic / Endocrine | GLP1R | 2 | 0.78 | `low_risk` |
| `NCT02378935` | PASS (1) | 0.944 | Infectious / Immune | IMPDH1, NS5b | 3 | 0.30 | `low_risk` |

## Phase III (N = 1,146, prevalence = 0.750)

### Paired Statistical Significance (DeLong ROC-AUC + 1,000x Bootstrap)

| Comparison | Delta ROC-AUC (95% CI) | DeLong p | Sig | Delta PR-AUC (95% CI) | Delta Brier (95% CI) |
|---|---:|---:|:---:|---:|---:|
| `All_5_Scales_vs_Mol_Clinical` | +0.0072 [-0.0019, +0.0162] | 0.1227 | `ns` | +0.0078 [-0.0005, +0.0157] | -0.0008 [-0.0026, +0.0011] |
| `Protocol_Scale5p_vs_All_5_Scales` | +0.0281 [+0.0061, +0.0500] | 0.01212 | `*` | +0.0114 [-0.0004, +0.0238] | -0.0106 [-0.0157, -0.0051] |
| `LoRA_Clinical_Kev_Stack_vs_Hybrid` | +0.0692 [+0.0486, +0.0898] | 4.565e-11 | `***` | +0.0302 [+0.0176, +0.0430] | -0.0270 [-0.0328, -0.0208] |
| `LoRA_Clinical_Kev_vs_Base_ZeroShot_Kev` | +0.1755 [+0.1397, +0.2114] | 8.549e-22 | `***` | +0.0816 [+0.0566, +0.1057] | -0.0021 [-0.0110, +0.0062] |
| `Best_Murshid804_vs_ZeroShot_Kev` | +0.2109 [+0.1734, +0.2484] | 3.036e-28 | `***` | +0.0963 [+0.0712, +0.1228] | -0.0465 [-0.0570, -0.0362] |

### Therapeutic-Area Subgroup Performance (Murshid804 + LoRA Clinical-Kev-4B Stack)

| Therapeutic Area | N | Prev. | PR-AUC | nPR-AUC | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Infectious / Immune | 403 | 0.826 | 0.9461 | 0.6896 | 0.8209 | 0.1113 |
| Neurology / CNS | 212 | 0.665 | 0.8276 | 0.4853 | 0.7542 | 0.1787 |
| Oncology | 201 | 0.592 | 0.8503 | 0.6330 | 0.7969 | 0.1848 |
| Metabolic / Endocrine | 189 | 0.878 | 0.9655 | 0.7168 | 0.8054 | 0.0886 |
| Cardiovascular | 71 | 0.704 | 0.8844 | 0.6092 | 0.8143 | 0.1555 |
| Other / Rare | 70 | 0.714 | 0.9286 | 0.7501 | 0.8840 | 0.1376 |

### Retrospective Biological Case Studies (Phase III)

| NCT ID | Outcome | P(Pass) | TA | Targets | Safety Liab. | Genetic Match | Kev Risk Scale |
|---|---:|---:|---|---|---:|---:|---|
| `NCT04341727` | FAIL (0) | 0.190 | Infectious / Immune | dacA, dacB, dacC | 0 | 0.26 | `scale2_target_engagement` |
| `NCT02117479` | FAIL (0) | 0.211 | Oncology | TYMS | 6 | 0.31 | `scale2_target_engagement` |
| `NCT02106546` | FAIL (0) | 0.212 | Oncology | FKBP1A, PARP1, PARP2 | 0 | 0.31 | `scale1_molecular_pk_toxicity` |
| `NCT02036515` | PASS (1) | 0.968 | Metabolic / Endocrine | SLC5A2 | 0 | 0.32 | `low_risk` |
| `NCT02738333` | PASS (1) | 0.966 | Infectious / Immune | IMPDH1, NS5b | 3 | 0.30 | `low_risk` |
| `NCT02226003` | PASS (1) | 0.965 | Metabolic / Endocrine | SLC5A2 | 0 | 0.32 | `low_risk` |

## Stage 4: Uncontaminated 2021–2025 Prospective Generalization

- **2021–2025 Phase I (`N = 32`):** Zero-Shot LLM `0.4844` vs. Mol+Clinical `0.4792` vs. **Murshid804 All 5 Scales `0.4062`** (PR-AUC `0.2349`) DeLong p = 0.5986 (`ns`) | **LoRA Clinical-Kev Stack `0.4219`** (DeLong vs Base LLM p = 0.4641 `ns`)
- **2021–2025 Phase II (`N = 119`):** Zero-Shot LLM `0.4429` vs. Mol+Clinical `0.6279` vs. **Murshid804 All 5 Scales `0.6458`** (PR-AUC `0.4538`) DeLong p = 0.02569 (`*`) | **LoRA Clinical-Kev Stack `0.6487`** (DeLong vs Base LLM p = 0.006076 `**`)
- **2021–2025 Phase III (`N = 171`):** Zero-Shot LLM `0.6159` vs. Mol+Clinical `0.7001` vs. **Murshid804 All 5 Scales `0.7024`** (PR-AUC `0.7545`) DeLong p = 0.1174 (`ns`) | **LoRA Clinical-Kev Stack `0.7722`** (DeLong vs Base LLM p = 0.0003069 `***`)
