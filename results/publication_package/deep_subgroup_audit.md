# Murshid804 Deep Oncology (Cancer) & Clinical Subgroup Audit

Pooled Held-Out Oncology Cohort across Phases I–III: **N = 1,153** (prevalence = `0.476`, ROC-AUC = **`0.7056`**, PR-AUC = **`0.6919`**).

### Oncology Broad Class (Solid Tumor vs. Hematologic — Pooled Phases I–III)

| Subgroup | N | Prev. | ROC-AUC | PR-AUC | Brier | Base LLM ROC | Delta ROC | DeLong p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Solid Tumor | 845 | 0.482 | **0.7006** | 0.6918 | 0.2188 | 0.5816 | +0.1190 | 3.46e-07 (`***`) |
| Hematologic | 308 | 0.461 | **0.7413** | 0.7174 | 0.2126 | 0.6039 | +0.1374 | 0.000426 (`***`) |

### Oncology Organ Subtypes (Pooled Phases I–III)

| Subgroup | N | Prev. | ROC-AUC | PR-AUC | Brier | Base LLM ROC | Delta ROC | DeLong p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GI / Hepatobiliary / Pancreatic | 357 | 0.457 | **0.6551** | 0.5981 | 0.2315 | 0.5907 | +0.0644 | 0.0904 (`ns`) |
| Hematologic (Leukemia/Lymphoma/Myeloma) | 308 | 0.461 | **0.7413** | 0.7174 | 0.2126 | 0.6039 | +0.1374 | 0.000426 (`***`) |
| Lung / Thoracic | 172 | 0.442 | **0.7166** | 0.6972 | 0.2122 | 0.5436 | +0.1730 | 0.00105 (`**`) |
| Breast | 131 | 0.565 | **0.7724** | 0.8200 | 0.2020 | 0.5774 | +0.1950 | 0.000589 (`***`) |
| Genitourinary (Prostate/Renal/Bladder) | 68 | 0.456 | **0.8361** | 0.8375 | 0.1753 | 0.7402 | +0.0959 | 0.115 (`ns`) |
| Melanoma / Skin | 60 | 0.417 | **0.5657** | 0.4916 | 0.2560 | 0.5451 | +0.0206 | 0.79 (`ns`) |
| Other / Pan-Solid Tumors | 37 | 0.676 | **0.7000** | 0.8589 | 0.1979 | 0.5867 | +0.1133 | 0.379 (`ns`) |

### Oncology Regimen Complexity (Monotherapy vs. Combination)

| Subgroup | N | Prev. | ROC-AUC | PR-AUC | Brier | Base LLM ROC | Delta ROC | DeLong p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Combination (>=2 drugs) | 766 | 0.492 | **0.7151** | 0.7153 | 0.2146 | 0.5637 | +0.1514 | 6.6e-10 (`***`) |
| Monotherapy (1 drug) | 387 | 0.444 | **0.6819** | 0.6375 | 0.2222 | 0.6223 | +0.0595 | 0.0769 (`ns`) |

### Oncology Sponsor Class (Industry vs. Academic/NIH)

| Subgroup | N | Prev. | ROC-AUC | PR-AUC | Brier | Base LLM ROC | Delta ROC | DeLong p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Academic / NIH / Network | 639 | 0.410 | **0.6650** | 0.5631 | 0.2230 | 0.5671 | +0.0979 | 0.000341 (`***`) |
| Industry Sponsor | 440 | 0.571 | **0.7435** | 0.7886 | 0.2068 | 0.5823 | +0.1612 | 9.24e-07 (`***`) |

### All Trials — Target Mapping, Organ Safety & Genetic Support Strata

| Subgroup | N | Prev. | ROC-AUC | PR-AUC | Brier | Base LLM ROC | Delta ROC | DeLong p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mapped Protein Target (Scale 2) | 1843 | 0.607 | **0.7907** | 0.8578 | 0.1814 | 0.6122 | +0.1785 | 1.5e-34 (`***`) |
| Unmapped Target | 1584 | 0.634 | **0.7698** | 0.8457 | 0.1850 | 0.5940 | +0.1758 | 6.21e-29 (`***`) |
| >=5 Safety Liabilities (High) | 795 | 0.616 | **0.7806** | 0.8505 | 0.1843 | 0.6159 | +0.1647 | 6.88e-13 (`***`) |
| 0 Safety Liabilities | 646 | 0.615 | **0.7947** | 0.8650 | 0.1785 | 0.6155 | +0.1792 | 3.8e-14 (`***`) |
| 1–4 Safety Liabilities | 402 | 0.577 | **0.8052** | 0.8611 | 0.1806 | 0.6123 | +0.1929 | 4.63e-10 (`***`) |
| Low/No Genetic Support (< 0.50) | 1442 | 0.587 | **0.7763** | 0.8385 | 0.1892 | 0.6058 | +0.1705 | 9.45e-24 (`***`) |
| Genetically Supported (match >= 0.50) | 401 | 0.678 | **0.8281** | 0.9071 | 0.1534 | 0.6054 | +0.2228 | 6.39e-14 (`***`) |

- **Oncology Phase I (`N = 303`, prev `0.442`):** ROC-AUC **`0.6535`** | PR-AUC **`0.5964`** | Brier `0.2397`
- **Oncology Phase II (`N = 649`, prev `0.456`):** ROC-AUC **`0.7062`** | PR-AUC **`0.6679`** | Brier `0.2167`
- **Oncology Phase III (`N = 201`, prev `0.592`):** ROC-AUC **`0.7969`** | PR-AUC **`0.8503`** | Brier `0.1848`

