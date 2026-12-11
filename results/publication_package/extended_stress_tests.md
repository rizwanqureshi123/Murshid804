# Murshid804 Reviewer Stress Tests (Cold-Start, Decision Curve Analysis & Within-Protocol Audit)

Strict cross-phase pre-2014 reference universe: **1,488** unique SMILES, **532** unique UniProt targets across all train+valid splits (Phases I–III).

### Strict Cold-Start Drug Generalization (Pooled Phases I–III)

| Subgroup | N | Prev. | ROC-AUC | PR-AUC | Brier | Base LLM ROC | Delta ROC | DeLong p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Seen Drug (>=1 SMILES in pre-2014) | 3210 | 0.618 | **0.7817** | 0.8532 | 0.1835 | 0.6073 | +0.1743 | 1.48e-56 (`***`) |
| Strictly Unseen Drug (0 SMILES overlap) | 217 | 0.641 | **0.7897** | 0.8558 | 0.1765 | 0.5797 | +0.2100 | 2.04e-06 (`***`) |

### Strict Cold-Start Protein-Target Generalization (Pooled Phases I–III)

| Subgroup | N | Prev. | ROC-AUC | PR-AUC | Brier | Base LLM ROC | Delta ROC | DeLong p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Seen Target (>=1 UniProt in pre-2014) | 1731 | 0.616 | **0.7924** | 0.8626 | 0.1795 | 0.6166 | +0.1758 | 2.94e-32 (`***`) |
| Strictly Unseen Target (0 UniProt overlap) | 112 | 0.473 | **0.7691** | 0.7707 | 0.2117 | 0.6356 | +0.1335 | 0.0726 (`ns`) |

- **Phase I:** Unseen Drugs (`n=48`): ROC **0.7324** / PR 0.8068 | Unseen Targets (`n=35`): ROC **0.6833** / PR 0.7885
- **Phase II:** Unseen Drugs (`n=119`): ROC **0.7892** / PR 0.8152 | Unseen Targets (`n=54`): ROC **0.7382** / PR 0.6889
- **Phase III:** Unseen Drugs (`n=50`): ROC **0.7972** / PR 0.9178 | Unseen Targets (`n=23`): ROC **0.8692** / PR 0.8982

### Within-Protocol Allocation (Randomized vs. Non-Randomized/Single-Arm)

| Subgroup | N | Prev. | ROC-AUC | PR-AUC | Brier | Base LLM ROC | Delta ROC | DeLong p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Randomized (RCT) | 2225 | 0.659 | **0.7973** | 0.8778 | 0.1709 | 0.6057 | +0.1915 | 1.53e-49 (`***`) |
| Non-Randomized / Single-Arm | 958 | 0.530 | **0.7307** | 0.7659 | 0.2092 | 0.5860 | +0.1447 | 1e-10 (`***`) |

### Within-Protocol Masking (Blinded vs. Open-Label)

| Subgroup | N | Prev. | ROC-AUC | PR-AUC | Brier | Base LLM ROC | Delta ROC | DeLong p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Blinded (Single–Quadruple) | 1739 | 0.673 | **0.7996** | 0.8881 | 0.1674 | 0.5961 | +0.2034 | 2.83e-41 (`***`) |
| Open-Label | 1446 | 0.555 | **0.7516** | 0.7965 | 0.2006 | 0.5960 | +0.1557 | 1.69e-19 (`***`) |

### Within-Protocol Control Arm

| Subgroup | N | Prev. | ROC-AUC | PR-AUC | Brier | Base LLM ROC | Delta ROC | DeLong p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Controlled Arm | 1911 | 0.658 | **0.8080** | 0.8872 | 0.1680 | 0.6150 | +0.1929 | 7.27e-44 (`***`) |
| Uncontrolled / Single-Arm | 1277 | 0.563 | **0.7417** | 0.7907 | 0.2041 | 0.5847 | +0.1569 | 1.52e-17 (`***`) |

### Within-Protocol Geography (Multinational vs. Single-Country)

| Subgroup | N | Prev. | ROC-AUC | PR-AUC | Brier | Base LLM ROC | Delta ROC | DeLong p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single-Country (1 country) | 1905 | 0.591 | **0.7634** | 0.8239 | 0.1935 | 0.5905 | +0.1729 | 1.94e-33 (`***`) |
| Multinational (>=2 countries) | 1088 | 0.658 | **0.8166** | 0.8873 | 0.1682 | 0.6046 | +0.2120 | 1.89e-25 (`***`) |

### Decision Curve Analysis (DCA — Net Benefit & Futile Trials Avoided per 100)

| Phase | Threshold $p_t$ | Murshid804 NB | Base LLM NB | Advance-All NB | Gain vs. Best Default | Net Futile Avoided / 100 |
|---|---:|---:|---:|---:|---:|---:|
| Phase I | 0.40 | **+0.2849** | +0.2562 | +0.2557 | +0.0292 | **+4.4** |
| Phase I | 0.50 | **+0.1962** | +0.1212 | +0.1069 | +0.0893 | **+8.9** |
| Phase I | 0.60 | **+0.1388** | -0.0678 | -0.1164 | +0.1388 | **+17.0** |
| Phase I | 0.70 | **+0.0494** | -0.2100 | -0.4886 | +0.0494 | **+23.1** |
| Phase I | 0.75 | **-0.0175** | -0.2616 | -0.7863 | -0.0175 | **+25.6** |
| Phase II | 0.40 | **+0.3053** | +0.2652 | +0.2584 | +0.0470 | **+7.0** |
| Phase II | 0.50 | **+0.2406** | +0.1306 | +0.1100 | +0.1306 | **+13.1** |
| Phase II | 0.60 | **+0.1910** | -0.0620 | -0.1124 | +0.1910 | **+20.2** |
| Phase II | 0.70 | **+0.1272** | -0.2453 | -0.4833 | +0.1272 | **+26.2** |
| Phase II | 0.75 | **+0.1058** | -0.3029 | -0.7799 | +0.1058 | **+29.5** |
| Phase III | 0.40 | **+0.5989** | +0.5803 | +0.5826 | +0.0163 | **+2.4** |
| Phase III | 0.50 | **+0.5576** | +0.4974 | +0.4991 | +0.0585 | **+5.8** |
| Phase III | 0.60 | **+0.4987** | +0.3726 | +0.3739 | +0.1248 | **+8.3** |
| Phase III | 0.70 | **+0.4282** | +0.1853 | +0.1652 | +0.2629 | **+11.3** |
| Phase III | 0.75 | **+0.3717** | +0.1030 | -0.0018 | +0.3717 | **+12.4** |

