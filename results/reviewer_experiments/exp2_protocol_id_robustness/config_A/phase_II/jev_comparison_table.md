# Phase II Decision Layer Comparison (Murshid804)

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Protein-HINT | 0.7609 | 0.7082 | 0.6863 | 0.2161 | 0.0331 |
| Jev Zero-Shot | 0.7429 | 0.7002 | 0.7184 | 0.3114 | 0.2884 |
| Jev Hybrid Direct | 0.7340 | 0.6976 | 0.7215 | 0.2901 | 0.2549 |
| Jev/Kev Hybrid (Platt-Calibrated) | 0.7340 | 0.6976 | 0.7187 | 0.2316 | 0.0933 |
| Murshid804 + Calibrated Kev Fusion | 0.7609 | 0.7082 | 0.6863 | 0.2161 | 0.0331 |
| Murshid804 + 5-Scale Kev Stack | 0.7908 | 0.7476 | 0.7141 | 0.2021 | 0.0182 |

Validation-fitted fusion weights: `Murshid804=1.00`, `Calibrated Kev=0.00`

## Confidence-Gated Triage Curve (Auto-Decide vs. Defer Borderline Trials)

| Conf >= tau | Coverage | Auto-Decided | Deferred | Accuracy | F1 | Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 100.0% | 1654 | 0 | 0.6457 | 0.6863 | 0.2161 |
| 0.2 | 63.3% | 1047 | 607 | 0.7106 | 0.7570 | 0.1968 |
| 0.4 | 26.9% | 445 | 1209 | 0.8022 | 0.8503 | 0.1570 |
| 0.6 | 3.8% | 63 | 1591 | 0.9048 | 0.9362 | 0.0920 |
| 0.8 | 0.0% | 0 | 1654 | — | — | — |

## Kev Decision & Primary Biological Failure-Scale Attribution

- Decisions: `BORDERLINE_REVIEW`: 1201, `PASS`: 444, `FAIL`: 9
- Primary Risk Scales: `scale2_target_engagement`: 788, `low_risk`: 616, `scale1_molecular_pk_toxicity`: 150, `scale5_clinical_genetics_recruitment`: 90, `scale3_pathway_redundancy`: 7, `scale4_organ_safety_essentiality`: 3
