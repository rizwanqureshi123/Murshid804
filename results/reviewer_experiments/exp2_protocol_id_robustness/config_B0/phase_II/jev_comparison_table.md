# Phase II Decision Layer Comparison (Murshid804)

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Protein-HINT | 0.7022 | 0.6526 | 0.6558 | 0.2303 | 0.0396 |
| Jev Zero-Shot | 0.6858 | 0.6317 | 0.7199 | 0.2932 | 0.2357 |
| Jev Hybrid Direct | 0.6924 | 0.6394 | 0.7163 | 0.2792 | 0.2050 |
| Jev/Kev Hybrid (Platt-Calibrated) | 0.6924 | 0.6394 | 0.6076 | 0.2429 | 0.0829 |
| Murshid804 + Calibrated Kev Fusion | 0.7037 | 0.6543 | 0.6536 | 0.2298 | 0.0358 |
| Murshid804 + 5-Scale Kev Stack | 0.7360 | 0.6731 | 0.6382 | 0.2259 | 0.0439 |

Validation-fitted fusion weights: `Murshid804=0.95`, `Calibrated Kev=0.05`

## Confidence-Gated Triage Curve (Auto-Decide vs. Defer Borderline Trials)

| Conf >= tau | Coverage | Auto-Decided | Deferred | Accuracy | F1 | Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 100.0% | 1654 | 0 | 0.6040 | 0.6536 | 0.2298 |
| 0.2 | 54.0% | 894 | 760 | 0.6823 | 0.7370 | 0.2120 |
| 0.4 | 19.1% | 316 | 1338 | 0.7500 | 0.8308 | 0.1836 |
| 0.6 | 3.0% | 49 | 1605 | 0.8367 | 0.9111 | 0.1398 |
| 0.8 | 0.0% | 0 | 1654 | — | — | — |

## Kev Decision & Primary Biological Failure-Scale Attribution

- Decisions: `BORDERLINE_REVIEW`: 1218, `PASS`: 425, `FAIL`: 11
- Primary Risk Scales: `scale2_target_engagement`: 799, `low_risk`: 732, `scale5_clinical_genetics_recruitment`: 99, `scale1_molecular_pk_toxicity`: 17, `scale4_organ_safety_essentiality`: 6, `scale3_pathway_redundancy`: 1
