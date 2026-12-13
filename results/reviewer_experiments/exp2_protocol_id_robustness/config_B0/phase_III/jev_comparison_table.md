# Phase III Decision Layer Comparison (Murshid804)

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Protein-HINT | 0.8820 | 0.7270 | 0.8312 | 0.1727 | 0.0740 |
| Jev Zero-Shot | 0.8655 | 0.6847 | 0.8470 | 0.1942 | 0.1321 |
| Jev Hybrid Direct | 0.8782 | 0.7084 | 0.8494 | 0.1866 | 0.1144 |
| Jev/Kev Hybrid (Platt-Calibrated) | 0.8782 | 0.7084 | 0.8509 | 0.1820 | 0.0934 |
| Murshid804 + Calibrated Kev Fusion | 0.8827 | 0.7285 | 0.8329 | 0.1715 | 0.0730 |
| Murshid804 + 5-Scale Kev Stack | 0.9079 | 0.7747 | 0.8560 | 0.1565 | 0.0416 |

Validation-fitted fusion weights: `Murshid804=0.93`, `Calibrated Kev=0.07`

## Confidence-Gated Triage Curve (Auto-Decide vs. Defer Borderline Trials)

| Conf >= tau | Coverage | Auto-Decided | Deferred | Accuracy | F1 | Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 100.0% | 1146 | 0 | 0.7408 | 0.8329 | 0.1715 |
| 0.2 | 81.2% | 931 | 215 | 0.7820 | 0.8693 | 0.1546 |
| 0.4 | 53.4% | 612 | 534 | 0.8824 | 0.9374 | 0.1076 |
| 0.6 | 30.2% | 346 | 800 | 0.9104 | 0.9531 | 0.0844 |
| 0.8 | 4.1% | 47 | 1099 | 1.0000 | 1.0000 | 0.0079 |

## Kev Decision & Primary Biological Failure-Scale Attribution

- Decisions: `PASS`: 705, `BORDERLINE_REVIEW`: 439, `FAIL`: 2
- Primary Risk Scales: `low_risk`: 845, `scale2_target_engagement`: 275, `scale5_clinical_genetics_recruitment`: 24, `scale1_molecular_pk_toxicity`: 2
