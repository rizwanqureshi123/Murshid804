# Phase III Decision Layer Comparison (Murshid804)

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Protein-HINT | 0.8930 | 0.7547 | 0.8423 | 0.1643 | 0.0684 |
| Jev Zero-Shot | 0.8924 | 0.7576 | 0.8530 | 0.1962 | 0.1606 |
| Jev Hybrid Direct | 0.8962 | 0.7581 | 0.8530 | 0.1913 | 0.1481 |
| Jev/Kev Hybrid (Platt-Calibrated) | 0.8962 | 0.7581 | 0.8530 | 0.1814 | 0.1443 |
| Murshid804 + Calibrated Kev Fusion | 0.8930 | 0.7547 | 0.8423 | 0.1643 | 0.0684 |
| Murshid804 + 5-Scale Kev Stack | 0.9194 | 0.8159 | 0.8702 | 0.1404 | 0.0342 |

Validation-fitted fusion weights: `Murshid804=1.00`, `Calibrated Kev=0.00`

## Confidence-Gated Triage Curve (Auto-Decide vs. Defer Borderline Trials)

| Conf >= tau | Coverage | Auto-Decided | Deferred | Accuracy | F1 | Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 100.0% | 1146 | 0 | 0.7531 | 0.8423 | 0.1643 |
| 0.2 | 77.3% | 886 | 260 | 0.8149 | 0.8927 | 0.1392 |
| 0.4 | 54.0% | 619 | 527 | 0.8998 | 0.9472 | 0.0984 |
| 0.6 | 29.6% | 339 | 807 | 0.9233 | 0.9601 | 0.0768 |
| 0.8 | 1.0% | 11 | 1135 | 1.0000 | 1.0000 | 0.0072 |

## Kev Decision & Primary Biological Failure-Scale Attribution

- Decisions: `PASS`: 788, `BORDERLINE_REVIEW`: 356, `FAIL`: 2
- Primary Risk Scales: `low_risk`: 793, `scale2_target_engagement`: 321, `scale5_clinical_genetics_recruitment`: 29, `scale1_molecular_pk_toxicity`: 2, `scale4_organ_safety_essentiality`: 1
