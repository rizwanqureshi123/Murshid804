# Phase III Decision Layer Comparison (Murshid804)

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Protein-HINT | 0.8930 | 0.7547 | 0.8423 | 0.1643 | 0.0684 |
| Jev Zero-Shot | 0.9085 | 0.7885 | 0.8580 | 0.1817 | 0.1383 |
| Jev Hybrid Direct | 0.9071 | 0.7884 | 0.8573 | 0.1752 | 0.1241 |
| Jev/Kev Hybrid (Platt-Calibrated) | 0.9071 | 0.7884 | 0.8598 | 0.1698 | 0.1198 |
| Murshid804 + Calibrated Kev Fusion | 0.8963 | 0.7625 | 0.8481 | 0.1626 | 0.0637 |
| Murshid804 + 5-Scale Kev Stack | 0.9231 | 0.8234 | 0.8764 | 0.1379 | 0.0353 |

Validation-fitted fusion weights: `Murshid804=0.85`, `Calibrated Kev=0.15`

## Confidence-Gated Triage Curve (Auto-Decide vs. Defer Borderline Trials)

| Conf >= tau | Coverage | Auto-Decided | Deferred | Accuracy | F1 | Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 100.0% | 1146 | 0 | 0.7574 | 0.8481 | 0.1626 |
| 0.2 | 74.9% | 858 | 288 | 0.8333 | 0.9070 | 0.1337 |
| 0.4 | 54.6% | 626 | 520 | 0.8930 | 0.9435 | 0.1026 |
| 0.6 | 27.2% | 312 | 834 | 0.9327 | 0.9652 | 0.0725 |
| 0.8 | 0.2% | 2 | 1144 | 1.0000 | 1.0000 | 0.0094 |

## Kev Decision & Primary Biological Failure-Scale Attribution

- Decisions: `PASS`: 784, `BORDERLINE_REVIEW`: 358, `FAIL`: 4
- Primary Risk Scales: `low_risk`: 797, `scale2_target_engagement`: 309, `scale5_clinical_genetics_recruitment`: 31, `scale1_molecular_pk_toxicity`: 7, `scale4_organ_safety_essentiality`: 2
