# Phase III Decision Layer Comparison (Murshid804)

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Protein-HINT | 0.8901 | 0.7454 | 0.8387 | 0.1680 | 0.0774 |
| Jev Zero-Shot | 0.8966 | 0.7696 | 0.8570 | 0.1938 | 0.1596 |
| Jev Hybrid Direct | 0.8988 | 0.7702 | 0.8569 | 0.1842 | 0.1338 |
| Jev/Kev Hybrid (Platt-Calibrated) | 0.8988 | 0.7702 | 0.8567 | 0.1757 | 0.1285 |
| Murshid804 + Calibrated Kev Fusion | 0.8910 | 0.7469 | 0.8398 | 0.1675 | 0.0751 |
| Murshid804 + 5-Scale Kev Stack | 0.9156 | 0.8103 | 0.8712 | 0.1418 | 0.0349 |

Validation-fitted fusion weights: `Murshid804=0.96`, `Calibrated Kev=0.04`

## Confidence-Gated Triage Curve (Auto-Decide vs. Defer Borderline Trials)

| Conf >= tau | Coverage | Auto-Decided | Deferred | Accuracy | F1 | Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 100.0% | 1146 | 0 | 0.7496 | 0.8398 | 0.1675 |
| 0.2 | 78.1% | 895 | 251 | 0.8067 | 0.8877 | 0.1438 |
| 0.4 | 51.9% | 595 | 551 | 0.9042 | 0.9493 | 0.0974 |
| 0.6 | 27.9% | 320 | 826 | 0.9187 | 0.9577 | 0.0805 |
| 0.8 | 0.7% | 8 | 1138 | 1.0000 | 1.0000 | 0.0080 |

## Kev Decision & Primary Biological Failure-Scale Attribution

- Decisions: `PASS`: 818, `BORDERLINE_REVIEW`: 326, `FAIL`: 2
- Primary Risk Scales: `low_risk`: 832, `scale2_target_engagement`: 287, `scale5_clinical_genetics_recruitment`: 24, `scale4_organ_safety_essentiality`: 2, `scale1_molecular_pk_toxicity`: 1
