# Phase III Decision Layer Comparison (Murshid804)

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Protein-HINT | 0.8901 | 0.7454 | 0.8387 | 0.1680 | 0.0774 |
| Jev Zero-Shot | 0.8799 | 0.7313 | 0.8527 | 0.2024 | 0.1701 |
| Jev Hybrid Direct | 0.8872 | 0.7428 | 0.8533 | 0.1949 | 0.1519 |
| Jev/Kev Hybrid (Platt-Calibrated) | 0.8872 | 0.7428 | 0.8546 | 0.1831 | 0.1301 |
| Murshid804 + Calibrated Kev Fusion | 0.8901 | 0.7454 | 0.8387 | 0.1680 | 0.0774 |
| Murshid804 + 5-Scale Kev Stack | 0.9132 | 0.8047 | 0.8664 | 0.1438 | 0.0271 |

Validation-fitted fusion weights: `Murshid804=1.00`, `Calibrated Kev=0.00`

## Confidence-Gated Triage Curve (Auto-Decide vs. Defer Borderline Trials)

| Conf >= tau | Coverage | Auto-Decided | Deferred | Accuracy | F1 | Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 100.0% | 1146 | 0 | 0.7487 | 0.8387 | 0.1680 |
| 0.2 | 78.3% | 897 | 249 | 0.8049 | 0.8857 | 0.1446 |
| 0.4 | 51.7% | 593 | 553 | 0.9039 | 0.9490 | 0.0971 |
| 0.6 | 28.3% | 324 | 822 | 0.9198 | 0.9582 | 0.0795 |
| 0.8 | 1.1% | 12 | 1134 | 1.0000 | 1.0000 | 0.0077 |

## Kev Decision & Primary Biological Failure-Scale Attribution

- Decisions: `PASS`: 808, `BORDERLINE_REVIEW`: 336, `FAIL`: 2
- Primary Risk Scales: `low_risk`: 836, `scale2_target_engagement`: 288, `scale5_clinical_genetics_recruitment`: 20, `scale1_molecular_pk_toxicity`: 2
