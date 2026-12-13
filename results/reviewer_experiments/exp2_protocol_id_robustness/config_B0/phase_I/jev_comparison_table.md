# Phase I Decision Layer Comparison (Murshid804)

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Protein-HINT | 0.6607 | 0.6047 | 0.6856 | 0.2397 | 0.0429 |
| Jev Zero-Shot | 0.6414 | 0.6052 | 0.7069 | 0.2861 | 0.2145 |
| Jev Hybrid Direct | 0.6429 | 0.6095 | 0.7044 | 0.2776 | 0.1993 |
| Jev/Kev Hybrid (Platt-Calibrated) | 0.6429 | 0.6095 | 0.7129 | 0.2415 | 0.0363 |
| Murshid804 + Calibrated Kev Fusion | 0.6607 | 0.6047 | 0.6856 | 0.2397 | 0.0429 |
| Murshid804 + 5-Scale Kev Stack | 0.6643 | 0.6304 | 0.6873 | 0.2413 | 0.0748 |

Validation-fitted fusion weights: `Murshid804=1.00`, `Calibrated Kev=0.00`

## Confidence-Gated Triage Curve (Auto-Decide vs. Defer Borderline Trials)

| Conf >= tau | Coverage | Auto-Decided | Deferred | Accuracy | F1 | Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 100.0% | 627 | 0 | 0.5774 | 0.6856 | 0.2397 |
| 0.2 | 49.1% | 308 | 319 | 0.6364 | 0.7676 | 0.2296 |
| 0.4 | 16.0% | 100 | 527 | 0.7100 | 0.8284 | 0.2010 |
| 0.6 | 2.4% | 15 | 612 | 0.9333 | 0.9655 | 0.0712 |
| 0.8 | 0.5% | 3 | 624 | 1.0000 | 1.0000 | 0.0043 |

## Kev Decision & Primary Biological Failure-Scale Attribution

- Decisions: `BORDERLINE_REVIEW`: 471, `PASS`: 150, `FAIL`: 6
- Primary Risk Scales: `low_risk`: 330, `scale2_target_engagement`: 237, `scale5_clinical_genetics_recruitment`: 43, `scale1_molecular_pk_toxicity`: 14, `scale4_organ_safety_essentiality`: 3
