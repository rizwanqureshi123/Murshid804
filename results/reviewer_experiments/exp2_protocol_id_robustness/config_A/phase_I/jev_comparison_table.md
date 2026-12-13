# Phase I Decision Layer Comparison (Murshid804)

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Protein-HINT | 0.7150 | 0.6808 | 0.7105 | 0.2242 | 0.0283 |
| Jev Zero-Shot | 0.6650 | 0.6560 | 0.7159 | 0.3180 | 0.2941 |
| Jev Hybrid Direct | 0.6751 | 0.6616 | 0.7188 | 0.3076 | 0.2775 |
| Jev/Kev Hybrid (Platt-Calibrated) | 0.6751 | 0.6616 | 0.7200 | 0.2411 | 0.1093 |
| Murshid804 + Calibrated Kev Fusion | 0.7150 | 0.6808 | 0.7105 | 0.2242 | 0.0283 |
| Murshid804 + 5-Scale Kev Stack | 0.7079 | 0.6852 | 0.7139 | 0.2220 | 0.0385 |

Validation-fitted fusion weights: `Murshid804=1.00`, `Calibrated Kev=0.00`

## Confidence-Gated Triage Curve (Auto-Decide vs. Defer Borderline Trials)

| Conf >= tau | Coverage | Auto-Decided | Deferred | Accuracy | F1 | Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 100.0% | 627 | 0 | 0.6555 | 0.7105 | 0.2242 |
| 0.2 | 65.4% | 410 | 217 | 0.6854 | 0.7795 | 0.2129 |
| 0.4 | 24.2% | 152 | 475 | 0.7368 | 0.8473 | 0.1908 |
| 0.6 | 1.6% | 10 | 617 | 0.8000 | 0.8889 | 0.1514 |
| 0.8 | 0.0% | 0 | 627 | — | — | — |

## Kev Decision & Primary Biological Failure-Scale Attribution

- Decisions: `BORDERLINE_REVIEW`: 434, `PASS`: 191, `FAIL`: 2
- Primary Risk Scales: `scale1_molecular_pk_toxicity`: 276, `low_risk`: 210, `scale2_target_engagement`: 130, `scale5_clinical_genetics_recruitment`: 10, `scale4_organ_safety_essentiality`: 1
