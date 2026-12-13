# Phase I Decision Layer Comparison (Murshid804)

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Protein-HINT | 0.7150 | 0.6808 | 0.7105 | 0.2242 | 0.0283 |
| Jev Zero-Shot | 0.6568 | 0.6262 | 0.7144 | 0.3265 | 0.2963 |
| Jev Hybrid Direct | 0.6630 | 0.6319 | 0.7158 | 0.3163 | 0.2858 |
| Jev/Kev Hybrid (Platt-Calibrated) | 0.6630 | 0.6319 | 0.7170 | 0.2430 | 0.0825 |
| Murshid804 + Calibrated Kev Fusion | 0.7150 | 0.6808 | 0.7105 | 0.2242 | 0.0283 |
| Murshid804 + 5-Scale Kev Stack | 0.7108 | 0.6865 | 0.7011 | 0.2216 | 0.0233 |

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

- Decisions: `BORDERLINE_REVIEW`: 423, `PASS`: 201, `FAIL`: 3
- Primary Risk Scales: `low_risk`: 240, `scale1_molecular_pk_toxicity`: 204, `scale2_target_engagement`: 161, `scale5_clinical_genetics_recruitment`: 21, `scale4_organ_safety_essentiality`: 1
