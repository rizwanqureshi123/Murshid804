# Phase II Decision Layer Comparison (Murshid804)

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Protein-HINT | 0.7360 | 0.6834 | 0.6620 | 0.2241 | 0.0428 |
| Jev Zero-Shot | 0.7050 | 0.6627 | 0.7185 | 0.3278 | 0.3086 |
| Jev Hybrid Direct | 0.7096 | 0.6702 | 0.7189 | 0.3089 | 0.2767 |
| Jev/Kev Hybrid (Platt-Calibrated) | 0.7096 | 0.6702 | 0.5528 | 0.2437 | 0.0933 |
| Murshid804 + Calibrated Kev Fusion | 0.7360 | 0.6834 | 0.6620 | 0.2241 | 0.0428 |
| Murshid804 + 5-Scale Kev Stack | 0.7808 | 0.7249 | 0.6740 | 0.2107 | 0.0479 |

Validation-fitted fusion weights: `Murshid804=1.00`, `Calibrated Kev=0.00`

## Confidence-Gated Triage Curve (Auto-Decide vs. Defer Borderline Trials)

| Conf >= tau | Coverage | Auto-Decided | Deferred | Accuracy | F1 | Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 100.0% | 1654 | 0 | 0.6239 | 0.6620 | 0.2241 |
| 0.2 | 58.1% | 961 | 693 | 0.6899 | 0.7230 | 0.2075 |
| 0.4 | 18.7% | 310 | 1344 | 0.7935 | 0.8325 | 0.1640 |
| 0.6 | 0.8% | 13 | 1641 | 0.9231 | 0.9412 | 0.0854 |
| 0.8 | 0.0% | 0 | 1654 | — | — | — |

## Kev Decision & Primary Biological Failure-Scale Attribution

- Decisions: `BORDERLINE_REVIEW`: 1153, `PASS`: 488, `FAIL`: 13
- Primary Risk Scales: `scale2_target_engagement`: 841, `low_risk`: 658, `scale5_clinical_genetics_recruitment`: 92, `scale1_molecular_pk_toxicity`: 60, `scale3_pathway_redundancy`: 3
