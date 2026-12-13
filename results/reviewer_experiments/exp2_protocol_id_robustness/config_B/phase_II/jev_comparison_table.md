# Phase II Decision Layer Comparison (Murshid804)

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Protein-HINT | 0.7360 | 0.6834 | 0.6620 | 0.2241 | 0.0428 |
| Jev Zero-Shot | 0.7262 | 0.6855 | 0.7191 | 0.3244 | 0.3064 |
| Jev Hybrid Direct | 0.7233 | 0.6870 | 0.7206 | 0.2978 | 0.2661 |
| Jev/Kev Hybrid (Platt-Calibrated) | 0.7233 | 0.6870 | 0.7035 | 0.2347 | 0.0893 |
| Murshid804 + Calibrated Kev Fusion | 0.7360 | 0.6834 | 0.6620 | 0.2241 | 0.0428 |
| Murshid804 + 5-Scale Kev Stack | 0.7843 | 0.7355 | 0.6976 | 0.2068 | 0.0282 |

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

- Decisions: `BORDERLINE_REVIEW`: 1202, `PASS`: 444, `FAIL`: 8
- Primary Risk Scales: `scale2_target_engagement`: 778, `low_risk`: 675, `scale1_molecular_pk_toxicity`: 114, `scale5_clinical_genetics_recruitment`: 80, `scale3_pathway_redundancy`: 7
