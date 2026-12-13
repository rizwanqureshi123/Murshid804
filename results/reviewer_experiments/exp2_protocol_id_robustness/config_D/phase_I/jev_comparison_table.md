# Phase I Decision Layer Comparison (Murshid804)

| Model | PR-AUC | ROC-AUC | F1 @ 0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Protein-HINT | 0.7010 | 0.6643 | 0.6935 | 0.2281 | 0.0311 |
| Jev Zero-Shot | 0.6512 | 0.6188 | 0.7138 | 0.3285 | 0.2956 |
| Jev Hybrid Direct | 0.6487 | 0.6207 | 0.7146 | 0.3119 | 0.2732 |
| Jev/Kev Hybrid (Platt-Calibrated) | 0.6487 | 0.6207 | 0.7144 | 0.2428 | 0.0794 |
| Murshid804 + Calibrated Kev Fusion | 0.7010 | 0.6643 | 0.6935 | 0.2281 | 0.0311 |
| Murshid804 + 5-Scale Kev Stack | 0.7027 | 0.6733 | 0.6974 | 0.2261 | 0.0355 |

Validation-fitted fusion weights: `Murshid804=1.00`, `Calibrated Kev=0.00`

## Confidence-Gated Triage Curve (Auto-Decide vs. Defer Borderline Trials)

| Conf >= tau | Coverage | Auto-Decided | Deferred | Accuracy | F1 | Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 100.0% | 627 | 0 | 0.6364 | 0.6935 | 0.2281 |
| 0.2 | 66.8% | 419 | 208 | 0.6611 | 0.7543 | 0.2205 |
| 0.4 | 25.5% | 160 | 467 | 0.7250 | 0.8382 | 0.1977 |
| 0.6 | 2.2% | 14 | 613 | 0.8571 | 0.9231 | 0.1191 |
| 0.8 | 0.3% | 2 | 625 | 1.0000 | 1.0000 | 0.0061 |

## Kev Decision & Primary Biological Failure-Scale Attribution

- Decisions: `BORDERLINE_REVIEW`: 432, `PASS`: 193, `FAIL`: 2
- Primary Risk Scales: `low_risk`: 271, `scale2_target_engagement`: 189, `scale1_molecular_pk_toxicity`: 137, `scale5_clinical_genetics_recruitment`: 29, `scale4_organ_safety_essentiality`: 1
