# Experiment 1: Corrected Calibration & Stacking (Excluding 106 Cross-Phase Exposed Validation IDs)

Refits Platt calibration, convex fusion, and the 5-scale L2 meta-stacker strictly on validation trials with **zero overlap** against *any* phase's pre-2014 LoRA training set, then evaluates on the unchanged held-out test cohorts (`N = 3,427`, `0` test overlap).

## Phase I (Test N = 627; Valid: 117 total → **75 clean**, 42 excluded; Test overlap = 0)

| Model / Fit | AUROC [95% CI] | AP / PR-AUC [95% CI] | Brier [95% CI] | ECE [95% CI] |
|---|---:|---:|---:|---:|
| Original 5-Scale Stack (all 117 val) | 0.6939 [0.6559, 0.7350] | 0.7170 [0.6614, 0.7671] | 0.2204 [0.2073, 0.2329] | 0.0454 [0.0342, 0.0898] |
| **Corrected 5-Scale Stack (75 clean val)** | **0.6852 [0.6457, 0.7289]** | **0.7079 [0.6492, 0.7601]** | **0.2220 [0.2094, 0.2347]** | **0.0385 [0.0272, 0.0835]** |
| Corrected Platt-Calibrated Kev (75 clean val) | 0.6616 [0.6179, 0.7037] | 0.6751 [0.6187, 0.7326] | 0.2411 [0.2342, 0.2486] | 0.1093 [0.0714, 0.1446] |
| Corrected Convex Fusion (75 clean val, w_hint=1.00) | 0.6808 [0.6402, 0.7228] | 0.7150 [0.6613, 0.7666] | 0.2242 [0.2129, 0.2352] | 0.0283 [0.0212, 0.0753] |

- **Corrected vs. Original Stack:** $\Delta$AUROC = `-0.0087` (`p = 0.135`, `ns`), $\Delta$Brier = `+0.0016`
- **Corrected Stack vs. Stage 3A Hybrid:** $\Delta$AUROC = `+0.0044` (`p = 0.769`, `ns`), $\Delta$AP = `-0.0071`
- **Corrected Stack vs. Base Zero-Shot LLM:** $\Delta$AUROC = `+0.1195` (`p = 5.39e-06`, `***`)

## Phase II (Test N = 1,654; Valid: 446 total → **395 clean**, 51 excluded; Test overlap = 0)

| Model / Fit | AUROC [95% CI] | AP / PR-AUC [95% CI] | Brier [95% CI] | ECE [95% CI] |
|---|---:|---:|---:|---:|
| Original 5-Scale Stack (all 446 val) | 0.7514 [0.7266, 0.7728] | 0.7933 [0.7639, 0.8190] | 0.2007 [0.1927, 0.2098] | 0.0158 [0.0173, 0.0464] |
| **Corrected 5-Scale Stack (395 clean val)** | **0.7476 [0.7225, 0.7691]** | **0.7908 [0.7619, 0.8174]** | **0.2021 [0.1944, 0.2108]** | **0.0182 [0.0177, 0.0471]** |
| Corrected Platt-Calibrated Kev (395 clean val) | 0.6976 [0.6717, 0.7227] | 0.7340 [0.7025, 0.7639] | 0.2316 [0.2278, 0.2354] | 0.0933 [0.0718, 0.1171] |
| Corrected Convex Fusion (395 clean val, w_hint=1.00) | 0.7082 [0.6833, 0.7313] | 0.7609 [0.7314, 0.7879] | 0.2161 [0.2094, 0.2233] | 0.0331 [0.0239, 0.0597] |

- **Corrected vs. Original Stack:** $\Delta$AUROC = `-0.0038` (`p = 0.000118`, `***`), $\Delta$Brier = `+0.0014`
- **Corrected Stack vs. Stage 3A Hybrid:** $\Delta$AUROC = `+0.0394` (`p = 1.01e-10`, `***`), $\Delta$AP = `+0.0299`
- **Corrected Stack vs. Base Zero-Shot LLM:** $\Delta$AUROC = `+0.1614` (`p = 2.72e-24`, `***`)

## Phase III (Test N = 1,146; Valid: 344 total → **331 clean**, 13 excluded; Test overlap = 0)

| Model / Fit | AUROC [95% CI] | AP / PR-AUC [95% CI] | Brier [95% CI] | ECE [95% CI] |
|---|---:|---:|---:|---:|
| Original 5-Scale Stack (all 344 val) | 0.8239 [0.7956, 0.8515] | 0.9232 [0.9037, 0.9411] | 0.1373 [0.1260, 0.1480] | 0.0356 [0.0270, 0.0616] |
| **Corrected 5-Scale Stack (331 clean val)** | **0.8234 [0.7950, 0.8509]** | **0.9231 [0.9036, 0.9410]** | **0.1379 [0.1265, 0.1485]** | **0.0353 [0.0262, 0.0618]** |
| Corrected Platt-Calibrated Kev (331 clean val) | 0.7884 [0.7580, 0.8178] | 0.9071 [0.8864, 0.9275] | 0.1698 [0.1598, 0.1794] | 0.1198 [0.1013, 0.1439] |
| Corrected Convex Fusion (331 clean val, w_hint=0.85) | 0.7625 [0.7339, 0.7924] | 0.8963 [0.8745, 0.9167] | 0.1626 [0.1529, 0.1717] | 0.0637 [0.0531, 0.0896] |

- **Corrected vs. Original Stack:** $\Delta$AUROC = `-0.0005` (`p = 0.498`, `ns`), $\Delta$Brier = `+0.0006`
- **Corrected Stack vs. Stage 3A Hybrid:** $\Delta$AUROC = `+0.0687` (`p = 7e-12`, `***`), $\Delta$AP = `+0.0301`
- **Corrected Stack vs. Base Zero-Shot LLM:** $\Delta$AUROC = `+0.2104` (`p = 2.54e-28`, `***`)

