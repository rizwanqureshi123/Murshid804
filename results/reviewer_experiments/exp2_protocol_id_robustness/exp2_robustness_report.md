# Experiment 2: Robustness to Clinical Protocol Information & Explicit Trial Identifiers

Evaluated across Phases I, II, III with Experiment 1's strict cross-phase validation filter (`106` exposed validation IDs excluded) | `retrain_stage3a=True`.

## Phase I

| Config | Description | Zero-Shot Kev ROC | Stage 3A ROC | Full Stack AUROC [95% CI] | Full Stack AP | Brier | ECE | Delta ROC vs A (DeLong p) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A** | Original Murshid804 (Full Protocol + NCT ID) | 0.6560 | 0.6808 | **0.6852** [0.6457, 0.7289] | 0.7079 | 0.2220 | 0.0385 | Ref (A) |
| **B** | Exclude Time-Dependent Protocol Fields | 0.6455 | 0.6643 | **0.6786** [0.6386, 0.7209] | 0.7039 | 0.2247 | 0.0313 | -0.0066 (p=0.256, `ns`) |
| **C** | Exclude Explicit Trial IDs (No NCT ID) | 0.6262 | 0.6808 | **0.6865** [0.6447, 0.7285] | 0.7108 | 0.2216 | 0.0233 | +0.0013 (p=0.827, `ns`) |
| **D** | Exclude Both (Immutable Protocol + No NCT ID) | 0.6188 | 0.6643 | **0.6733** [0.6320, 0.7149] | 0.7027 | 0.2261 | 0.0355 | -0.0119 (p=0.2, `ns`) |
| **B0** | Exclude All CT.gov Protocol Fields (No Protocol) | 0.6052 | 0.6047 | **0.6304** [0.5827, 0.6751] | 0.6643 | 0.2413 | 0.0748 | -0.0548 (p=0.00258, `**`) |

## Phase II

| Config | Description | Zero-Shot Kev ROC | Stage 3A ROC | Full Stack AUROC [95% CI] | Full Stack AP | Brier | ECE | Delta ROC vs A (DeLong p) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A** | Original Murshid804 (Full Protocol + NCT ID) | 0.7002 | 0.7082 | **0.7476** [0.7225, 0.7691] | 0.7908 | 0.2021 | 0.0182 | Ref (A) |
| **B** | Exclude Time-Dependent Protocol Fields | 0.6855 | 0.6834 | **0.7355** [0.7100, 0.7569] | 0.7843 | 0.2068 | 0.0282 | -0.0120 (p=0.000319, `***`) |
| **C** | Exclude Explicit Trial IDs (No NCT ID) | 0.6770 | 0.7082 | **0.7376** [0.7120, 0.7602] | 0.7878 | 0.2058 | 0.0360 | -0.0099 (p=0.000281, `***`) |
| **D** | Exclude Both (Immutable Protocol + No NCT ID) | 0.6627 | 0.6834 | **0.7249** [0.6997, 0.7471] | 0.7808 | 0.2107 | 0.0479 | -0.0226 (p=1.62e-07, `***`) |
| **B0** | Exclude All CT.gov Protocol Fields (No Protocol) | 0.6317 | 0.6526 | **0.6731** [0.6485, 0.6972] | 0.7360 | 0.2259 | 0.0439 | -0.0745 (p=4.96e-13, `***`) |

## Phase III

| Config | Description | Zero-Shot Kev ROC | Stage 3A ROC | Full Stack AUROC [95% CI] | Full Stack AP | Brier | ECE | Delta ROC vs A (DeLong p) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A** | Original Murshid804 (Full Protocol + NCT ID) | 0.7885 | 0.7547 | **0.8234** [0.7950, 0.8509] | 0.9231 | 0.1379 | 0.0353 | Ref (A) |
| **B** | Exclude Time-Dependent Protocol Fields | 0.7696 | 0.7454 | **0.8103** [0.7805, 0.8392] | 0.9156 | 0.1418 | 0.0349 | -0.0131 (p=0.000315, `***`) |
| **C** | Exclude Explicit Trial IDs (No NCT ID) | 0.7576 | 0.7547 | **0.8159** [0.7882, 0.8442] | 0.9194 | 0.1404 | 0.0342 | -0.0075 (p=0.0231, `*`) |
| **D** | Exclude Both (Immutable Protocol + No NCT ID) | 0.7313 | 0.7454 | **0.8047** [0.7758, 0.8329] | 0.9132 | 0.1438 | 0.0271 | -0.0187 (p=0.000337, `***`) |
| **B0** | Exclude All CT.gov Protocol Fields (No Protocol) | 0.6847 | 0.7270 | **0.7747** [0.7461, 0.8030] | 0.9079 | 0.1565 | 0.0416 | -0.0487 (p=3.32e-08, `***`) |

