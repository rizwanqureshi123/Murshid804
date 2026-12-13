# Experiment 3: Blinded Independent Outcome Adjudication Guide (2021–2025 Prospective Cohort)

- **Total phase-trial records:** `322` across **`295` unique NCT IDs** (`27` multi-phase overlapping trials).
- **Blinding guarantee:** `blinded_adjudication_sheet.csv` contains **zero model predictions, zero predicted probabilities, and zero automated labels**.
- **Priority rows at top of sheet:** `8` high-priority Phase I trials (`P1_HIGH_PHASE_I_REVIEW`, including all completed/ambiguous Phase I trials), followed by remaining Phase I (`P1_PHASE_I`), multi-phase overlaps (`P2_MULTI_PHASE_OVERLAP`), Phase II (`P3_PHASE_II`), and Phase III (`P4_PHASE_III`).

## Consistent Clinical Outcome Definition (Fill `adjudicated_label`)
- **`1` (PASS / Success):** Trial met its primary endpoint (or Phase I established tolerable safety/RP2D and advanced to a subsequent phase / regulatory filing for the same drug & indication).
- **`0` (FAIL / Failure):** Trial failed its primary efficacy/safety endpoint, or was terminated/withdrawn due to lack of efficacy, unacceptable toxicity/safety, or recruitment/futility failure.
- **`-1` (CENSOR / Unclear):** Administrative/COVID-19/business stop unrelated to drug biology, or completed trial with no posted results and no published/regulatory readout.

## Scoring Command (Once Adjudication CSV Is Completed)
```bash
python scripts/exp3_blinded_adjudication_kit.py \
  --score-adjudicated results/reviewer_experiments/exp3_blinded_adjudication/blinded_adjudication_sheet_completed.csv
```
