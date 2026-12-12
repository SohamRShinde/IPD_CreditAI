# ADR 0002: Hold out a separate calibration split

**Status:** accepted

## Context
The paper fits isotonic regression on the validation set, which Optuna also uses to choose hyper-parameters.
Reusing those rows makes the calibration look better than it will be on new applicants.

## Decision
Split 65 / 10 / 5 / 20: train, valid (early stopping and Optuna), calib (isotonic only), test (reporting only).

## Consequences
Calibration is estimated on 3,000 unseen rows (about 255 defaults), enough for a stable isotonic fit at this bad
rate. The test set stays at 12,000 rows as in the paper.
