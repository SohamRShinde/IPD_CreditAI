# ML pipeline

`creditai_ml.pipeline.run_pipeline` executes eight stages (paper, Fig. 1). Every stage reports status, timing and
log lines to `stages.json`, which the console polls during a retraining job.

| # | Stage | Module | What it does |
|---|---|---|---|
| 1 | Data loading | `data/` | load or generate 60,000 applicants; stratified 65 / 10 / 5 / 20 split (train / valid / calib / test) |
| 2 | WoE binning | `features/` | ratio features, capping, imputation; monotonic WoE binning, IV selection (IV ≥ 0.02) |
| 3 | Graph embeddings | `graph/` | applicant graph from shared identifiers; GraphSAGE (or PCA fallback) → 16-d embedding |
| 4 | Model training | `models/` | WoE scorecard; Optuna TPE (40 trials) for XGBoost and LightGBM; tabular-only and graph ensembles |
| 5 | Calibration | `models/calibration.py`, `evaluation/` | isotonic regression on the calib split; test metrics, bootstrap CIs, segment analysis |
| 6 | Risk engine | `risk/engine.py` | EL = PD × LGD × EAD, risk-based rate, EMI, policy decisions |
| 7 | Explanation | `explain/reasons.py` | exact TreeSHAP, grouped drivers, reason codes |
| 8 | Fairness audit | `fairness/audit.py` | DIR, DPD, equal-opportunity gap by gender and age band |

A full run takes about 80 s on a laptop CPU, most of it Optuna.

## Data

`data/synthetic.py` generates the Home Credit application columns (`DAYS_BIRTH`, `DAYS_EMPLOYED` with the 365243
pensioner sentinel, `AMT_*`, `EXT_SOURCE_1..3` with realistic missingness, categoricals) plus hashed identifiers.
Two relational mechanisms are planted:

* **households** (11% of applicants): shared address, sometimes phone/device, a shared latent risk effect;
* **fraud rings** (1.6%): groups of 5–12 reusing one or two devices and phones, tidy bureau files, ~35% default.

Ground-truth columns (`_GT_*`) are used only for segment reporting. To run on the real Kaggle file, drop
`application_train.csv` (plus identifier columns) into `services/ml/data/applications.csv.gz`.

## Weight of Evidence

Numeric variables start from 20 quantile bins; adjacent bins are merged until each holds ≥ 5% of the population and
the default rate is monotonic in the overall trend direction. Missing values get their own bin. WoE uses a 0.5
pseudo-count. The scorecard is a logistic regression on the selected WoE variables, scaled to 600 points at 50:1
odds with PDO 20; the console shows points per bin and "points lost" per applicant.

## GraphSAGE and leakage controls

Edges join applicants sharing a device, phone or address, or named as co-borrowers; identifiers shared by more than
25 applicants are treated as hubs and ignored. The network is two mean-aggregator layers (32 → 16).

Relational risk only shows up if a node can see how its neighbours repaid, so first-layer messages include each
neighbour's *known* outcome. That is safe only with these controls:

1. Only training-split outcomes are ever visible. Validation, calibration and test applicants are embedded exactly
   as a brand-new applicant would be.
2. **Label trick**: each epoch half the training labels are hidden and the loss is computed only on those nodes, so a
   node never sees its own label reflected through a two-hop path.
3. **Out-of-fold embeddings** (5 folds) for training rows, so the ensemble never trains on leaked embeddings.
4. **Relational-only embedding**: the self path receives only link counts, never the applicant's own profile. The
   embedding cannot re-encode tabular risk the ensemble already has, which keeps SHAP attribution honest
   (an applicant without links gets no "linked applicants" reason).

Training is PyTorch; serving is NumPy (`SAGEInference.embed_new`) from stored first-layer states, so the ML service
image does not need torch.

## Ensemble, calibration, explanation

XGBoost and LightGBM are tuned separately on the validation split. The ensemble averages **log-odds margins**, so the
two libraries' exact TreeSHAP values can be averaged and remain additive (verified per run: max additivity error
~1e-6). The tabular-only and graph ensembles share hyper-parameters, so their difference isolates the graph features.
Isotonic regression is fitted on a calibration split that neither the trees nor Optuna saw.

## Evaluation protocol

* AUC, Gini, KS, average precision, Brier, log loss, ECE on 12,000 held-out applicants.
* 200-sample bootstrap CI for every AUC; **paired** bootstrap for the graph-lift ΔAUC.
* Segment analysis: thin file, linked vs isolated, households, fraud rings. Mean PD vs observed, within-segment AUC,
  and the share of eventual defaulters that policy would auto-approve.
* PSI between training and test score distributions. Random splits make this near zero by construction; the console
  computes live PSI against the training reference instead.

## Risk engine

```
EL   = PD × LGD × EAD                    LGD 0.45 (unsecured), EAD = amount × CCF (1.0)
rate = CoF 7.5% + opex 2% + margin 1.5% + PD·LGD/(1−PD),  clipped to [10.5%, 36%]
EMI  = P · r · (1+r)^n / ((1+r)^n − 1)
decision: hard rules (age 21–70, annuity/income ≤ 65%) → PD < 8% approve, PD > 20% decline, else refer
```

## Known limitations

* Synthetic data: graph gains depend on how much relational signal exists in a real portfolio.
* Single random split. An out-of-time test is needed before claiming temporal stability.
* The graph is static between retrains; production would need incremental identifier indexing.
* The age-band fairness flag reflects a genuine accuracy/parity trade-off and needs a policy decision, not a model tweak.
