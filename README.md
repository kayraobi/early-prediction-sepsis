# Learning Sepsis, or Learning Clinician Behavior?

**Early prediction of sepsis from hourly ICU data**
Introduction to Machine Learning · International University of Sarajevo · Fall 2026

Kayra Yılmaz · Semiha Şeker · Fatma Şevval Akgül · Benjamin Šukalo

---

## Overview

Sepsis is a life-threatening response to infection, and every hour of delayed treatment matters. Many models have been built to warn clinicians early, but a high score on a benchmark does not guarantee a model that works in practice. In the 2019 PhysioNet/CinC Challenge, the official winner scored 0.360 on the full hidden test set but −0.123 on a hospital it had never seen, and all top five teams scored negative on that hospital.

This project asks two questions:

1. **Can we predict sepsis up to 6 hours before onset from routine hourly ICU data?**
2. **Can that score be trusted?** Is the model reading the patient's physiology, or simply which tests clinicians decided to order? And does it still work in a different hospital?

## ML task

| | |
|---|---|
| **Task** | Supervised binary classification, one prediction per patient-hour |
| **Target** | `SepsisLabel` (0/1). For septic patients it is 1 from 6 hours before clinical onset (Sepsis-3) onwards, otherwise 0 |
| **Output** | Hourly risk score with a tuned alarm threshold |

## Dataset

**Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019**
https://physionet.org/content/challenge-2019/1.0.0/

De-identified ICU records from two hospital systems (A and B). One pipe-separated `.psv` file per patient, one row per ICU hour.

Verified with our own loading script:

| | |
|---|---|
| Patients | 40,336 (A: 20,336 · B: 20,000) |
| Hourly rows | 1,552,210 |
| Features | 40 (+ 1 target) |
| Septic patients | 2,932 (7.27%) |
| Positive rows | 1.80% |

| Group | Variables |
|---|---|
| Vital signs (8) | HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2 |
| Laboratory (26) | BaseExcess, HCO3, FiO2, pH, PaCO2, SaO2, AST, BUN, Alkalinephos, Calcium, Chloride, Creatinine, Bilirubin_direct, Glucose, Lactate, Magnesium, Phosphate, Potassium, Bilirubin_total, TroponinI, Hct, Hgb, PTT, WBC, Fibrinogen, Platelets |
| Demographic (6) | Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS |
| Target (1) | SepsisLabel |

The raw data is **not** included in this repository. Download it with the script below.

## Getting started

```bash
# 1. Environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Merge all patients, create a patient-level train/test split, print a
#    summary and missingness report, and save processed/*.parquet.
#    If the raw data is missing, this first downloads it automatically
#    from PhysioNet's public S3 bucket.
python main.py

# 3. Explore the training data
jupyter lab 01_eda.ipynb
```

Running `python main.py` also builds the causal features for the train and test
splits and writes `processed/features_train.parquet`,
`processed/features_test.parquet` and `processed/feature_groups.json`; see
Methodology and Status below.

Expected layout of the data directory (created automatically by the download):

```
data/
└── challenge-2019/
    └── training/
        ├── training_setA/   p000001.psv … (20,336 files)
        └── training_setB/   p100001.psv … (20,000 files)
```

## Repository structure

```
.
├── main.py                  # entry point: load → split → report → save → build features
├── run_experiments.py       # all planned experiments, training split only
├── run_final_test.py        # the single test-set evaluation; refuses to run twice
├── run_hospital_experiments.py  # extra hospital analyses, training split only
├── make_figures.py          # draws docs/figures/ from results/
├── physionet_sepsis/
│   ├── __init__.py          # empty, marks the directory as a package
│   ├── load.py              # downloads and merges the .psv files; saves processed/*.parquet
│   ├── preprocess.py        # patient-level stratified train/test split
│   ├── features.py          # causal, per-patient feature engineering
│   ├── train.py             # models and patient-grouped cross-validation
│   ├── models.py            # Logistic Regression, Random Forest and LightGBM as imputing pipelines
│   ├── evaluate.py          # AUROC/AUPRC, alarm metrics, utility score, bootstrap intervals
│   ├── explain.py           # SHAP importance
│   ├── figures.py           # plotting functions
│   └── report.py            # summary and missingness reporting
├── 01_eda.ipynb             # exploratory data analysis on the training split
├── 02_models_and_results.ipynb  # every experiment and result in one place, explained
├── tests/
│   ├── test_features.py     # exactness, causality and no-leakage tests for the features
│   ├── test_train.py        # patient-disjoint folds, preprocessing fitted on training rows
│   ├── test_models.py       # the three pipelines: imputer first, fitted on training rows only
│   └── test_evaluate.py     # metrics checked by hand and against the official utility rules
├── results/                 # one CSV per experiment
├── docs/
│   ├── features_walkthrough.md  # plain-English walkthrough of every feature function
│   ├── literature.md        # literature review
│   ├── diary.md             # project diary: what we tried, why, and what came out
│   └── figures/             # figures drawn by make_figures.py
├── requirements.txt
├── README.md
├── data/                    # raw data (git-ignored)
└── processed/               # parquet outputs (git-ignored)
```

Run everything from the project root: `main.py` and the notebook both import the
`physionet_sepsis` package and use `data/` and `processed/` as relative paths.

## Exploratory data analysis

`01_eda.ipynb` explores the **training split only** (never the test set) and imports the
paths and constants from the `physionet_sepsis` package so it stays in step with the pipeline. It walks
through, section by section, the facts that shape every modelling decision later:

- **Hierarchy.** Rows are patient-hours nested inside patients; ICU stay length is right-skewed (median ≈ 39 h), so patients contribute very different numbers of rows.
- **Severe class imbalance.** ~7.3% of patients ever become septic, and only ~1.8% of patient-hours are positive — which is why accuracy is meaningless and we report AUROC/AUPRC instead.
- **Missingness is informative.** Many labs are >90% missing, and they are ordered *more often* for septic patients — the exact shortcut that could make a model learn clinician behavior rather than physiology.
- **Signal is early but subtle.** Vitals drift in the hours before onset (visible when aligning every septic patient on t=0), yet the septic/non-septic distributions overlap heavily.
- **Hospital shift is real.** Hospitals A and B differ in prevalence and in basic distributions, so the honest test of generalization is train-on-one / test-on-the-other.

Running it needs `matplotlib` and `seaborn` (already in `requirements.txt`).

## Methodology

### Key design decisions

- **Split by patient, not by row.** Hours of the same patient are nearly identical; a random row split leaks them into both train and test and inflates the score. We use a stratified patient-level split and patient-grouped 5-fold cross-validation.
- **Causal features only.** Every feature at hour *t* uses only hours ≤ *t* of the same patient, as a real-time system would. This is tested: truncating a patient's future hours does not change any earlier feature.
- **Preprocessing fit on training data only.** Imputation and scaling statistics never see the test set.
- **No accuracy.** With 1.8% positive rows, a model that always predicts "no sepsis" is 98.2% accurate and useless. We report AUROC, AUPRC, recall/precision and false alarms per patient-day.

### Features (`physionet_sepsis/features.py`)

All features are **causal and per-patient**: every value at hour *t* is computed with
`groupby("patient_id")` using only hours ≤ *t* of the same patient (forward-fill only,
trailing windows only, no whole-stay statistics). This is enforced by the truncation test
in `tests/test_features.py`. `build_features` runs the steps below in order — the
missingness signals are read from the raw NaNs *before* forward-fill fills them in — and
`main.py` applies it to the train and test splits separately.

| Group | Columns | Description |
|---|---|---|
| Missingness | `<col>_measured`, `<col>_hours_since`, `<col>_n_measured` | Was it measured this hour? Hours since the last measurement, and the running count so far |
| Forward-fill | `<col>_ffill` | Last observed value of each vital/lab, carried forward within the patient |
| Rolling (6 h) | `<col>_roll6_{mean,min,max,std}` | Trailing-6-hour summaries of HR, O2Sat, Temp, SBP, MAP, Resp (on the forward-filled value) |
| Deltas | `<col>_delta1`, `<col>_delta6` | Change vs 1 and 6 hours earlier for the same six vitals |
| Clinical scores | `sirs_score`, `shock_index` | SIRS score 0–4 (also the rule-based baseline) and shock index (HR/SBP) |

`feature_groups` names three overlapping-only-on-demographics sets for the patient-vs-doctor
experiment, saved to `processed/feature_groups.json`:

| Set | Contents | Size |
|---|---|---|
| **values** (A) | forward-filled values, rolling, deltas, shock index, demographics | 77 |
| **test_orders** (B) | the missingness/timing columns, demographics | 108 |
| **all** (C) | A ∪ B plus `sirs_score` | 180 |

The engineered train/test tables are `processed/features_train.parquet` (1,240,596 × 218)
and `processed/features_test.parquet` (311,614 × 218). A full plain-English walkthrough of
each function is in [`docs/features_walkthrough.md`](docs/features_walkthrough.md).

### Models

SIRS rule (baseline) → Logistic Regression → Random Forest → gradient boosting (scikit-learn's `HistGradientBoostingClassifier`, the same family as LightGBM), all evaluated with the same patient-grouped folds. SHAP is used to explain predictions.

`physionet_sepsis/models.py` also offers Logistic Regression, Random Forest and LightGBM (`make_model`). Each is a scikit-learn `Pipeline` that starts with a median imputer, so the imputation is fitted on the training rows only. It is not used by the experiments yet and no results from it are reported.

### The key experiment: patient or doctor?

Doctors order tests when they already suspect sepsis, so *whether* a test was ordered is itself a signal. Test orders should support a prediction, not drive it. We train the same model on three feature sets:

| Model | Sees |
|---|---|
| **A** | Measured values only |
| **B** | Test orders only ("was it measured?" flags, timing) |
| **C** | Both |

- **B close to C:** the score mostly reflects the clinician's suspicion, and the model would stay silent for patients nobody suspects yet.
- **B far below C:** the model really reads the patient.

### Generalization

Train on hospital A, test on hospital B (and the reverse), and compare with the within-hospital score.

## Results

Test set (8,068 patients, used once; thresholds chosen on training data):

| Model | AUROC (95% interval) | AUPRC | Utility | Recall | Precision | False alarms / patient-day |
|---|---|---|---|---|---|---|
| SIRS rule | 0.637 (0.618 to 0.655) | 0.030 | 0.034 | 51% | 3% | 7.0 |
| Logistic Regression, C | 0.796 (0.782 to 0.811) | 0.092 | 0.348 | 60% | 6% | 3.8 |
| Random Forest, C | 0.847 (0.833 to 0.859) | 0.121 | 0.415 | 72% | 6% | 4.6 |
| Boosting, B | 0.810 (0.794 to 0.827) | 0.097 | 0.373 | 66% | 6% | 4.3 |
| Boosting, A | 0.830 (0.816 to 0.845) | 0.095 | 0.374 | 68% | 6% | 4.5 |
| Boosting, C | 0.844 (0.830 to 0.857) | 0.113 | 0.401 | 69% | 6% | 4.3 |

A = values, B = test orders, C = both. A random model has an AUPRC of 0.018.

- **The models clearly beat SIRS**, but only about 6% of their alarm hours are correct.
- **Patient or doctor? Both.** Knowing only which tests were ordered (B) is nearly as good as knowing the results (A).
- **Equal scores do not mean equal trust.** Random Forest and boosting tie on the test set, yet in the other hospital Random Forest keeps much more of its score (0.817 and 0.760, against 0.714 and 0.718).

The full story, including what did not work, is in [`docs/diary.md`](docs/diary.md) and
[`02_models_and_results.ipynb`](02_models_and_results.ipynb).

```bash
python run_experiments.py           # cross-validated experiments
python run_hospital_experiments.py  # extra analyses; needs the scores saved by run_experiments.py
python make_figures.py              # figures from results/
```

`run_final_test.py` has already been used and stops if `results/test_final.csv` exists.

## Status

- [x] Dataset downloaded and verified
- [x] Loading and patient-level split
- [x] Exploratory data analysis
- [x] Causal feature engineering
- [x] Baselines and model comparison
- [x] Patient-vs-doctor experiment
- [x] Cross-hospital evaluation
- [x] Final test-set evaluation (run once)
- [ ] Final report

## References

- Reyna, M. A., et al. (2020). *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.* Critical Care Medicine, 48(2), 210–217. https://doi.org/10.1097/CCM.0000000000004145
- Reyna, M. A., et al. (2020). *Voting of predictive models for clinical outcomes: consensus of algorithms for the early prediction of sepsis from clinical data and an analysis of the PhysioNet/Computing in Cardiology Challenge 2019.* arXiv:2012.11013
- Wolfrath, N., et al. (2024). *Stronger Baseline Models: A Key Requirement for Aligning Machine Learning Research with Clinical Utility.* arXiv:2409.12116
- PhysioNet/CinC Challenge 2019 official page: https://moody-challenge.physionet.org/2019

The data is provided by PhysioNet; please see the dataset page for its license and citation requirements.
