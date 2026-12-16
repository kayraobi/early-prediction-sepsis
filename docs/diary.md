# Project diary

What we did, why, what came out, and which ideas we tried, including the ones that did not work. Numbers come from the files in `results/`. The same story with figures is in `02_models_and_results.ipynb`.

**Reading the numbers.** AUROC: 0.5 is guessing, 1.0 is perfect. AUPRC: guessing gives about 0.018, the share of positive hours. "Cross-validation" means training patients scored by a model that never saw them. "Test" means the 8,068 locked patients, used once.

The models see one of three feature sets: **A** measured values, **B** test orders only (was it measured, when, how often; never the result), **C** both.

---

## 1. Starting point

Data loading, the patient-level split, the EDA, the causal features and the literature review were done. A first `train.py` existed with one boosting model. Everything after that was open: metrics, baselines, the A/B/C experiment, the hospital transfer and the final test.

## 2. Metrics first

**Why.** If a metric is wrong, every result is wrong. We wrote `evaluate.py` before training anything and tested it on cases computed by hand.

**What.** AUROC, AUPRC, recall, precision, false alarms per patient-day and the official challenge utility score. No accuracy: always saying "no sepsis" is 98.2% accurate.

**Class imbalance.** Only 1.8% of hours are positive. We use balanced class weights in training and choose the alarm threshold by utility on training data. We did not compare this with SMOTE or undersampling.

## 3. Models and the A/B/C experiment (cross-validation)

| Model | AUROC | AUPRC | Utility | Recall | Precision | False alarms / patient-day |
|---|---|---|---|---|---|---|
| SIRS rule | 0.648 | 0.030 | 0.056 | 53% | 3% | 7.1 |
| Logistic Regression, demographics only | 0.662 | 0.060 | 0.261 | 37% | 8% | 1.7 |
| Logistic Regression, A | 0.747 | 0.070 | 0.286 | 50% | 6% | 3.3 |
| Logistic Regression, B | 0.747 | 0.069 | 0.293 | 49% | 6% | 3.1 |
| Logistic Regression, C | 0.785 | 0.080 | 0.333 | 58% | 6% | 3.8 |
| Random Forest, A | 0.823 | 0.103 | 0.372 | 59% | 7% | 3.4 |
| Random Forest, B | 0.815 | 0.100 | 0.365 | 56% | 7% | 3.1 |
| Random Forest, C | 0.839 | 0.110 | 0.402 | 69% | 6% | 4.4 |
| Boosting, demographics only | 0.724 | 0.066 | 0.259 | 41% | 7% | 2.4 |
| Boosting, A | 0.822 | 0.098 | 0.381 | 64% | 7% | 4.0 |
| Boosting, B | 0.797 | 0.088 | 0.335 | 59% | 6% | 3.9 |
| Boosting, C | 0.834 | 0.107 | 0.399 | 65% | 7% | 3.8 |
| Boosting, gaps filled, A | 0.814 | 0.095 | 0.360 | 61% | 7% | 3.7 |

- Every model beats SIRS. At the recall of SIRS, boosting C gives 2.4 false alarms per patient-day and SIRS 7.1.
- B never sees a test result and still comes close to A: ordering behaviour is a strong signal.
- **Check 1, demographics.** A and B share six columns (age, ICU time, ...). Those alone already reach 0.724, so part of both scores belongs to neither side.
- **Check 2, hidden test orders.** Boosting can see which values are empty. With the gaps filled, A drops only from 0.822 to 0.814, still above B.

## 4. Before the doctors suspect sepsis

The data has no "suspicion" column. Our stand-in is the first lactate order. Before it, A reaches 0.808 and B 0.767; after it, 0.790 and 0.776. The doctors' signal is weaker before the doctors act. Lactate is also ordered for other reasons, so this is an approximation.

## 5. What the model uses (SHAP)

Measured values make up 54% of the total importance in model C, test orders 30%, demographics 16%. The most used feature is `FiO2_hours_since`, a care action and not a body measurement. SHAP shows what the model uses, not what causes sepsis.

## 6. Moving to the other hospital

Each model is trained in one hospital and tested in the other, and compared with a model trained in the same hospital on the same patients.

| AUROC | B → B | A → B | A → A | B → A |
|---|---|---|---|---|
| Logistic Regression, A | 0.756 | 0.717 | 0.757 | 0.699 |
| Logistic Regression, B | 0.749 | 0.676 | 0.745 | 0.612 |
| Logistic Regression, C | 0.800 | 0.729 | 0.775 | 0.615 |
| Boosting, A | 0.819 | 0.705 | 0.792 | 0.724 |
| Boosting, B | 0.788 | 0.671 | 0.770 | 0.649 |
| Boosting, C | 0.835 | 0.714 | 0.805 | 0.718 |

With boosting, every feature set loses a lot, and test orders alone end lowest. The advantage of C over A mostly disappears. Values lose a lot too, so ordering habits are not the only reason.

Found on the way: hospital A never recorded EtCO2, and base excess is measured in 10.5% of hours in A and 0.2% in B.

## 7. The final test, once

All models, settings and thresholds were fixed first. The script was rehearsed on training patients, and Random Forest was added to the final list before any test result was seen.

| Model | AUROC (95% interval) | AUPRC | Utility | Recall | Precision | False alarms / patient-day |
|---|---|---|---|---|---|---|
| SIRS rule | 0.637 (0.618 to 0.655) | 0.030 | 0.034 | 51% | 3% | 7.0 |
| Logistic Regression, A | 0.746 (0.727 to 0.767) | 0.074 | 0.287 | 51% | 6% | 3.4 |
| Logistic Regression, B | 0.767 (0.750 to 0.783) | 0.084 | 0.321 | 52% | 7% | 3.2 |
| Logistic Regression, C | 0.796 (0.782 to 0.811) | 0.092 | 0.348 | 60% | 6% | 3.8 |
| Random Forest, A | 0.827 (0.813 to 0.841) | 0.110 | 0.379 | 61% | 7% | 3.6 |
| Random Forest, B | 0.819 (0.803 to 0.833) | 0.108 | 0.394 | 61% | 7% | 3.3 |
| Random Forest, C | 0.847 (0.833 to 0.859) | 0.121 | 0.415 | 72% | 6% | 4.6 |
| Boosting, A | 0.830 (0.816 to 0.845) | 0.095 | 0.374 | 68% | 6% | 4.5 |
| Boosting, B | 0.810 (0.794 to 0.827) | 0.097 | 0.373 | 66% | 6% | 4.3 |
| Boosting, C | 0.844 (0.830 to 0.857) | 0.113 | 0.401 | 69% | 6% | 4.3 |

- The test agrees with cross-validation; no model lost more than 0.011 AUROC.
- C beats A and B on both measures.
- **One conclusion became weaker.** A is ahead of B in AUROC (0.020 (0.007 to 0.033)) but level in AUPRC (-0.002 (-0.014 to 0.009), the interval contains zero). We therefore say "knowing which tests were ordered is nearly as good as knowing the results", and not "values are clearly better".
- Only about 6% of the alarm hours are correct. This is not ready for a clinic.

---

# Ideas we tried after the final test

These use training patients only and are additions, not part of the original plan. They did not change the final models.

## 8. Kayra's idea: does measuring a test early go with better predictions?

**Question.** "Does a model work better for patients whose pH, or any other test, was measured early?"

**How.** For each of the 34 vitals and labs, and in each hospital, we split patients into tested in the first 6 hours and not tested. We compare the AUROC of the hospital's own model C (boosting) on the later hours.

**Result: mostly the opposite.** Of 55 comparisons with enough patients, the early group was clearly worse in **24** and clearly better in 2. By chance alone we would expect about 3 clear differences. Clear in both hospitals:

| Test | Hospital A: early / not early | Hospital B: early / not early |
|---|---|---|
| Bilirubin_total | 0.763 / 0.824 | 0.806 / 0.859 |
| AST | 0.764 / 0.824 | 0.806 / 0.859 |
| Alkalinephos | 0.759 / 0.825 | 0.806 / 0.859 |
| FiO2 | 0.797 / 0.831 | 0.823 / 0.850 |

The first three are liver tests that are usually ordered together, so they count as one finding.

**Our reading.** Doctors probably test patients who already look ill, and it is harder to tell who becomes septic when everyone is ill. That fits the numbers but is not proven. It does **not** mean that early testing harms the model.

## 9. Kayra's idea: Random Forest and the hospital-specific tests

**Question.** Would Random Forest, looking at the tests the two hospitals use so differently, give a better result? We turned this into an experiment: does it survive a change of hospital better **without** EtCO2, BaseExcess, FiO2, pH, Chloride and HCO3?

| Trained → tested | AUROC, all 180 features | AUROC, without the six tests |
|---|---|---|
| A → A | 0.820 | 0.814 |
| B → B | 0.862 | 0.858 |
| A → B | 0.817 | 0.815 |
| B → A | 0.760 | 0.758 |

**Removing the tests did not help.** The AUROC in the other hospital stayed the same or fell slightly. There was one small gain in AUPRC (A to B, +0.005, interval 0.002 to 0.010).

**The unexpected result was the method itself.** With all features:

| Trained → tested | Boosting | Random Forest |
|---|---|---|
| A → B | 0.714 | 0.817 |
| B → A | 0.718 | 0.760 |

On the test set the two methods tie (0.847 and 0.844). In the other hospital Random Forest keeps much more of its score. **Two models with the same score can deserve very different trust**, which is exactly our second question.

**We do not know why yet.** Two candidates: boosting may fit the details of its own hospital more closely, or it may use the pattern of empty values, which Random Forest does not see because its gaps are filled with medians.

---

## What we can and cannot say

We can say:
1. Sepsis can be predicted hours ahead clearly better than with SIRS.
2. The models read the patient **and** the doctors' behaviour.
3. A good score in known hospitals does not guarantee the same score in a new one, and the choice of method matters there.

We cannot say:
- that Random Forest always transfers better. We have two hospitals and tried one setting per method;
- that test orders are the reason why models fail in a new hospital;
- that the risk score is a probability. Balanced class weights push it up.

The label itself also depends on clinicians: Sepsis-3 onset needs a suspected infection, which is read from their orders.

## Ideas not tried yet

- Boosting with filled gaps, tested across hospitals, to see whether empty values explain its larger drop.
- A simpler boosting setting, tested the same way.
- A small sequence model (GRU/LSTM), asking whether it depends on test orders too.

## Mistakes we caught

- A per-hospital model crashed because hospital A has no EtCO2 at all. Empty columns are now set to a constant during training.
- The first 34-test run used an old list of 8 tests, because the new script had been copied to the wrong place. We noticed that the output had 8 tests and ran it again.
