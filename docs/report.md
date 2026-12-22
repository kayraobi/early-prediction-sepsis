# Learning Sepsis, or Learning Clinician Behavior?

**Early prediction of sepsis from hourly ICU data**

Kayra Yılmaz · Semiha Şeker · Fatma Şevval Akgül · Benjamin Šukalo

## Abstract

## 1 Introduction

Sepsis is life-threatening organ dysfunction caused by a dysregulated host response to infection (Singer et al., 2016). In 2017 there were an estimated 48.9 million cases and 11.0 million sepsis-related deaths worldwide, about one in five of all deaths (Rudd et al., 2020). Treatment is time-critical: in septic shock, each hour of delay in effective antibiotics during the first six hours was associated with an average 7.6% fall in survival (Kumar et al., 2006). This motivates early-warning models that read routine ICU data and raise an alarm hours before clinicians would recognise sepsis.

A high benchmark score does not guarantee that such a model works in practice. In the PhysioNet/Computing in Cardiology Challenge 2019, the winning entry scored 0.360 on the full hidden test set but −0.123 on a hospital it had never seen, and all five top teams scored below zero there (Morrill et al., 2020; Reyna & Clifford, 2020). Zero is the score of a model that never raises an alarm. Outside competitions, a widely deployed commercial sepsis model reached an AUROC of only 0.63 in an external validation and missed two thirds of sepsis cases (Wong et al., 2021).

One suspected reason lies in what electronic health records contain. They record the patient’s physiology, but also clinicians’ decisions: which tests were ordered, and when (Agniel et al., 2018). Because doctors order tests when they already suspect sepsis, a model can learn to detect suspicion rather than sepsis. Such a model would stay silent for patients nobody suspects yet, exactly when an early warning matters, and it may fail in a hospital with different ordering habits.

We study this on the public challenge data (40,336 ICU patients from two hospital systems, A and B) and ask two questions:

1. **Is the model reading the patient or the doctor?**
2. **Does it still work in a hospital it was not trained on?**

Our contributions are:

- **A causal hourly pipeline** with a patient-level split, comparing the SIRS rule, logistic regression, random forest and gradient boosting. We report AUROC, AUPRC, the challenge utility and false alarms per patient-day, and use a test set of 8,068 patients only once.
- **A values-versus-test-orders experiment.** The same models are trained on measured values only (A), on test-ordering features only (B), and on both (C).
- **A cross-hospital evaluation.** Each model is trained in one hospital, tested in the other, and compared with a model trained and tested in the same hospital.

Section 2 reviews related work. Section 3 describes the data and Section 4 our methods. Section 5 presents the results, Section 6 discusses limitations, and Section 7 concludes.

## 2 Related Work

### 2.1 The PhysioNet/CinC Challenge 2019

Reyna et al. (2020) released 40,336 ICU patients from hospital systems A and B, with up to 40 hourly variables. They kept 24,819 patients from A, B and a third system, C, as a hidden test set; C contributed no training data. Onset follows Sepsis-3, and 104 teams submitted 853 entries.

Entries were scored with a clinical utility that rewards alarms from 12 hours before to 3 hours after onset and penalises late, missed and false alarms. It is normalised so that a perfect model scores 1 and a model that never alarms scores 0. Scores were much higher on A and B than on C, and the organisers noted that overfitted entries had learned data-collection habits of a particular hospital system. On C, a team’s utility barely tracked its AUROC (ρ ≈ 0.05, against 0.79 and 0.84 on A and B).

Reyna and Clifford (2020) later re-ran 70 entries and combined them by voting. The ensemble was only modestly better than the individual models. On C the models largely agreed with each other, so their mistakes were shared and voting could not correct them.

### 2.2 The winning approach

Morrill et al. (2019, 2020) won with gradient boosting (LightGBM) on forward-filled values, hand-crafted scores such as partial SOFA and shock index, path-signature features, and counters of how often temperature and each lab had been measured. Their patient-grouped cross-validation gave a utility of 0.434. The official test gave 0.360 overall, 0.433 and 0.434 on A and B, and −0.123 on C.

Time since admission was their most important single feature. The authors attributed the drop on C to physician-dependent measurement practices and local hospital policies, and suggested training only on variables measured on a fixed schedule.

### 2.3 Informative missingness: data that record clinicians

Agniel et al. (2018) split each lab test into its result and the timing of its order, in 669,452 patients from two Boston hospitals. The timing predicted three-year survival better than the result for 118 of 174 tests (68%). They concluded that healthcare processes are signal rather than noise and must be modelled explicitly.

Lipton et al. (2016) found the same in a paediatric ICU. Adding “was it measured?” indicators raised an LSTM’s micro-AUC for diagnosis classification from 0.860 to 0.869, and the indicators alone reached 0.841. They noted that this missingness reflects caregivers’ decisions.

### 2.4 Baselines and clinical evaluation

Wolfrath et al. (2024) revisited five clinical machine-learning studies, including this challenge. A carefully built logistic regression often matched the published complex model and sometimes beat it out of sample. They ask every study to report strong baselines, interpretability, metrics tied to clinical utility, and whether the training data represent the target population. They could not test their claim on sepsis, because the hidden test data were never released.

Wong et al. (2021) externally validated the Epic Sepsis Model, a commercial model used in hundreds of US hospitals, on 38,455 hospitalisations. It reached an AUROC of 0.63, missed 67% of sepsis cases and still alerted on 18% of all hospitalisations.

### 2.5 Our position

These studies show that ordering behaviour is predictive, that the challenge models collapsed on a new hospital, that the winners suspected measurement practices, and that simple models deserve a fair comparison. Among the work reviewed here, none separates the value signal from the test-order signal inside a sepsis early-warning model and then checks which one survives a change of hospital.

Our values-versus-test-orders experiment and cross-hospital evaluation do this, with the SIRS rule and logistic regression as baselines and false alarms per patient-day reported next to AUROC and AUPRC. Unlike the challenge, we have no access to hospital C, so A and B serve as each other’s unseen hospital.

## 3 Data

### 3.1 Dataset

We use the public training data of the PhysioNet/Computing in Cardiology Challenge 2019 (Reyna et al., 2020), released with open access through PhysioNet (Goldberger et al., 2000). It holds de-identified ICU records from two hospital systems, A and B, as one file per patient with one row per ICU hour. In total there are 40,336 patients (20,336 from A and 20,000 from B) and 1,552,210 patient-hours.

Each row has 40 variables:

- **Vital signs (8):** heart rate, oxygen saturation, temperature, systolic, mean and diastolic blood pressure, respiratory rate and end-tidal CO2.
- **Laboratory values (26):** for example lactate, white blood cell count, creatinine, platelets, pH and FiO2.
- **Demographics (6):** age, gender, two ICU unit flags, hours since hospital admission and hours in the ICU.

The organisers kept missing and erroneous values in the released data on purpose (Reyna et al., 2020).

### 3.2 Label

Sepsis onset follows the Sepsis-3 definition (Singer et al., 2016) as applied by the challenge organisers. Onset is the earlier of two times: suspected infection, read from intravenous antibiotics and blood cultures, and a rise of at least 2 points in the SOFA score (Reyna et al., 2020). In the released files, `SepsisLabel` is 1 for a septic patient from 6 hours before onset onwards, and 0 for every other hour. A model that flags positive hours therefore warns up to 6 hours before clinical onset.

Sepsis is rare. 2,932 patients (7.27%) ever become septic, and only 1.80% of patient-hours are positive. A model that always says “no sepsis” would be 98.2% accurate, so we do not report accuracy.

### 3.3 Exploratory analysis

All exploration used the training split only (32,268 patients); the test set was not looked at. Five findings shaped the design:

- **Patients contribute very different amounts of data.** ICU stays last a median of 39 hours (interquartile range 24–47, longest 336), so every split and fold must keep a patient’s hours together.
- **Most labs are rarely measured.** Direct bilirubin is missing in 99.8% of hours and lactate in 97.3%, while heart rate is recorded in 88–92% of hours.
- **Septic patients are tested more often, even before their label turns on.** Compared with non-septic patients, the 2,020 septic patients whose label does not start in their first hour have FiO2 measured in 9.4 percentage points more of their pre-label hours, pH 4.4, base excess 3.8, PaCO2 3.7 and lactate 2.7 points more. This is the shortcut our values-versus-test-orders experiment examines.
- **The signal is early but weak.** Aligned on the hour their label turns on, septic patients’ vital signs drift in the hours before, but their distributions overlap heavily with those of non-septic patients.
- **The two hospitals differ.** Hospital A has 8.87% septic patients and 2.19% positive hours, hospital B 5.64% and 1.40%. They also record different things: A never recorded EtCO2 (B: 7.6% of hours), and base excess is measured in 10.5% of hours in A against 0.2% in B.

### 3.4 Train/test split

We split by patient, not by row. Hours of the same patient are nearly identical, so a row-level split would put the same patient on both sides and inflate the scores. Patients were divided 80/20 at random (seed 42), stratified on whether they ever become septic:

- **Training split:** 32,268 patients, 1,240,596 hours.
- **Test split:** 8,068 patients, 311,614 hours.

Every choice of features, models and thresholds was made on the training split. The test split was scored once, at the end, and the script that scores it refuses to run a second time.

## 4 Methods

### 4.1 Causal feature engineering

Every feature at hour *t* is computed for one patient from that patient’s hours up to *t* only, as a real-time system would see them: forward-fill only, trailing windows only, and no statistics over the whole stay. A test enforces this: cutting off a patient’s future hours never changes an earlier feature. The features are built in this order:

1. **Test-order features**, read from the raw data before any gap is filled. For each of the 34 vitals and labs: whether it was measured this hour, the hours since it was last measured, and how many times it has been measured so far.
2. **Forward-filled values:** the last observed value of each vital and lab.
3. **Trailing 6-hour statistics** (mean, minimum, maximum and standard deviation) of six vital signs: heart rate, oxygen saturation, temperature, systolic and mean blood pressure, and respiratory rate.
4. **Changes** in the same six vitals over the last 1 and 6 hours.
5. **Clinical scores:** the SIRS score, with one point each for heart rate above 90 beats per minute; temperature above 38 °C or below 36 °C; respiratory rate above 20 per minute or PaCO2 below 32 mmHg; and white cell count above 12 or below 4 thousand per µL. Also the shock index, heart rate divided by systolic blood pressure.

### 4.2 Feature sets A, B and C

The same models are trained on three feature sets, and the six demographic columns are in all of them:

- **A, measured values (77 features):** the 34 forward-filled values, 24 rolling statistics, 12 changes, the shock index and the demographics.
- **B, test orders (108 features):** the three test-order features for each of the 34 vitals and labs, and the demographics. B never sees a measured value.
- **C, both (180 features):** everything in A and B, plus the SIRS score.

A fourth set, **demographics only** (6 features), serves as a reference: whatever it reaches is shared by A and B and belongs to neither side.

### 4.3 Models

We compare four models, from a clinical rule to gradient boosting, all built with scikit-learn (Pedregosa et al., 2011):

- **SIRS rule:** an alarm whenever the SIRS score is 2 or more, the standard clinical threshold. It needs no training.
- **Logistic regression:** missing values filled with the training median, features standardised, up to 500 iterations.
- **Random forest:** missing values filled with the training median; 200 trees, at least 50 hours per leaf, each tree grown on 30% of the training hours.
- **Gradient boosting** (`HistGradientBoostingClassifier`, the same family as LightGBM): 200 iterations, learning rate 0.1. It handles missing values itself, so it can tell which values were never measured. For one check, a variant fills the gaps with the median first (Section 4.5).

All learned models use balanced class weights, so the 1.8% positive hours count as much as the negative ones. Imputation and scaling are part of each model and are fitted on its training rows only. A column with no value at all in the training rows, such as EtCO2 in hospital A, is set to a constant. We used one setting per method and did not tune hyperparameters.

### 4.4 Evaluation

**Cross-validation.** All choices were made with 5-fold cross-validation on the training split, with folds grouped by patient so that no patient is on both sides. The folds are the same for every model, and each hour is scored by a model that never saw its patient.

**Metrics.** Ranking quality is measured by AUROC and AUPRC; for AUPRC, a random model scores the share of positive hours, about 0.018. We also report the official challenge utility (Reyna et al., 2020). For a septic patient, an alarm earns up to 1 point, rising from 12 hours to 6 hours before onset and falling to 0 at 3 hours after it; staying silent costs up to 2 points from 6 hours before to 3 hours after onset. A far-too-early alarm, or any alarm on a patient who never becomes septic, costs 0.05. The total is normalised so that never raising an alarm scores 0 and the best possible alarms score 1.

At each model’s alarm threshold we also report recall and precision over hours, and false alarms per patient-day: alarm hours with a negative label, divided by the number of patient-days.

**Alarm thresholds.** Each model’s threshold is the score cut-off with the highest utility on its out-of-fold training scores; SIRS keeps its clinical threshold of 2. To compare models at equal sensitivity, we also set every model to the recall of SIRS and count its false alarms.

**Uncertainty.** 95% intervals for AUROC and AUPRC come from a bootstrap over patients, not hours, because the hours of one patient are not independent: 200 resamples in cross-validation and 1,000 on the test set. Every model sees the same resamples, so the difference between two models is computed resample by resample. A difference whose interval excludes zero is unlikely to be chance.

**Final test.** Each model was retrained on the whole training split, kept the threshold chosen in cross-validation, and was scored once on the test split.

### 4.5 Checks on the A/B/C comparison

Three checks and one explanation method qualify the A/B/C comparison. All use cross-validation on the training split; the before-and-after split is also applied to the test set.

- **Demographics only.** Logistic regression and boosting trained on the six shared demographic columns show how much of A’s and B’s scores neither side can claim.
- **Gaps filled.** Boosting can read which values are empty, which reveals whether a test was ever ordered. A second version of boosting on set A fills the gaps with the training median first, which removes this trace.
- **Before and after suspicion.** The data have no record of when clinicians first suspected sepsis. As a stand-in we use the first lactate order, which sepsis guidelines ask for when sepsis is suspected, and score every model separately on the hours before and after it. A stricter version also requires that no blood gas (pH) had been taken yet.
- **SHAP.** For boosting C we computed SHAP values (Lundberg & Lee, 2017) on a random sample of 20,000 hours from patients it was not trained on. The mean absolute SHAP value of a feature shows how much the model uses it; we sum these by feature group.

### 4.6 Cross-hospital evaluation

To test whether a model survives a change of hospital, we compare two models on exactly the same patients. For each target hospital, the same-hospital model is cross-validated on that hospital’s training patients (5 folds, grouped by patient). The other-hospital model is trained on all training patients of the other hospital. Both score the target hospital’s training patients, and each alarm threshold comes from the hospital where the model was trained, as it would in practice.

We ran this for logistic regression and boosting on sets A, B and C, and for random forest on set C. In a further experiment, random forest was also trained without six tests that the two hospitals record very differently (EtCO2, base excess, FiO2, pH, chloride and HCO3), to see whether removing them helps it transfer (Section 5.4).

## 5 Results

All headline numbers come from the locked test set of 8,068 patients, scored once after every model, feature set and alarm threshold had been fixed. The checks in Section 5.2, the hospital transfer in Section 5.3 and the analyses in Section 5.4 use training patients only, each scored by a model that never saw them (patient-grouped cross-validation, or a model trained in the other hospital). A model that guesses at random reaches an AUPRC of about 0.018, the share of positive hours.

### 5.1 Model comparison

Every learned model ranks patient-hours clearly better than the SIRS rule (Table 1). The best AUROC is 0.847 for random forest with all features (C), followed by boosting C at 0.844; their intervals overlap. SIRS reaches 0.637.

**Table 1.** Test set (8,068 patients, used once). A = measured values, B = test orders only, C = both. AUROC with 95% bootstrap interval; alarm thresholds chosen on training data by the challenge utility.

| Model | Features | AUROC (95% interval) | AUPRC | Utility | Recall | Precision | False alarms / patient-day |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SIRS rule | – | 0.637 (0.618–0.655) | 0.030 | 0.034 | 51% | 3% | 7.0 |
| Logistic regression | A | 0.746 (0.727–0.767) | 0.074 | 0.287 | 51% | 6% | 3.4 |
| Logistic regression | B | 0.767 (0.750–0.783) | 0.084 | 0.321 | 52% | 7% | 3.2 |
| Logistic regression | C | 0.796 (0.782–0.811) | 0.092 | 0.348 | 60% | 6% | 3.8 |
| Random forest | A | 0.827 (0.813–0.841) | 0.110 | 0.379 | 61% | 7% | 3.6 |
| Random forest | B | 0.819 (0.803–0.833) | 0.108 | 0.394 | 61% | 7% | 3.3 |
| Random forest | C | **0.847 (0.833–0.859)** | **0.121** | **0.415** | 72% | 6% | 4.6 |
| Boosting | A | 0.830 (0.816–0.845) | 0.095 | 0.374 | 68% | 6% | 4.5 |
| Boosting | B | 0.810 (0.794–0.827) | 0.097 | 0.373 | 66% | 6% | 4.3 |
| Boosting | C | 0.844 (0.830–0.857) | 0.113 | 0.401 | 69% | 6% | 4.3 |

The test results agree with cross-validation: no model lost more than 0.011 AUROC between the two. For reference, the challenge winner scored a utility of 0.360 on the hidden test set (Morrill et al., 2020). Our utilities are not directly comparable, because our test patients differ and hospital C is not among them.

The models are still far from clinical use. Only 6–7% of their alarm hours are correct, and they raise 3.2 to 4.6 false alarms per patient-day. SIRS is worse on both counts, with 3% precision and 7.0 false alarms per patient-day.

Compared at equal sensitivity, set to catch the same 53% of positive hours as SIRS, boosting with all features raises 2.4 false alarms per patient-day against 7.1 for SIRS (cross-validation).

### 5.2 Patient or doctor?

Knowing only which tests were ordered is nearly as good as knowing their results. On the test set, boosting with test orders alone (B) reaches 0.810 AUROC against 0.830 with measured values (A). A leads in AUROC by 0.020 (95% interval 0.007 to 0.033), but the two are level in AUPRC (difference −0.002, interval −0.014 to 0.009). For logistic regression, B is even ahead of A (0.767 against 0.746).

Using both kinds of information (C) beats either alone. Boosting C leads A by 0.013 AUROC (0.007 to 0.020) and B by 0.033 (0.022 to 0.044).

Three checks qualify this comparison (cross-validation):

- **Shared demographics.** A and B share six columns: age, gender, ICU unit type, time since hospital admission and hours in the ICU. Boosting on these alone reaches 0.724 AUROC, so part of both scores belongs to neither side.
- **Hidden test orders in A.** Boosting can see which values are still empty, which reveals whether a test was ever ordered. With the gaps filled, A drops only from 0.822 to 0.814 and stays above B (0.797).
- **Before clinicians act.** The data have no record of clinical suspicion, so we use a patient’s first lactate order as a stand-in. Before it, values lead test orders clearly (0.808 against 0.767); after it, the gap shrinks (0.790 against 0.776). On the test set the pattern is stronger: A leads B by 0.051 before the first lactate order (0.806 against 0.755), and B is slightly ahead after it (0.802 against 0.797).

SHAP values on 20,000 hours of patients it was not trained on show what boosting C relies on. Measured values carry 54% of the total importance, test orders 30% and demographics 16%. The single most used feature is `FiO2_hours_since`, the hours since the fraction of inspired oxygen was last recorded: a record of care rather than of the patient’s body. SHAP shows what a model uses, not what causes sepsis.

The models therefore read both the patient and the clinicians’ behaviour. The doctors’ signal is weaker in the hours before the first lactate order, when an early warning matters most.

### 5.3 Another hospital

A good score in one hospital does not carry over to the other. Every model and feature set loses AUROC when it is trained in one hospital and tested in the other, compared with a model trained on the same hospital’s patients (Table 2). All numbers in this section come from training patients.

**Table 2.** AUROC on each hospital’s patients, by where the model was trained. Change = other hospital minus same hospital, computed before rounding. Random forest was run with all features (C) only.

| Model | Features | B patients: trained in B | B patients: trained in A | Change | A patients: trained in A | A patients: trained in B | Change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | A | 0.756 | 0.717 | −0.038 | 0.757 | 0.699 | −0.057 |
| Logistic regression | B | 0.749 | 0.676 | −0.073 | 0.745 | 0.612 | −0.134 |
| Logistic regression | C | 0.800 | 0.729 | −0.072 | 0.775 | 0.615 | −0.160 |
| Random forest | C | 0.862 | 0.817 | −0.045 | 0.820 | 0.760 | −0.060 |
| Boosting | A | 0.819 | 0.705 | −0.114 | 0.792 | 0.724 | −0.068 |
| Boosting | B | 0.788 | 0.671 | −0.117 | 0.770 | 0.649 | −0.120 |
| Boosting | C | 0.835 | 0.714 | −0.121 | 0.805 | 0.718 | −0.087 |

- **Test orders transfer worst.** Trained in the other hospital, models with test orders alone end lowest in every case, down to 0.612 for logistic regression on hospital A’s patients.
- **The gain from combining disappears.** Within a hospital, C is the best feature set for both methods. In the other hospital, boosting C is level with A (0.714 against 0.705, and 0.718 against 0.724), and logistic regression C falls far below A on hospital A’s patients (0.615 against 0.699).
- **Values lose too.** Boosting A drops by 0.114 and 0.068, so differing ordering habits are not the only reason for the drop.
- **Random forest keeps much more of its score.** On the test set, random forest C and boosting C tie (0.847 and 0.844). In the other hospital, random forest drops by 0.045 and 0.060, boosting by 0.121 and 0.087. Two models with the same test score can deserve very different trust.

The hospitals also record different things. Hospital A never recorded EtCO2, and base excess was measured in 10.5% of hours in A against 0.2% in B.

### 5.4 Additional analyses

Two further questions were explored after the final test, on training patients only. They did not change the final models.

**Early testing.** For each of 34 vitals and labs and each hospital, patients were split into those tested in their first 6 hours and the rest. We compared the AUROC of the hospital’s own boosting C on their later hours. Of 55 comparisons with enough patients, the early-tested group was clearly worse (95% interval below zero) in 24 and clearly better in 2; chance alone would give about 3 clear differences. Table 3 lists the tests that were clearly worse in both hospitals. The first three are liver tests that are usually ordered together, so they count as one finding.

**Table 3.** AUROC of boosting C on later hours, patients tested in the first 6 hours / not tested.

| Test | Hospital A | Hospital B |
| --- | --- | --- |
| Bilirubin (total) | 0.763 / 0.824 | 0.806 / 0.859 |
| AST | 0.764 / 0.824 | 0.806 / 0.859 |
| Alkaline phosphatase | 0.759 / 0.825 | 0.806 / 0.859 |
| FiO2 | 0.797 / 0.831 | 0.823 / 0.850 |

Our reading is that clinicians test early the patients who already look ill, and among ill patients it is harder to tell who becomes septic. This fits the numbers but was not tested, and it does not mean that early testing harms the model.

**Removing hospital-specific tests.** Six tests are recorded very differently in the two hospitals: EtCO2, base excess, FiO2, pH, chloride and HCO3. Removing them from random forest (180 to 156 features) did not help it transfer (Table 4). AUROC in the other hospital stayed the same or fell slightly; the only gain was in AUPRC from A to B (+0.005, interval 0.002 to 0.010).

**Table 4.** Random forest AUROC with and without the six hospital-specific tests.

| Trained → tested | All 180 features | Without the six tests |
| --- | --- | --- |
| A → A | 0.820 | 0.814 |
| B → B | 0.862 | 0.858 |
| A → B | 0.817 | 0.815 |
| B → A | 0.760 | 0.758 |

## 6 Discussion and Limitations

### 6.1 What the results mean

**Is the model reading the patient or the doctor? Both.** Test orders alone come within 0.020 AUROC of measured values and match them in AUPRC, and the feature boosting uses most is a record of care. Values carry more of the signal before the first lactate order, so part of what the models use arrives only once clinicians have started to act. This matches what Agniel et al. (2018) and Lipton et al. (2016) found in other settings: the timing of tests is itself predictive.

**Does it still work in another hospital? Not as well.** Every model loses AUROC in the other hospital, models built on test orders alone end lowest, and the gain from adding test orders to values disappears. This fits the winning challenge team’s explanation for its collapse on hospital C, that measurement practices differ between hospitals (Morrill et al., 2020). Values lose too, however, so ordering habits are not the whole story.

**The method matters.** Random forest and boosting tie on the test set, yet random forest keeps far more of its score in the other hospital; a test score alone would not have shown this. Wolfrath et al. (2024) argue that simpler models may transfer better. Our results support this only in part: random forest transfers better than boosting, but logistic regression does not, and with all features it shows the largest drop of all (0.160 on hospital A’s patients).

**For clinical use**, more than nine in ten alarm hours of the best models are false, at 4.3 to 4.6 false alarms per patient-day. Alert fatigue is a known problem of deployed sepsis models (Wong et al., 2021), and these models would add to it.

### 6.2 Limitations

- **The label depends on clinicians.** Sepsis-3 onset requires a suspected infection, which is read from antibiotic and blood-culture orders. Even a model that sees only measured values therefore predicts a label partly defined by clinicians’ actions.
- **Values cannot be fully separated from ordering.** A lab value exists only after the test is ordered, and its forward-filled value changes only when it is ordered again. Filling the gaps removes the most direct trace, but model A still carries some ordering information.
- **Only two hospitals.** Transfer was tested between A and B only, with one setting per method, so we cannot say that random forest always transfers better. The challenge organisers report that most variables had similar distributions across hospitals (Reyna et al., 2020), so a truly new hospital may cost more than our drops suggest.
- **A rough stand-in for suspicion.** The first lactate order marks when clinicians may suspect sepsis, but lactate is also ordered for other reasons.
- **Checks on training patients.** The checks in Section 5.2, the transfer experiments and the analyses in Section 5.4 use cross-validation on training patients, not the locked test set.
- **Scores are not probabilities.** Balanced class weights push the risk scores up, so they rank patients but should not be read as the chance of sepsis.
- **Class imbalance.** We used balanced class weights and did not compare them with resampling methods such as SMOTE or undersampling.
- **Retrospective data only.** All results come from recorded data. We cannot say how clinicians would respond to the alarms, or whether the alarms would change outcomes.

### 6.3 Future work

Three experiments follow directly from these results:

- **Boosting with filled gaps, across hospitals.** This would show whether the pattern of empty values explains why boosting loses more than random forest, whose gaps are filled with medians.
- **A simpler boosting setting**, tested the same way, to see whether boosting fits the details of its own hospital too closely.
- **A small sequence model (GRU or LSTM)**, to ask whether a model that reads the whole time series depends on test orders too.

## 7 Conclusion

We asked whether a sepsis early-warning model reads the patient or the doctor, and whether it still works in a hospital it was not trained on. On 40,336 ICU patients, every learned model beat the SIRS rule, with test AUROC up to 0.847. The models read both: test orders alone came within 0.020 AUROC of measured values and matched them in AUPRC. In the other hospital every model lost ground, models built on test orders alone ended lowest, and random forest and boosting, tied on the test set, lost very different amounts. More than nine in ten alarms were still false. Before a benchmark score is trusted, a sepsis alarm should therefore be tested in a hospital it was not trained on, checked for how much it relies on ordering behaviour, and judged by its false alarms as well as its AUROC.

## References

- Agniel, D., Kohane, I. S., & Weber, G. M. (2018). Biases in electronic health record data due to processes within the healthcare system: retrospective observational study. *BMJ*, 361, k1479. <https://doi.org/10.1136/bmj.k1479>
- Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. C., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215–e220. <https://doi.org/10.1161/01.CIR.101.23.e215>
- Kumar, A., et al. (2006). Duration of hypotension before initiation of effective antimicrobial therapy is the critical determinant of survival in human septic shock. *Critical Care Medicine*, 34(6), 1589–1596. <https://doi.org/10.1097/01.CCM.0000217961.75225.E9>
- Lipton, Z. C., Kale, D. C., & Wetzel, R. (2016). Directly modeling missing data in sequences with RNNs: Improved classification of clinical time series. *Proceedings of the 1st Machine Learning for Healthcare Conference*, PMLR 56, 253–270. <https://proceedings.mlr.press/v56/Lipton16.html>
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*, 4765–4774. <https://arxiv.org/abs/1705.07874>
- Morrill, J., et al. (2019). The signature-based model for early detection of sepsis from electronic health records in the intensive care unit. *Computing in Cardiology 2019*, 46. <https://doi.org/10.23919/CinC49843.2019.9005805>
- Morrill, J. H., et al. (2020). Utilization of the signature method to identify the early onset of sepsis from multivariate physiological time series in critical care monitoring. *Critical Care Medicine*, 48(10), e976–e981. <https://doi.org/10.1097/CCM.0000000000004510>
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. <https://jmlr.org/papers/v12/pedregosa11a.html>
- Reyna, M. A., et al. (2020). Early prediction of sepsis from clinical data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*, 48(2), 210–217. <https://doi.org/10.1097/CCM.0000000000004145>
- Reyna, M. A., & Clifford, G. D. (2020). Voting of predictive models for clinical outcomes: consensus of algorithms for the early prediction of sepsis from clinical data and an analysis of the PhysioNet/Computing in Cardiology Challenge 2019. *arXiv:2012.11013*. <https://arxiv.org/abs/2012.11013>
- Rudd, K. E., et al. (2020). Global, regional, and national sepsis incidence and mortality, 1990–2017: Analysis for the Global Burden of Disease Study. *The Lancet*, 395(10219), 200–211. <https://doi.org/10.1016/S0140-6736(19)32989-7>
- Singer, M., et al. (2016). The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA*, 315(8), 801–810. <https://doi.org/10.1001/jama.2016.0287>
- Wolfrath, N., Wolfrath, J., Hu, H., Banerjee, A., & Kothari, A. N. (2024). Stronger baseline models: A key requirement for aligning machine learning research with clinical utility. *arXiv:2409.12116*. <https://arxiv.org/abs/2409.12116>
- Wong, A., Otles, E., Donnelly, J. P., et al. (2021). External validation of a widely implemented proprietary sepsis prediction model in hospitalized patients. *JAMA Internal Medicine*, 181(8). <https://doi.org/10.1001/jamainternmed.2021.2626>
