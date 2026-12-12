# Literature review

**Task Ş1** · Owner: Fatma Şevval Akgül · Feeds the report's *Introduction / Related work* (Ş2) and *Limitations* (Ş3)

Six papers, chosen to cover the three questions on pitch slide 6:

1. **Is the model reading the patient or the doctor?**
2. **Does it work in another hospital?**
3. **How many false alarms would a clinician get?**

For every paper: what they did, what they found, and how our project is different. A seventh, optional paper is listed under *Further reading*.

---

## At a glance

| # | Paper | Role for us | Key finding | How we differ |
|---|---|---|---|---|
| 1 | Reyna et al. 2020 (challenge paper) | The benchmark | 104 teams; scores were much better on hospitals A and B than on hospital C, which had no training data | We only have A and B, so we build our own unseen-hospital test (train on A → test on B, and the reverse) |
| 2 | Morrill et al. 2019/2020 (winning team) | The state of the art | Utility 0.360 overall but −0.123 on hospital C; the authors blame site-specific measurement practices | We test that explanation directly instead of chasing a higher score |
| 3 | Reyna & Clifford 2020 (voting of 70 algorithms) | Analysis of all entries | Combining models helped only modestly; all top-5 teams were negative on C | We diagnose *why* a single model fails to transfer, rather than combining models |
| 4 | Wolfrath et al. 2024 (stronger baselines) | Methodology | A well-tuned logistic regression often matches complex models | We include SIRS and logistic-regression baselines and can test their transfer on A↔B, which the authors could not do |
| 5 | Agniel et al. 2018 (biases in EHR data) | Informative missingness | *When* a lab was ordered predicted survival better than its *result* in 68% of tests | We measure the same effect inside an hourly sepsis predictor, and across hospitals |
| 6 | Lipton et al. 2016 (missingness indicators) | Informative missingness | A model fed only "was it measured?" flags came close to one fed the values | Our Model B is the same idea; we ask whether that signal can be *trusted*, not only whether it helps |

---

## 1. The challenge paper: Reyna et al. (2020)

**Citation.** Reyna, M. A., et al. (2020). Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*, 48(2), 210–217. https://doi.org/10.1097/CCM.0000000000004145

**What they did**
- Organised the 2019 PhysioNet/CinC Challenge: predict sepsis every hour from up to 40 routine ICU variables. 104 groups took part with 853 submissions.
- Released 40,336 patients from hospital systems A and B (this is our dataset) and kept 24,819 patients from A, B and a third system, C, hidden as the test set. Hospital C contributed **no** training data.
- Defined onset with Sepsis-3: the earlier of suspected infection (IV antibiotics plus blood cultures) and a rise of at least 2 points in SOFA score. Participants had to predict onset 6 to 12 hours ahead (in the released files, `SepsisLabel` turns on 6 h before onset).
- Designed a clinical **utility score**. For septic patients it rewards alarms from 12 h before to 3 h after onset (most at 6 h before) and penalises missed or late alarms; for non-septic patients, every alarm costs a small penalty. It is normalised so that a perfect model scores **1** and a model that never raises an alarm scores **0**. A negative score is therefore *worse than doing nothing*.

**Key results**
- Many different methods could predict sepsis hours before clinical recognition, but performance was much better on hospitals A and B than on C.
- The authors note that entries which overfit the shared data tended to have "encoded data collection behaviors specific to a given hospital system".
- On A and B, a team's utility score tracked its AUROC closely (ρ ≈ 0.79 and 0.84). On C, that relationship almost disappeared (ρ ≈ 0.05).

**How we are different**
- We cannot access hospital C, so we create our own unseen-hospital test by training on A and testing on B (and the reverse), next to the usual within-hospital score.
- We report AUROC, AUPRC, recall/precision and **false alarms per patient-day** instead of one utility number, so the cost of false alarms is visible on its own.
- Our goal is not a leaderboard score; it is to explain the collapse from A/B to C.

**Limitation to keep in mind (for Ş3).** The paper reports that most variables had similar distributions across hospitals. The shift between A and B may therefore be milder than the shift to C, so any drop we measure may *underestimate* the real-world drop.

---

## 2. The winning team: Morrill et al. (2019, extended 2020)

**Citation.**
- Morrill, J., et al. (2019). The Signature-based Model for Early Detection of Sepsis from Electronic Health Records in the Intensive Care Unit. *Computing in Cardiology 2019*, 46. https://doi.org/10.23919/CinC49843.2019.9005805
- Morrill, J. H., et al. (2020). Utilization of the Signature Method to Identify the Early Onset of Sepsis From Multivariate Physiological Time Series in Critical Care Monitoring. *Critical Care Medicine*, 48(10), e976–e981. https://doi.org/10.1097/CCM.0000000000004510

**What they did**
- Oxford team "Can I get your Signature?". Model: LightGBM gradient boosting, trained as a regressor on a target derived from the utility score.
- Missing values were forward-filled within each patient; values never measured were left as NaN for the trees to handle.
- Features: the 40 raw variables, hand-crafted features (partial SOFA, shock index, lab ratios, rolling max/min of vitals), **counters of how many times temperature and each lab were measured in a look-back window**, time since ICU admission, and *path signatures* (a mathematical summary of the shape of a time series over a sliding window).
- 5-fold cross-validation with no patient appearing in more than one fold.

**Key results**
- Cross-validation utility 0.434 (A 0.442, B 0.421); AUROC 0.868.
- Official test: **0.360 overall — A 0.433, B 0.434, C −0.123** (1st place).
- Time since admission was the single most important feature; on its own it reached a utility of 0.282.
- The authors attribute the failure on C to physician-dependent measurement practices and local hospital policies, and suggest training only on variables measured at fixed, scheduled times.
- The median alarm came about 25 h before onset, mostly far earlier than the 6-hour target.

**How we are different**
- Their measurement counters are essentially our `<col>_n_measured` columns, which belong to our **Model B (test orders)**. They *proposed* the measurement-practice explanation in their discussion; our A/B/C experiment *tests* it.
- Their cross-validation was already grouped by patient, yet the score still fell from 0.434 to −0.123 on a new hospital. Patient-level splitting is necessary but not sufficient, which is why we add the A↔B test.
- We use simpler, interpretable features (6-hour rolling statistics, deltas, SIRS, shock index) and explain predictions with SHAP instead of path signatures.

---

## 3. Analysis of all entries: Reyna & Clifford (2020)

**Citation.** Reyna, M. A., & Clifford, G. D. (2020). Voting of predictive models for clinical outcomes: consensus of algorithms for the early prediction of sepsis from clinical data and an analysis of the PhysioNet/Computing in Cardiology Challenge 2019. *arXiv:2012.11013*. https://arxiv.org/abs/2012.11013

**What they did**
- Took the 70 challenge algorithms that could be re-run on the training data and had positive utility on both training hospitals (out of 88 scored on the full test set).
- Built a consensus "voting" model: chose members by greedy selection on A and B, used a majority vote for A and B, and a stricter rule for C (all but one model must say "sepsis").
- Published the per-hospital scores of every team.

**Key results**
- The voting model beat the individual models only modestly on each test set.
- All five top teams scored negative on hospital C: −0.123 (winner), −0.042, −0.146, −0.156 and −0.094.
- On C, the models largely agreed with each other, which limited what voting could gain. The few models that did generalise to C were weak overall.

**How we are different**
- They try to fix the problem by *combining* models; we try to *diagnose* it in one model.
- *Our reading:* if 70 different models make the same mistakes on a new hospital, they probably share a shortcut. Our A/B/C experiment checks whether test-order features are that shortcut.
- This paper is the source of the numbers on our pitch slide 6 and in the README overview.

---

## 4. Stronger baselines: Wolfrath et al. (2024)

**Citation.** Wolfrath, N., Wolfrath, J., Hu, H., Banerjee, A., & Kothari, A. N. (2024). Stronger Baseline Models: A Key Requirement for Aligning Machine Learning Research with Clinical Utility. *arXiv:2409.12116*. https://arxiv.org/abs/2409.12116

**What they did**
- Revisited five published clinical ML studies (COVID-19 PCR testing, heart disease, gastrectomy mortality, COVID-19 mortality, and the PhysioNet 2019 sepsis challenge).
- Compared the published complex models (gradient boosting, transformer, AutoML ensemble, autoencoder) with a carefully built logistic regression: class weights, interaction and polynomial terms, LASSO when there are many predictors.

**Key results**
- The tuned logistic regression was often very close to the complex model, and sometimes better out of sample. On external heart-disease data it beat the transformer (AUC 0.80 vs 0.77).
- For sepsis they ran no new experiment, because the hidden test data were never released. They point out that the top five teams, mostly gradient-boosted models, all scored negative on the unseen hospital, and argue that simpler models would likely have generalised better.
- They propose four questions every clinical ML study should answer: Were strong baselines built carefully? Is the model interpretable enough for clinical use? Are the metrics tied to clinical utility, and are models evaluated on predicted probabilities? Is the training data representative of the target population?

**How we are different**
- We follow their checklist: a SIRS rule and a logistic-regression baseline, AUROC/AUPRC on predicted probabilities, false alarms per patient-day, and separate results per hospital.
- They could only *argue* that simpler models would transfer better on sepsis data. With A↔B we can *test* it: does logistic regression lose less than LightGBM when the hospital changes?

---

## 5. Informative missingness I: Agniel, Kohane & Weber (2018)

**Citation.** Agniel, D., Kohane, I. S., & Weber, G. M. (2018). Biases in electronic health record data due to processes within the healthcare system: retrospective observational study. *BMJ*, 361, k1479. https://doi.org/10.1136/bmj.k1479

**What they did**
- 669,452 patients from two Boston hospitals over one year (2005–2006), 272 common lab tests, outcome = 3-year survival.
- Treated every lab test as two separate signals: the **result** (the patient's physiology) and the **timing** of the order (the healthcare process, i.e. the clinician's behaviour).

**Key results**
- Whether a test was ordered at all was linked to survival for 233 of 272 tests (86%).
- The timing of the order predicted survival **better than the test result** for 118 of 174 tests (68%).
- Conclusion: healthcare processes are a signal, not noise. If they are not modelled explicitly, EHR data are unsuitable for many research questions.

**How we are different**
- This paper is the basis of our title, *learning sepsis or learning clinician behaviour?* They split value from timing for long-term survival in a general hospital population; we apply the same split to hour-by-hour sepsis prediction in the ICU (Model A = values, Model B = test orders).
- We add the cross-hospital question: if the "process" signal reflects one hospital's habits, it should transfer worse than the physiology signal.

---

## 6. Informative missingness II: Lipton, Kale & Wetzel (2016)

**Citation.** Lipton, Z. C., Kale, D. C., & Wetzel, R. (2016). Directly Modeling Missing Data in Sequences with RNNs: Improved Classification of Clinical Time Series. *Proceedings of the 1st Machine Learning for Healthcare Conference*, PMLR 56, 253–270. https://proceedings.mlr.press/v56/Lipton16.html (preprint: arXiv:1606.04130)

**What they did**
- 10,401 paediatric ICU stays (Children's Hospital Los Angeles), 13 variables, the 128 most frequent diagnoses; LSTM networks.
- Compared simple imputation (zero-fill, forward-fill) with adding binary **missingness indicators** ("was this variable measured at this time step?"). For linear models they hand-engineered missingness features such as "ever measured" and measurement frequency.

**Key results (micro-AUC)**
- Forward-fill only: 0.860 · forward-fill + indicators: 0.869 · best (zero-fill + indicators): 0.873.
- **Indicators only, no values at all: 0.841**, close to the model that sees the values. For some diagnoses, *which* tests were run was about as predictive as their results.
- They note that missingness here is not random but reflects decisions by caregivers.

**How we are different**
- Their "indicators only" model is the same idea as our **Model B**, and their engineered features are close cousins of our `_measured`, `_hours_since` and `_n_measured` columns.
- They treat missingness as free extra accuracy. We ask whether it can be *trusted*: an early-warning model that relies on test orders stays silent until a clinician is already suspicious, and may not transfer to a hospital with different ordering habits.
- Our task is real-time, hourly early warning with strictly causal features, not a stay-level diagnosis task.

---

## Further reading (optional 7th paper): Wong et al. (2021)

**Citation.** Wong, A., Otles, E., Donnelly, J. P., et al. (2021). External Validation of a Widely Implemented Proprietary Sepsis Prediction Model in Hospitalized Patients. *JAMA Internal Medicine*, 181(8). https://doi.org/10.1001/jamainternmed.2021.2626

- External validation of the Epic Sepsis Model, a penalised logistic regression used in hundreds of US hospitals, on 38,455 hospitalisations (27,697 patients) at Michigan Medicine; 7% developed sepsis.
- AUROC was only 0.63. The model missed 67% of sepsis patients while still alerting on 18% of all hospitalisations, a heavy alert-fatigue burden.
- Why it matters for us: it is real deployment evidence for our third question (false alarms), and for why external validation matters. In the university's press release, the authors also explain that the model was developed to predict sepsis at the time clinicians recognised it, which is again a model learning clinician behaviour.

---

## Where our project fits

Taken together, these papers show that:

- *whether* and *when* a test is ordered is highly predictive (Agniel 2018; Lipton 2016);
- the challenge winner used measurement counters, collapsed on an unseen hospital, and its authors blamed measurement practices (Morrill 2020; Reyna 2020);
- the failure on the new hospital was shared by almost every team (Reyna & Clifford 2020);
- complex models are not clearly better than well-tuned simple ones, especially out of sample (Wolfrath 2024);
- deployed sepsis models can produce many false alarms while missing most cases (Wong 2021).

Among the papers reviewed here, none separates the **value** signal from the **test-order** signal inside a sepsis early-warning model and then checks **which of the two survives a change of hospital**. That is exactly our A/B/C experiment combined with the A↔B evaluation.

| Our question | Papers | Our experiment |
|---|---|---|
| Patient or doctor? | Agniel 2018, Lipton 2016, Morrill 2020 | Models A / B / C (values / test orders / both) |
| Another hospital? | Reyna 2020, Reyna & Clifford 2020, Morrill 2020 | Train on A → test on B, and the reverse |
| How many false alarms? | Wolfrath 2024, Wong 2021 | False alarms per patient-day at the tuned threshold; SIRS and logistic-regression baselines |

---

## Notes for the team (suggestions from the literature, to discuss)

1. **ICULOS in both feature sets (→ K4).** Time since admission was the winner's most important feature (utility 0.282 on its own). It is part of the demographics that both our Model A and Model B contain. A small "demographics only" reference model would show how much of A's and B's score comes from ICULOS alone.
2. **Model A may still see test orders indirectly (→ K4, B2).** A lab's `_ffill` value stays empty until the lab is first measured, and LightGBM can use NaN directly. If Model A should truly see "values only", check that these NaNs are imputed (e.g. with the training median) before fitting A. Even then, a forward-filled lab only changes when it is re-ordered, so A cannot be made 100% free of ordering information. This belongs in Limitations (Ş3).
3. **Report within-hospital and cross-hospital scores side by side (→ B4).** Morrill's patient-grouped CV still overestimated performance on a new hospital by a wide margin.
4. **Tune the logistic-regression baseline properly (→ B2, B3).** Use class weights and a few interaction terms, as Wolfrath et al. recommend; otherwise "LightGBM beats LR" tells us little.
5. **Optional (→ B1):** also compute the challenge's normalised utility, so readers can relate our numbers to 0.360 and −0.123. It is not directly comparable, because our test split is not the hidden test set.

---

## References

1. Reyna, M. A., et al. (2020). Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*, 48(2), 210–217. https://doi.org/10.1097/CCM.0000000000004145
2. Morrill, J., et al. (2019). The Signature-based Model for Early Detection of Sepsis from Electronic Health Records in the Intensive Care Unit. *Computing in Cardiology 2019*, 46. https://doi.org/10.23919/CinC49843.2019.9005805
3. Morrill, J. H., et al. (2020). Utilization of the Signature Method to Identify the Early Onset of Sepsis From Multivariate Physiological Time Series in Critical Care Monitoring. *Critical Care Medicine*, 48(10), e976–e981. https://doi.org/10.1097/CCM.0000000000004510
4. Reyna, M. A., & Clifford, G. D. (2020). Voting of predictive models for clinical outcomes: consensus of algorithms for the early prediction of sepsis from clinical data and an analysis of the PhysioNet/Computing in Cardiology Challenge 2019. *arXiv:2012.11013*.
5. Wolfrath, N., Wolfrath, J., Hu, H., Banerjee, A., & Kothari, A. N. (2024). Stronger Baseline Models: A Key Requirement for Aligning Machine Learning Research with Clinical Utility. *arXiv:2409.12116*.
6. Agniel, D., Kohane, I. S., & Weber, G. M. (2018). Biases in electronic health record data due to processes within the healthcare system: retrospective observational study. *BMJ*, 361, k1479. https://doi.org/10.1136/bmj.k1479
7. Lipton, Z. C., Kale, D. C., & Wetzel, R. (2016). Directly Modeling Missing Data in Sequences with RNNs: Improved Classification of Clinical Time Series. *Proceedings of Machine Learning Research*, 56, 253–270.
8. Wong, A., Otles, E., Donnelly, J. P., et al. (2021). External Validation of a Widely Implemented Proprietary Sepsis Prediction Model in Hospitalized Patients. *JAMA Internal Medicine*, 181(8). https://doi.org/10.1001/jamainternmed.2021.2626
