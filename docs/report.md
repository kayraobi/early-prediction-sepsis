# Learning Sepsis, or Learning Clinician Behavior?

**Early prediction of sepsis from hourly ICU data**

Kayra Yılmaz · Semiha Şeker · Fatma Şevval Akgül · Benjamin Šukalo

EE418 Introduction to Machine Learning · International University of Sarajevo · Fall 2026 · Draft of Dec 20, 2026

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

### 3.2 Label

### 3.3 Exploratory analysis

### 3.4 Train/test split

## 4 Methods

### 4.1 Causal feature engineering

### 4.2 Feature sets A, B and C

### 4.3 Models

### 4.4 Evaluation

### 4.5 Checks on the A/B/C comparison

### 4.6 Cross-hospital evaluation

## 5 Results

### 5.1 Model comparison

### 5.2 Patient or doctor?

### 5.3 Another hospital

### 5.4 Additional analyses

## 6 Discussion and Limitations

### 6.1 What the results mean

### 6.2 Limitations

### 6.3 Future work

## 7 Conclusion

## References

- Agniel, D., Kohane, I. S., & Weber, G. M. (2018). Biases in electronic health record data due to processes within the healthcare system: retrospective observational study. *BMJ*, 361, k1479. <https://doi.org/10.1136/bmj.k1479>
- Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. C., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215–e220. <https://doi.org/10.1161/01.CIR.101.23.e215>
- Kumar, A., et al. (2006). Duration of hypotension before initiation of effective antimicrobial therapy is the critical determinant of survival in human septic shock. *Critical Care Medicine*, 34(6), 1589–1596. <https://doi.org/10.1097/01.CCM.0000217961.75225.E9>
- Lipton, Z. C., Kale, D. C., & Wetzel, R. (2016). Directly modeling missing data in sequences with RNNs: Improved classification of clinical time series. *Proceedings of the 1st Machine Learning for Healthcare Conference*, PMLR 56, 253–270. <https://proceedings.mlr.press/v56/Lipton16.html>
- Morrill, J., et al. (2019). The signature-based model for early detection of sepsis from electronic health records in the intensive care unit. *Computing in Cardiology 2019*, 46. <https://doi.org/10.23919/CinC49843.2019.9005805>
- Morrill, J. H., et al. (2020). Utilization of the signature method to identify the early onset of sepsis from multivariate physiological time series in critical care monitoring. *Critical Care Medicine*, 48(10), e976–e981. <https://doi.org/10.1097/CCM.0000000000004510>
- Reyna, M. A., et al. (2020). Early prediction of sepsis from clinical data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*, 48(2), 210–217. <https://doi.org/10.1097/CCM.0000000000004145>
- Reyna, M. A., & Clifford, G. D. (2020). Voting of predictive models for clinical outcomes: consensus of algorithms for the early prediction of sepsis from clinical data and an analysis of the PhysioNet/Computing in Cardiology Challenge 2019. *arXiv:2012.11013*. <https://arxiv.org/abs/2012.11013>
- Rudd, K. E., et al. (2020). Global, regional, and national sepsis incidence and mortality, 1990–2017: Analysis for the Global Burden of Disease Study. *The Lancet*, 395(10219), 200–211. <https://doi.org/10.1016/S0140-6736(19)32989-7>
- Singer, M., et al. (2016). The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA*, 315(8), 801–810. <https://doi.org/10.1001/jama.2016.0287>
- Wolfrath, N., Wolfrath, J., Hu, H., Banerjee, A., & Kothari, A. N. (2024). Stronger baseline models: A key requirement for aligning machine learning research with clinical utility. *arXiv:2409.12116*. <https://arxiv.org/abs/2409.12116>
- Wong, A., Otles, E., Donnelly, J. P., et al. (2021). External validation of a widely implemented proprietary sepsis prediction model in hospitalized patients. *JAMA Internal Medicine*, 181(8). <https://doi.org/10.1001/jamainternmed.2021.2626>
