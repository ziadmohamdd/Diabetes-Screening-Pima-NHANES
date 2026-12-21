# Diabetes Screening on Pima and NHANES: Full Project Documentation

**Phase I and Phase II, AID427 New Trends in Data Science**

Faculty of Computer Science and Information Technology, Artificial Intelligence and Data Science Program, Egypt-Japan University of Science and Technology (E-JUST), Alexandria, Egypt.

| Student ID | Name | Role |
|---|---|---|
| 320230001 | Mohamed Adham Elhadidi | Team member |
| 320230008 | Mohamed Hussien Kamal | Team member |
| 320230025 | Ziad Elsayed Fouad | Team leader |

Code, data and results: https://github.com/ziadmohamdd/Diabetes-Screening-Pima-NHANES

Every number in this document comes from the executed notebooks (`phase1.ipynb`, run of 2026-11-23; `phase2.ipynb`, run of 2026-12-21) and the tables they write to `results/` and `results/phase2/`. Section references in square brackets, such as [P1 §8] or [P2 §8], point to sections of the Phase 1 or Phase 2 notebook.

## Contents

**Part I. Overview**

- 1\. Project summary
- 2\. Problem and objectives
- 3\. What was done, phase by phase
- 4\. Repository map
- 5\. Environment and reproducibility

**Part II. Phase I: the Pima Indians data**

- 6\. Data provenance and the leakage audit
- 7\. Evaluation protocol
- 8\. Baseline: seven classifiers on all eight features
- 9\. Linear dimensionality reduction
- 10\. Nonlinear dimensionality reduction
- 11\. Clustering without labels
- 12\. Filter, wrapper and embedded feature selection
- 13\. Metaheuristic feature selection against the exact optimum
- 14\. Prediction comparison on identical folds
- 15\. Nested tuning and the historical pipeline re-estimated
- 16\. Finalist, locked test and error analysis
- 17\. Related work and reconciliation with the old version
- 18\. Phase I conclusions and what they meant for Phase II

**Part III. Phase II: the merged Pima + NHANES cohort**

- 19\. Why a second dataset, and why NHANES
- 20\. Building and auditing the merged cohort
- 21\. Protocol and preprocessing
- 22\. Exploratory analysis
- 23\. Linear and nonlinear dimensionality reduction
- 24\. Clustering methods
- 25\. Feature selection
- 26\. The five neural and neuro-fuzzy models
- 27\. The metaheuristic tuning framework
- 28\. Nested leaderboard and the effect of tuning
- 29\. Which searcher is better?
- 30\. Finalist and locked test results
- 31\. Over- and underfitting
- 32\. Transfer between cohorts
- 33\. Comparison with published work and our contributions
- 34\. Discussion
- 35\. Limitations
- 36\. Conclusions and future work

**Part IV. Code reference**

- 37\. `phase2_models.py`
- 38\. `data/build_merged.py`
- 39\. Notebook section maps
- 40\. Result tables and figure scripts

**Part V. Deliverables and rubric checklists**

- 41\. Deliverables
- 42\. Phase I cover-sheet checklist
- 43\. Phase II cover-sheet checklist

**Appendices**

- A\. Glossary of methods and metrics
- B\. References

---

# Part I. Overview

## 1. Project summary

The project predicts type 2 diabetes from routine measurements, for screening. It ran in two phases.

**Phase I (PimaLens)** worked on the Pima Indians Diabetes Database: 768 women of Pima heritage aged 21 or older, 8 measurements. It began with an audit of an earlier version of our own pipeline, which had reported 87.8% accuracy and 0.942 ROC-AUC. The audit showed those numbers came from data leakage. We rebuilt the study with a locked test set and nested cross-validation, then compared linear and nonlinear dimensionality reduction, clustering, filter, wrapper and embedded feature selection, and a genetic algorithm (GA) against binary particle swarm optimization (BPSO), graded against the exact optimum from an exhaustive search.

**Phase II** merged the Pima data with 1,604 women from the U.S. National Health and Nutrition Examination Survey (NHANES 2005–2006 and 2007–2008) who took the same 2-hour oral glucose tolerance test. The merged cohort has 2,372 patients and 15 measurements. On it we compared five neural and neuro-fuzzy models (RBF network, LVQ1, feedforward MLP, Elman feedback network, ANFIS), each run untuned and tuned by PSO, a GA and random search with the same budget, against logistic regression. We repeated the reduction, clustering and feature-selection analyses on the larger data and tested how well each model transfers from one cohort to the other.

| | Phase I | Phase II |
|---|---|---|
| Patients | 768 (Pima) | 2,372 (768 Pima + 1,604 NHANES) |
| Measurements | 8 | 15 plus a source flag |
| Diabetes prevalence | 34.9% | 14.8% overall (34.9% Pima, 5.2% NHANES) |
| Locked test set | 154 patients | 475 patients |
| Final model | Logistic regression on 4 measurements | Logistic regression on all 16 inputs |
| Cross-validated AUC | 0.846 ± 0.015 | 0.918 ± 0.008 |
| Test AUC (95% CI) | 0.811 (0.736–0.871) | 0.910 (0.874–0.943) |
| Test accuracy at 0.5 | 69.5% | 89.5% |
| Test recall at screening threshold | 88.9% (48 of 54) | 77.5% (55 of 71) |
| Main finding | The old 87.8% was leakage; honest accuracy is 75.9% for the old pipeline and 79.2% for ours | Tuning repairs poor defaults; PSO's edge is small; no tuned network beats logistic regression |

## 2. Problem and objectives

Diabetes affected about 536.6 million adults aged 20 to 79 in 2021, and many cases in the United States remain undiagnosed. A cheap model that ranks people by risk from routine measurements helps decide who needs a confirmatory laboratory test. In screening, missing a diabetic patient costs more than a false alarm, so the primary metric is ROC-AUC, and every final model also gets a high-recall screening threshold fixed in advance.

**Phase I questions:**
1. Are the earlier headline numbers valid?
2. Does nonlinear dimensionality reduction beat using all eight features?
3. Do GA and binary PSO find the best feature subset, and at what cost compared with exhaustive search?
4. Which features matter once leakage is removed?

**Phase II questions:**
1. How much does metaheuristic tuning improve RBF, LVQ, MLP, Elman and ANFIS models over their defaults, when everything else is held fixed?
2. Is PSO a better tuner than a GA or random search at the same budget?
3. Do tuned networks beat a linear baseline, and how well do they transfer between the two cohorts?

## 3. What was done, phase by phase

| Step | Phase I | Phase II |
|---|---|---|
| Data | Verified the Pima file by checksum and an independent mirror; rebuilt the leaking "clean" file and proved the leak | Downloaded 24 NHANES files, merged them with Pima by a build script, audited the merge |
| Protocol | Locked 20% test, 5 shared outer folds, nested inner 5-fold CV | Same design, stratified by source × outcome, inner 3-fold CV for searches |
| Preprocessing | Zeros → missing, scaling, KNN imputation inside folds | Same, plus structurally missing columns and a source flag |
| Linear reduction | PCA, LDA, truncated SVD | PCA, LDA, truncated SVD |
| Nonlinear reduction | Kernel PCA, own symmetric SNE, t-SNE, UMAP, metric and non-metric MDS, Isomap, LLE | Same eleven methods on 1,000 patients |
| Clustering | K-means | Agglomerative (Ward, average), K-means, fuzzy c-means, SOM, DBSCAN |
| Feature selection | MI filter; forward, backward, RFECV wrappers; L1, L2, elastic net; GA, BPSO, random search; exhaustive over 255 subsets | MI filter; forward, backward wrappers; L1, L2, elastic net; GA, BPSO, random search; exhaustive over 32,767 subsets |
| Models | LR, KNN, SVM, naive Bayes, decision tree, random forest, gradient boosting | RBF, LVQ1, MLP, Elman, ANFIS (each default, PSO, GA, random search) and LR |
| Tuning | Nested grid search | Nested PSO, GA and random search, budget 64; 10-seed searcher study with Wilcoxon tests |
| Evaluation | Confusion matrices, all metrics, bootstrap CI, error analysis, learning curve | Same, plus per-source AUC, source-flag ablation and cross-cohort external validation |
| Paper | IEEE paper (PimaLens) | IEEE paper (PSO- and GA-tuned neural and neuro-fuzzy models) |

## 4. Repository map

```
├── phase1.ipynb                     Phase I executed notebook (71 cells)
├── phase2.ipynb                     Phase II executed notebook (48 cells)
├── phase2_models.py                 RBF, LVQ1, Elman, ANFIS, MLP, FCM, SOM, PSO/GA/random tuners
├── data/
│   ├── pima_indians_diabetes.csv    verified raw Pima data (768 patients)
│   ├── merged_pima_nhanes.csv       merged cohort (2,372 patients), rebuilt by the notebook
│   ├── build_merged.py              builds the merged file from the raw CDC files
│   ├── nhanes_2005_2006/            12 raw NHANES .xpt files
│   ├── nhanes_2007_2008/            12 raw NHANES .xpt files
│   └── provenance/                  OpenML ARFF and metadata, UCI mirror, pima.info
├── results/                         Phase I result tables (CSV)
│   └── phase2/                      Phase II result tables (CSV) and figure data
├── paper/                           Phase I IEEE paper (PDF and LaTeX) and figure script
│   └── phase2/                      Phase II IEEE paper (LaTeX), figures and figure script
├── docs/                            technical documentation (this file and the per-phase ones)
├── presentation/                    Phase II slides (HTML and PDF) and video script
├── archive/                         the original notebook and documentation, kept as evidence
└── requirements.txt                 exact package versions
```

## 5. Environment and reproducibility

- **Software.** Python 3.13.9 in `.venv`, with scikit-learn 1.9.1, NumPy 2.3.5, pandas 3.1.1, SciPy 1.18.1 and umap-learn 0.6.0. Exact versions are in `requirements.txt`.
- **Hardware.** A 20-thread CPU. Phase I runs in about 10 minutes; Phase II in 9.2 minutes on 18 workers.
- **Determinism.** All randomness is seeded (test split 42, inner folds 7, searchers 0 to 9). Two consecutive Phase I runs produced identical tables; only runtimes differed.
- **Commands** (PowerShell, from the project folder):

```
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace phase1.ipynb --ExecutePreprocessor.timeout=-1
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace phase2.ipynb --ExecutePreprocessor.timeout=-1
.venv\Scripts\python.exe paper\phase2\make_figures_phase2.py
```

Use `python -m nbconvert` from the venv rather than `python -m jupyter nbconvert`, which on this machine dispatches to a different system Python.

---

# Part II. Phase I: the Pima Indians data

## 6. Data provenance and the leakage audit [P1 §1]

### 6.1 Sources

The data files were not in the project folder at audit time, so the raw data was obtained again on 2026-11-23 and stored in `data/provenance/`.

| File | Source | Check (asserted in the notebook) |
|---|---|---|
| `dataset_37_diabetes.arff` | OpenML data id 37 "diabetes" v1 | MD5 `3cbaa3e54586aa88cf6aacb4033e4470` equals the checksum OpenML publishes |
| `jbrownlee_pima.csv` | Independent mirror of the UCI file | Identical to the ARFF row by row, labels included |
| `duke_pima.info` | UCI documentation `pima.info` | 768 instances, 500 / 268 classes |
| `data/pima_indians_diabetes.csv` | CSV export of the ARFF | Identical to the ARFF |

The outcome is a positive diabetes test under WHO criteria. The eight measurements are pregnancies, 2-hour plasma glucose, diastolic blood pressure, triceps skin fold, 2-hour serum insulin, BMI, diabetes pedigree function (DPF) and age.

### 6.2 What the old pipeline did

The earlier version of the notebook loaded two files, a raw copy and a "cleaned" copy, stacked them into 1,536 rows and removed exact duplicates to get 1,144 rows. It then reported 87.8% accuracy and 0.942 AUC for gradient boosting on five GA-selected features, with a decision threshold of 0.35.

### 6.3 Were the two files different patients? No.

The "cleaned" file was not available, so the notebook rebuilt the suspected version: each invalid zero replaced by the median of observed values in the patient's own outcome class. The rebuild reproduces the old notebook's printed table exactly: 1,536 → 1,144 rows after de-duplication, and every column's count and mean match to within 5 × 10⁻⁷.

- The columns that were never imputed (pregnancies, DPF, age, outcome) agree for all 768 rows, and every observed value agrees. The 392 complete-case patients are exact copies, which is why exactly 392 rows were removed as duplicates.
- Each class gets exactly one fill value. For insulin it is 102.5 for negatives and 169.5 for positives.
- Among the 374 patients with missing insulin, **the filled insulin alone predicts the outcome with AUC 1.000**. Genuine insulin on the 394 observed patients gives AUC 0.732.
- In the old split, 376 patients appeared twice, and **128 of the 229 test rows (55.9%) had their own patient in training**.
- The model and the threshold had also been chosen by looking at test-set results.

**Decision:** use the raw file only, one row per patient. The cleaned version is never used for modelling.

![Missing values hidden as zeros](figures_phase1/fig_missingness.png)

![Evidence for the label leak](figures_phase1/fig_leak.png)

### 6.4 Raw data profile (768 patients)

| | Count | Share |
|---|---|---|
| Outcome 0 / 1 | 500 / 268 | 65.1% / 34.9% |
| Insulin = 0 (missing) | 374 | 48.7% |
| Skin thickness = 0 | 227 | 29.6% |
| Blood pressure = 0 | 35 | 4.6% |
| BMI = 0 | 11 | 1.4% |
| Glucose = 0 | 5 | 0.7% |
| Complete cases | 392 | 51.0% |

Pregnancies = 0 (111 patients) is a real value and is kept.

## 7. Evaluation protocol [P1 §0, §2]

| Element | Choice |
|---|---|
| Test set | Stratified 20% (154 patients, 54 positive), seed 42, held in a `TestVault` object that can be opened only once |
| Development set | 614 patients (214 positive) |
| Outer folds | One `StratifiedKFold(5, shuffle, 42)` split reused by every experiment |
| Inner CV | `StratifiedKFold(5, shuffle, 7)` inside each outer training fold, for tuning, wrappers, embedded C selection, MI-k selection and metaheuristic searches |
| Preprocessing | Keep requested raw columns → zeros to missing → `StandardScaler` → `KNNImputer(5)`, fitted per fold |
| Unsupervised reducers | Wrapped so the outcome is never passed to `fit` (without the wrapper, scikit-learn passes `y` to UMAP and it silently runs supervised UMAP) |
| Primary metric | Mean outer 5-fold ROC-AUC; mean 5-fold accuracy always reported alongside |
| Finalist rule | Highest mean CV AUC; ties within 0.001 go to fewer raw measurements, then the simpler model |
| Threshold rule | Highest threshold with out-of-fold recall ≥ 0.85 on the development set |
| Parsimony unit | A feature must earn ≥ 0.002 AUC (SFS tolerance, MI-k rule, metaheuristic penalty) |

The rules were fixed before any model was scored.

## 8. Baseline: seven classifiers on all eight features [P1 §3]

| Classifier | Accuracy (mean ± SD) | ROC-AUC | Train AUC | Train − CV AUC |
|---|---|---|---|---|
| Logistic regression | 0.788 ± 0.020 | 0.844 | 0.852 | 0.008 |
| Random forest (200 trees, depth 6) | 0.767 ± 0.017 | 0.836 | 0.977 | 0.141 |
| Gaussian naive Bayes | 0.757 ± 0.026 | 0.831 | 0.838 | 0.007 |
| SVM (RBF kernel) | 0.764 ± 0.030 | 0.831 | 0.905 | 0.074 |
| Gradient boosting (150, depth 3) | 0.752 ± 0.008 | 0.820 | 0.982 | 0.162 |
| KNN (k = 7) | 0.754 ± 0.043 | 0.810 | 0.893 | 0.083 |
| Decision tree (depth 5) | 0.753 ± 0.034 | 0.787 | 0.921 | 0.133 |

The ranking reverses the old one. Without leaked insulin values and duplicated patients, the tree ensembles no longer lead: they overfit (train AUC about 0.98), while logistic regression generalises best.

![Training against validation AUC](figures_phase1/fig_fit.png)

## 9. Linear dimensionality reduction [P1 §4]

- **PCA** on the standardised development data: PC1 explains 32.2% and PC2 19.7% of the variance; 5 components reach 80% and 6 reach 90%.
- **Truncated SVD** gives the same ratios, because the standardised features are already almost centred (largest absolute column mean 0.011).
- **LDA** (binary) has exactly one axis. Its largest weights are glucose 0.91, BMI 0.49 and pregnancies 0.28.

## 10. Nonlinear dimensionality reduction [P1 §5]

### 10.1 Our own SNE

The from-scratch SNE is symmetric SNE: joint probabilities p_ij = (p_j|i + p_i|j) / 2n in the input space and a joint Gaussian q_ij ∝ exp(−‖y_i − y_j‖²) in the map. The gradient of the Kullback-Leibler cost is 4 Σ_j (p_ij − q_ij)(y_i − y_j). Three checks pass:

- the achieved perplexities equal the target (30.000);
- the analytic gradient matches a finite-difference gradient of the KL objective (relative error 2 × 10⁻¹⁰);
- the KL cost falls from 2.86 to 1.33 over 1,000 iterations.

### 10.2 Eleven methods on the same 614 patients (2-D)

| Method | Trustworthiness k = 5 / 10 / 30 | 10-NN label agreement | Seconds | Can map new patients |
|---|---|---|---|---|
| t-SNE | 0.977 / **0.958** / 0.912 | 0.694 | 0.7 | no |
| UMAP | 0.947 / 0.935 / 0.900 | 0.693 | 8 | yes |
| SNE (ours, symmetric) | 0.856 / 0.858 / 0.861 | 0.674 | 13 | no |
| Metric MDS | 0.848 / 0.855 / 0.870 | 0.677 | 0.6 | no |
| Non-metric MDS | 0.851 / 0.855 / 0.870 | 0.672 | 3 | no |
| Isomap (k = 15) | 0.827 / 0.833 / 0.842 | 0.668 | 0.05 | yes |
| PCA | 0.831 / 0.831 / 0.844 | 0.675 | < 0.01 | yes |
| Truncated SVD | 0.831 / 0.831 / 0.844 | 0.675 | < 0.01 | yes |
| Kernel PCA (RBF, γ = 0.1) | 0.793 / 0.798 / 0.804 | 0.665 | 0.01 | yes |
| LLE (k = 15) | 0.773 / 0.774 / 0.787 | 0.668 | 0.07 | yes |
| LDA (supervised, 1-D) | 0.657 / 0.661 / 0.675 | 0.710 | < 0.01 | yes |

The 8-D reference label agreement is 0.696 and the majority-class rate is 0.652. t-SNE and UMAP preserve neighbourhoods best, but no unsupervised embedding raises class agreement above the original 8-D space, so the class overlap seen in the plots is real. Only LDA, which uses the labels, shows more separation. SNE trails t-SNE by about 0.10 in trustworthiness at k = 10, which is the crowding problem that t-SNE's heavy-tailed kernel was designed to fix.

![Phase I embeddings](figures_phase1/fig_embeddings.png)

![Phase I embedding quality](figures_phase1/fig_quality.png)

## 11. Clustering without labels [P1 §6]

K-means with k chosen by silhouette (k = 2, silhouette 0.21) splits the patients into an older, heavier, higher-glucose cluster and a younger, leaner one. Computed afterwards, the diabetes rates are 58% and 16%. Agreement with the diagnosis is weak: ARI 0.19 and NMI 0.15, and 118 of the 279 patients in the "high-risk" cluster are not diabetic. The clusters are risk profiles, not the diagnosis. The notebook shows before and after plots: raw glucose against BMI, PCA coloured by the known outcome, and PCA and UMAP coloured by cluster.

![Phase I clustering](figures_phase1/fig_cluster.png)

## 12. Filter, wrapper and embedded feature selection [P1 §7]

| Method | Rule | Selected on the full development set |
|---|---|---|
| Mutual information (filter) | Smallest top-k within 0.002 of the best inner-CV AUC | all 8 (k = 8) |
| Forward SFS (wrapper) | Add features while the gain is ≥ 0.002 | pregnancies, glucose, BMI, DPF |
| Backward SFS (wrapper) | Remove features while the loss is ≤ 0.002 | pregnancies, glucose, BMI, DPF |
| RFECV (wrapper) | Size with the best inner-CV AUC | 6 (drops skin thickness, insulin) |
| L1 (embedded) | C by inner-CV AUC (C = 1); non-zero weights | 6 (drops skin thickness, insulin) |
| L2 (embedded) | C by inner-CV AUC (C = 0.1); \|coef\| ≥ mean \|coef\| | pregnancies, glucose, BMI |
| Elastic net (l1_ratio 0.5) | C by inner-CV AUC (C = 0.46); non-zero weights | 6 (drops skin thickness, insulin) |

These methods select after imputation, so a dropped column still contributes through the imputer. They do not reduce the number of measurements a clinic has to take. The metaheuristic search in Section 13 drops columns before imputation, which does.

![Phase I selections](figures_phase1/fig_selection.png)

## 13. Metaheuristic feature selection against the exact optimum [P1 §8]

**Objective.** For a subset S of raw columns: mean 5-fold CV AUC of (drop the other columns → zeros to missing → scale → KNN impute → estimator) minus 0.002 × |S|.

**Algorithms.**
- **GA:** the original operators were kept: 2-way tournament selection, single-point crossover with probability 0.9, bit-flip mutation with rate 1/8, elitism.
- **Binary PSO:** Kennedy-Eberhart sigmoid transfer, constriction coefficients w = 0.729, c₁ = c₂ = 1.494, velocity clipped to |v| ≤ 4. Each bit is set to 1 with probability sigmoid(v).
- **Random search:** uniform random subsets.
- **Exhaustive search:** all 2⁸ − 1 = 255 subsets, which gives the exact optimum.

Every algorithm gets the same budget of 80 objective calls, and repeated subsets are cached. Ten seeds per algorithm.

| Objective | Algorithm | Hit exact optimum | Mean gap | Unique subsets (cost) | Unique evaluations to final best | Distinct final subsets |
|---|---|---|---|---|---|---|
| LR | **Binary PSO** | **10/10** | 0.0000 | 63.0 | 48.3 | 1 |
| LR | GA | 5/10 | 0.0009 | 44.3 | 21.6 | 5 |
| LR | Random search | 4/10 | 0.0007 | 69.8 | 34.7 | 5 |
| LR | Exhaustive | exact | 0 | 255 (13.5 s) | n/a | 1 |
| GB | Binary PSO | 6/10 | 0.0010 | 62.7 | 43.4 | 4 |
| GB | GA (original tree GA) | 4/10 | 0.0022 | 45.4 | 29.7 | 5 |
| GB | Random search | 2/10 | 0.0024 | 69.8 | 32.0 | 4 |
| GB | Exhaustive | exact | 0 | 255 (about 200 s on one core) | n/a | 1 |

Exact optima:
- **Logistic regression:** {pregnancies, glucose, BMI, DPF}, AUC 0.8456.
- **Gradient boosting:** {pregnancies, glucose, insulin, BMI, age}, AUC 0.833.

The top of the LR landscape is flat (10 subsets within 0.004). Insulin and skin thickness are not needed by the LR objective. This reverses the old finding that insulin was "selected by every method", which came from the leaked insulin values.

**Nested check.** Inside each outer fold (one seed, 80 calls), the GA reached the inner exhaustive optimum in 3 of 5 folds and PSO in 2 of 5. Every miss was within 0.003, and the outer AUC was unchanged within noise.

![The full subset landscape](figures_phase1/fig_landscape.png)

![Metaheuristics against the exact optimum](figures_phase1/fig_meta.png)

## 14. Prediction comparison on identical folds [P1 §9]

Reference classifier: logistic regression. Δ is the change relative to all 8 features; "folds better" counts the 5 outer folds.

| Family (best member) | Dimensions | CV AUC | Δ AUC | Folds better | CV accuracy |
|---|---|---|---|---|---|
| All 8 original features | 8 | 0.844 | 0 | n/a | 0.788 |
| Metaheuristic raw selection (binary PSO) | 4.2 | 0.846 | +0.002 | 4 | 0.792 |
| Embedded (L1) | 7.0 | 0.844 | +0.000 | 1 | 0.787 |
| Wrapper (forward SFS) | 4.0 | 0.844 | +0.000 | 3 | 0.793 |
| Linear (LDA, 1-D supervised) | 1 | 0.842 | −0.001 | 1 | 0.787 |
| Filter (MI) | 6.8 | 0.842 | −0.002 | 1 | 0.788 |
| Nonlinear (Isomap, 4 components) | 4 | 0.830 | −0.014 | 1 | 0.766 |

Other nonlinear representations: Kernel PCA-4 −0.018, LLE-4 −0.025, UMAP-4 −0.036, UMAP-2 −0.068, LLE-2 −0.077 (LLE is unstable across folds). Across all 7 classifiers the best nonlinear representation changes AUC by −0.026 to +0.001 relative to all 8 features, so the conclusion does not depend on the classifier. SNE, t-SNE and both MDS variants were left out of prediction because they cannot map new patients.

![Change in AUC by representation](figures_phase1/fig_forest.png)

![Representation by classifier](figures_phase1/fig_heat.png)

## 15. Nested tuning and the historical pipeline re-estimated [P1 §10]

| Pipeline (whole pipeline inside `GridSearchCV`, inner 5-fold) | CV AUC | CV accuracy | Train − CV AUC |
|---|---|---|---|
| Logistic regression (C tuned; chose 0.1–0.32) | 0.844 | 0.787 | 0.007 |
| SVM RBF (C, γ tuned) | 0.844 | 0.787 | 0.024 |
| Random forest (tuned) | 0.837 | 0.775 | 0.081 |
| Gradient boosting (old 108-point grid) | 0.834 | 0.770 | 0.088 |
| KNN (tuned) | 0.830 | 0.757 | 0.170 |
| **Old pipeline replica** (tree-GA subset searched again per fold + tuned GB) | **0.829** | **0.759** | 0.115 |

Re-estimated honestly, the old "87.8% / 0.942" pipeline scores 75.9% accuracy and 0.829 AUC.

## 16. Finalist, locked test and error analysis [P1 §11, §12]

**Leaderboard.** 181 pipelines were compared on identical folds. The top is binary-PSO-selected raw features with logistic regression (CV AUC 0.8458 ± 0.0153, accuracy 0.7915 ± 0.0186). Next are tuned LR (0.8444), LR on the tree-GA subset (0.8444) and tuned SVM (0.8440). 18 pipelines fall inside the one-standard-error band (SE 0.0068). Refitted on all 614 development patients, PSO chose pregnancies, glucose, BMI and DPF.

**Screening threshold.** Set from out-of-fold development predictions: 0.235 (out-of-fold recall 0.851, specificity 0.620).

| Locked test (154: 100 negative, 54 positive) | Threshold 0.5 | Threshold 0.235 |
|---|---|---|
| Confusion matrix (TN, FP, FN, TP) | 80, 20, 27, 27 | 63, 37, 6, 48 |
| Accuracy / error rate | 0.695 / 0.305 | 0.721 / 0.279 |
| Precision | 0.574 | 0.565 |
| Recall | 0.500 | 0.889 |
| Specificity | 0.800 | 0.630 |
| F1 | 0.535 | 0.691 |
| ROC-AUC (95% bootstrap CI) | 0.811 (0.736–0.871) | 0.811 |

![Phase I locked test](figures_phase1/fig_final.png)

**Errors.** False negatives at 0.5 have a median glucose of 123, against 164 for true positives; they are younger and leaner. The screening threshold recovers 21 of the 27 at the cost of 17 more false alarms. Of the 6 diabetic patients still missed, 4 lack insulin or skin-fold values, and their glucose is 78 to 129. False positives look diabetic (median glucose 153.5, BMI 37.5).

**Over- or underfitting.** Train AUC 0.850, out-of-fold 0.847, test 0.811. The learning curve levels off at a validation AUC of about 0.845, a high-bias regime limited by the information in the features. The flexible models overfit without gaining validation AUC.

**Why the test AUC is below CV.** A check run after the finalist was locked (it could not change the choice) refitted four other pipelines. All of them lose 0.016 to 0.038 AUC on this split; the finalist loses 0.035. The test split is harder than average, and the result lies within the bootstrap interval.

![CV against test, and published results](figures_phase1/fig_compare.png)

## 17. Related work and reconciliation with the old version [P1 §13, §14]

| Study | Data | Protocol | Reported | Limits on comparison |
|---|---|---|---|---|
| Smith et al. 1988 (ADAP) | 768 | 576 train / 192 test | Sensitivity = specificity = 0.76 at cutoff 0.448 | One split, no AUC |
| Zou et al. 2018 | 392 complete cases | 5-fold CV | RF + mRMR (glucose, insulin, age): accuracy 0.7721 | Drops incomplete patients; accuracy only |
| Chang et al. 2022 | 768, median-imputed | One 70/30 split | RF accuracy 79.57%, AUC 0.862 | Single split |
| Hasan et al. 2020 | Pima | K-fold CV + grid search | Weighted ensemble AUC 0.950 | Nesting unverified; outlier removal changes the patient set |
| **Phase I** | 768 verified | Locked test + nested 5-fold | CV AUC 0.846, accuracy 0.792; test AUC 0.811 | n/a |

Our corrected CV accuracy (0.79) lies within the 0.77–0.80 range of the verified single-classifier studies. The old 0.878 was 8 to 10 points above that range, which fits the leakage found in Section 6.

| Old claim | Status after the audit |
|---|---|
| Two public versions combined into one reliable table (1,144 rows) | Withdrawn: the same 768 patients, and one version leaks the label |
| Best model GB on {glucose, blood pressure, insulin, BMI, age}, accuracy 0.878, AUC 0.942 | Withdrawn: nested re-estimate is accuracy 0.759, AUC 0.829 |
| Threshold 0.35, recall 0.938 | Replaced: it was chosen on the test set; the new threshold is 0.235, chosen out-of-fold; test recall 0.889 |
| Gradient boosting and random forest lead every ranking | Reversed: logistic regression leads; tree ensembles overfit |
| Insulin and BMI selected by every method | Reversed for insulin; BMI and glucose remain in every good subset |
| Imputation outside CV; single split; no intervals | Fixed: in-fold pipelines, shared folds, nested CV, bootstrap intervals |

The original notebook and documentation are kept unchanged in `archive/` as evidence.

## 18. Phase I conclusions and what they meant for Phase II

- The headline 87.8% was leakage. Measured honestly, the old pipeline scores 75.9% and ours 79.2% cross-validated accuracy.
- Nonlinear reduction does not help on 8 weakly correlated features; LDA's single axis matches all eight.
- Binary PSO found the exact best subset in 10 of 10 seeds at about a quarter of the exhaustive cost, but with only 255 subsets exhaustive search is the right tool.
- With 8 features and 768 patients, every reasonable method landed within a few thousandths of AUC of the others. The data could not separate the methods, which is why Phase II adds a second cohort, more measurements and models whose hyperparameters matter.

---

# Part III. Phase II: the merged Pima + NHANES cohort

## 19. Why a second dataset, and why NHANES

Phase I showed that the Pima data is too small and too simple for methods to differ. For Phase II we needed a dataset that:

1. measures the same thing, so the two can be stacked;
2. describes the same kind of patient (women aged 21 or older);
3. adds measurements Pima lacks;
4. is public, documented and large enough to give a second population for external testing.

NHANES meets all four. It is a nationally representative U.S. survey with physical examinations and laboratory tests, and in the 2005–2006 and 2007–2008 cycles it gave a 2-hour oral glucose tolerance test (OGTT), the same glucose measurement as Pima. It also records waist circumference, systolic blood pressure, cholesterol, triglycerides, fasting insulin and family history, none of which Pima has.

## 20. Building and auditing the merged cohort [P2 §1]

### 20.1 Sources and files

| Source | Patients kept | Outcome | Files |
|---|---|---|---|
| Pima (OpenML 37, verified in Phase I) | 768 (268 positive) | published test result | `data/pima_indians_diabetes.csv` |
| NHANES 2005–2006 (CDC) | 688 (34 positive) | ADA rule | 12 `.xpt` files in `data/nhanes_2005_2006/` |
| NHANES 2007–2008 (CDC) | 916 (49 positive) | ADA rule | 12 `.xpt` files in `data/nhanes_2007_2008/` |

The NHANES files per cycle are DEMO (demographics), BMX (body measures), BPX (blood pressure), OGTT, GLU (fasting glucose and insulin), GHB (HbA1c), DIQ (diabetes questionnaire), MCQ (medical conditions), RHQ (reproductive health), TCHOL (total cholesterol), HDL and TRIGLY (triglycerides). They were downloaded on 2026-12-20 from the CDC public data site; their MD5 checksums are in `results/phase2/nhanes_file_md5.csv`. The notebook reruns `data/build_merged.py` from the raw files every time.

**Inclusion rule (mirrors Pima):** women, age 21 or older, not pregnant, with a 2-hour OGTT value.

**NHANES outcome (American Diabetes Association criteria available in the survey):** fasting plasma glucose ≥ 126 mg/dL, or HbA1c ≥ 6.5%, or told by a doctor that she has diabetes. These three variables define the label and are never model inputs. Using them would leak the answer, the same kind of mistake Phase I found in the old insulin column. The 2-hour OGTT value is kept as an input because it is the Pima glucose measurement and is not part of the NHANES label rule.

Under this rule 34 of 688 and 49 of 916 NHANES women are positive, 83 in total (5.2%). That is close to the 5.3% diabetes prevalence reported for U.S. women of reproductive age in NHANES 2011–2020.

### 20.2 Harmonisation: the 15 measurements

| Measurement | Pima column | NHANES code | Group |
|---|---|---|---|
| Pregnancies | preg | RHQ160 (RHQ131) | shared |
| 2-h OGTT glucose | plas | LBXGLT | shared |
| Diastolic BP | pres | mean of BPXDI1–4 | shared |
| Triceps skin fold | skin | BMXTRI | shared |
| BMI | mass | BMXBMI | shared |
| Age | age | RIDAGEYR | shared |
| 2-h insulin (`Insulin2h`) | insu | none | Pima only |
| Diabetes pedigree function | pedi | none | Pima only |
| Fasting insulin (`InsulinFasting`) | none | LBXIN | NHANES only |
| Waist circumference | none | BMXWAIST | NHANES only |
| Systolic BP | none | mean of BPXSY1–4 | NHANES only |
| Total cholesterol | none | LBXTC | NHANES only |
| HDL cholesterol | none | LBDHDD | NHANES only |
| Triglycerides | none | LBXTR | NHANES only |
| Family history of diabetes | none | MCQ300C | NHANES only |
| **Excluded (define the label)** | | LBXGLU, LBXGH, DIQ010 | |

A binary indicator `IsNHANES` (1 = NHANES) is added as the 16th input.

- **Insulin is two columns.** Pima measured insulin 2 hours after the glucose drink; NHANES measured it fasting. The medians differ by a factor of 14 (125 against 8.8 µU/mL), so a single column would have mixed two different tests.
- **Blood pressure.** NHANES diastolic pressure is the mean of up to four readings, with 0 treated as not obtainable.
- **Hidden zeros.** The five Pima variables that use 0 for missing were recoded to missing when the file was built.

### 20.3 Audit (all checks pass; asserted in the notebook)

- The Pima rows match the Phase I file (768 rows, 268 positive).
- No NHANES participant appears twice (checked on SEQN).
- Every NHANES row is a woman aged 21 or older with an OGTT value.
- No row shares all six shared values with another row, so there are no copies across sources.
- No label-defining variable is an input.

### 20.4 The two cohorts

| | Pima | NHANES |
|---|---|---|
| Patients (positive) | 768 (268) | 1,604 (83) |
| Prevalence | 34.9% | 5.2% |
| Median age, years | 29 | 47 |
| Median 2-h glucose, mg/dL | 117 | 112.5 |
| Median BMI, kg/m² | 32.3 | 27.7 |
| Median diastolic BP, mmHg | 72 | 68.7 |
| Median skin fold, mm | 29 | 24.2 |
| Missing: skin fold | 29.6% | 9.7% |
| Missing: own insulin column | 48.7% | 1.6% |
| Missing: diastolic BP | 4.6% | 2.2% |

![The two cohorts](../paper/phase2/figures/fig_cohorts.png)

### 20.5 Why it is a difficult, noisy dataset

| Property | Value |
|---|---|
| Class imbalance | 14.8% overall; 34.9% Pima, 5.2% NHANES |
| Structural missingness | 7 columns absent for every Pima patient, 2 for every NHANES patient |
| Hidden zeros (Pima) | insulin missing 48.7%, skin fold 29.6% |
| Cohort shift | measured 20 to 30 years apart; median age 29 against 47, BMI 32.3 against 27.7 |
| Source effect | `IsNHANES` alone separates the classes with AUC 0.758 |

A model can score well just by recognising the cohort, so we report the NHANES-only AUC next to every pooled AUC and test the source effect directly in Section 32.

![Study design](../paper/phase2/figures/fig_design.png)

## 21. Protocol and preprocessing [P2 §2]

1. **Locked test set.** 20% of patients (475) are split off, stratified jointly by source and outcome with seed 42, and held in a `TestVault` object that raises an error if it is opened twice.
2. **Shared outer folds.** The 1,897 development patients are split once into five stratified folds (source × outcome). Every model and tuner sees the same folds.
3. **In-fold preprocessing.** `StandardScaler` and `KNNImputer(k = 5)` are fitted on the training part of each fold only.
4. **Nested tuning.** Every hyperparameter search runs inside the outer training fold, scored by 3-fold inner cross-validated AUC (seed 7). The outer validation fold never influences a search.
5. **Metrics.** Mean outer 5-fold ROC-AUC is primary, with the NHANES-only AUC as tie-breaker. We also report mean 5-fold accuracy, error rate, precision, recall, specificity and F1.
6. **Finalist rule.** Highest CV AUC; models within 0.002 are ranked by NHANES-only AUC, then simplicity.
7. **Screening threshold.** The highest threshold whose out-of-fold recall on development data is at least 0.85.

**Imputing structurally missing columns.** KNN imputation fills a Pima patient's NHANES-only columns from the most similar patients on the shared measurements, who are NHANES patients, and the reverse for the Pima-only columns. These are estimates, and the `IsNHANES` input lets each model learn how much to trust them. Section 32 checks results on each cohort separately and on the six shared measurements alone, where nothing is structurally missing.

## 22. Exploratory analysis [P2 §2]

- BMI, waist and skin fold form one correlated block (r up to 0.92 for BMI and waist).
- Pima's 2-hour insulin correlates with glucose (0.70).
- On NHANES development patients alone, 2-hour glucose is by far the strongest single predictor (AUC 0.86), followed by age and waist (0.73 each), BMI and fasting insulin (0.69), and triglycerides and systolic pressure (0.66). HDL has an AUC of 0.45, meaning lower HDL goes with diabetes.

The notebook also shows every distribution before and after preprocessing.

![Correlation and univariate signal](../paper/phase2/figures/fig_corr.png)

## 23. Linear and nonlinear dimensionality reduction [P2 §3, §4]

**Linear.** PCA needs 8 of 16 components for 80% of the variance and 11 for 90%; the first two explain 25.9% and 17.1%. Truncated SVD matches PCA, and LDA gives one supervised direction.

**Nonlinear.** The eleven reducers embed the same stratified subsample of 1,000 development patients, so the O(n²) methods stay affordable. Our SNE, carried over from Phase I, passed its gradient check again (relative error 1.9 × 10⁻¹⁰).

| Method | T@5 | T@10 | T@30 | Diabetes 10-NN agreement | Source 10-NN agreement | Seconds |
|---|---|---|---|---|---|---|
| t-SNE | 0.981 | 0.966 | 0.936 | 0.854 | 0.995 | 1.2 |
| UMAP | 0.956 | 0.948 | 0.930 | 0.848 | 0.996 | 8.3 |
| SNE (ours) | 0.878 | 0.877 | 0.872 | 0.843 | 0.992 | 21.7 |
| Metric MDS | 0.847 | 0.853 | 0.861 | 0.795 | 0.795 | 1.3 |
| Non-metric MDS | 0.842 | 0.844 | 0.856 | 0.789 | 0.764 | 11.5 |
| Isomap | 0.837 | 0.837 | 0.845 | 0.830 | 0.994 | 0.2 |
| Truncated SVD | 0.828 | 0.830 | 0.834 | 0.791 | 0.750 | 0.0 |
| PCA | 0.825 | 0.829 | 0.834 | 0.792 | 0.753 | 0.0 |
| Kernel PCA | 0.803 | 0.802 | 0.804 | 0.794 | 0.813 | 0.0 |
| LLE | 0.680 | 0.683 | 0.688 | 0.814 | 0.977 | 0.2 |
| LDA (1-D) | 0.608 | 0.621 | 0.626 | 0.864 | 0.791 | 0.0 |
| 16-D input (reference) | | | | 0.856 | 0.991 | |

t-SNE and UMAP preserve local neighbourhoods best. They also keep the two cohorts apart almost perfectly: in t-SNE, UMAP, SNE and Isomap more than 99% of each patient's ten nearest neighbours come from the same source, the same as in the 16-D input. The linear maps, Kernel PCA and both MDS variants mix the cohorts more (0.75 to 0.81). The strongest structure in the merged data is the cohort, and diabetic patients concentrate in the Pima island. LDA, the one supervised map, has the highest diabetes agreement (0.864) and the lowest trustworthiness (0.621), since it keeps only the class direction.

![Phase II embeddings](../paper/phase2/figures/fig_embeddings.png)

![Phase II embedding quality](../paper/phase2/figures/fig_quality.png)

## 24. Clustering methods [P2 §5]

All clustering runs on the standardised, imputed development features without the outcome; the labels are used only for scoring.

**Settings.**
- **K-means:** k chosen by silhouette over 2 to 6.
- **Agglomerative:** Ward and average linkage.
- **Fuzzy c-means** (our implementation): fuzzifier m = 1.5.
- **SOM** (our implementation): a 10 × 10 grid trained for 15 epochs with a shrinking Gaussian neighbourhood; its units are then grouped by K-means.
- **DBSCAN:** settings chosen without labels: ε at the 30th to 90th percentile of the k-NN distance curve for min_samples in {5, 10, 20}, keeping the best silhouette among settings with at least two clusters and at most 25% noise.

| Method | Clusters | Noise | Silhouette | ARI vs diabetes | NMI vs diabetes | NMI vs source |
|---|---|---|---|---|---|---|
| K-means | 2 | 0 | 0.165 | 0.087 | 0.114 | 0.058 |
| Agglomerative (Ward) | 2 | 0 | 0.091 | −0.079 | 0.088 | 0.224 |
| Agglomerative (average) | 2 | 0 | 0.580 | −0.001 | 0.000 | 0.001 |
| Fuzzy c-means | 2 | 0 | 0.163 | 0.074 | 0.115 | 0.050 |
| SOM 10 × 10 | 2 | 0 | 0.161 | 0.124 | 0.115 | 0.069 |
| DBSCAN (min_samples 5, ε 2.45) | 2 | 234 | 0.248 | 0.075 | 0.013 | 0.028 |

**Findings.**
- The silhouette picks k = 2 (0.165 against 0.161 for k = 3).
- K-means, fuzzy c-means and the SOM agree on a split along the first principal axis that partly follows diabetes. The SOM, which first quantizes the data into 100 units, aligns best with diabetes (ARI 0.124). Its quantization error fell from 3.19 to 2.16 during training.
- Fuzzy c-means converged in 37 iterations with a partition coefficient of 0.629, between fully crisp (1) and fully fuzzy (0.5); many patients have memberships between 0.5 and 0.7.
- Ward linkage finds a different split that follows the source (NMI 0.224).
- Average linkage gets the highest silhouette (0.580) by isolating a handful of outliers, and its clusters carry no information about either label.
- DBSCAN labels 234 patients (12.3%) as noise.
- None of the methods recovers diabetes well, which is expected for a 15% minority class that is not a separate density mode.

![Phase II clustering](../paper/phase2/figures/fig_clusters.png)

## 25. Feature selection [P2 §6]

Feature selection uses logistic regression on the 15 measured features, with `IsNHANES` always kept. Filter (mutual information), wrapper (forward and backward sequential selection) and embedded (L1, L2, elastic net) selectors are refitted inside each outer fold.

| Method | Features kept (full development set) | Nested CV AUC |
|---|---|---|
| Forward SFS | 4: pregnancies, glucose, BMI, age | 0.9193 |
| Backward SFS | 4: the same | 0.9193 |
| L1 | 8 | 0.9182 |
| Elastic net | 12 | 0.9174 |
| L2 (\|w\| ≥ mean) | 5 | 0.9173 |
| Mutual information | 14 | 0.9165 |
| Exhaustive optimum of F | 3: pregnancies, glucose, waist | AUC 0.9202 (not nested) |
| All 15 measurements | 15 | 0.9179 |

**Exhaustive search.** 2¹⁵ − 1 = 32,767 subsets are few enough to evaluate in 75 seconds on 18 workers, so the exact optimum of F(S) = AUC(S) − 0.002 |S| is known. Subsets with 2-hour glucose reach AUC 0.90 to 0.92, and subsets without it stay below 0.89. The optimum is {pregnancies, glucose, waist} plus the source flag. Waist is an NHANES-only measurement, so the merge added a useful variable.

**Searchers against the optimum** (10 seeds each):
- With 100 evaluations no searcher found the optimum; the mean gaps were 0.0026 (GA), 0.0037 (binary PSO) and 0.0050 (random search).
- With 400 evaluations the GA hit the optimum in 5 of 10 seeds (mean gap 0.0007), binary PSO in 1 of 10 (0.0012) and random search in none (0.0039).
- Binary PSO evaluated more distinct subsets than the GA (387 against 266) and still ended farther from the optimum. In a space 128 times larger than Phase I's, the GA's elitism and crossover kept good building blocks better than the sigmoid-transfer binary PSO did.

All six selectors fall within 0.002 AUC of each other, so here selection mainly buys a shorter feature list.

![Phase II feature selection](../paper/phase2/figures/fig_selection.png)

## 26. The five neural and neuro-fuzzy models [P2 §7]

RBF network, LVQ1, Elman network and ANFIS are written from scratch in `phase2_models.py`, with a scikit-learn interface (`fit`, `predict_proba`), so they run inside the same pipelines and cross-validation as library models. The MLP wraps scikit-learn's `MLPClassifier`.

### 26.1 RBF network

K-means places K centres c_k. Each hidden unit computes φ_k(x) = exp(−‖x − c_k‖² / 2σ²), with σ = w · d̄_nn, where d̄_nn is the mean distance from each centre to its nearest other centre and w is a width factor. A logistic output layer with inverse regularization C is fitted on the hidden outputs. **Hyperparameters:** K, w, C. **Default:** 20 centres, width 1, C = 1.

### 26.2 LVQ1

Prototypes p_j with labels l_j start at per-class K-means centres. For each training sample (x, y) the nearest prototype j* moves by p_j* ← p_j* + s · α(t) · (x − p_j*), with s = +1 if its label matches y and −1 otherwise, and a linearly decaying rate α(t). For ROC analysis the score is μ = ½ (1 + (d₀ − d₁)/(d₀ + d₁)), where d_c is the distance to the nearest prototype of class c. **Hyperparameters:** prototypes per class, α(0), epochs. **Default:** 3 prototypes per class, rate 0.05, 30 epochs.

### 26.3 MLP (feedforward)

One ReLU hidden layer trained with Adam and early stopping on 10% of the training fold. **Hyperparameters:** width, L2 penalty, learning rate. **Default:** 16 units, learning rate 10⁻³.

### 26.4 Elman network (feedback MLP)

For a static input the hidden state is iterated T times: h₀ = 0, h_t = tanh(W x + U h_{t−1} + b), and the output is p = σ(vᵀ h_T + c). It is trained by back-propagation through time with full-batch Adam on binary cross-entropy plus an L2 penalty. With T = 1 it reduces to a one-hidden-layer MLP, so the feedback loop is the only difference between the two. **Hyperparameters:** width, T, learning rate, L2 penalty. **Default:** 16 units, T = 3, 300 epochs, L2 10⁻³.

### 26.5 ANFIS

A first-order Takagi-Sugeno fuzzy system with R rules. Rule r fires with strength w_r = Π_d exp(−(x_d − c_rd)² / 2s_rd²), normalised to w̄_r = w_r / Σ_q w_q, and the output is ŷ = Σ_r w̄_r (a_rᵀ x + b_r). Rule centres start at K-means centres (a scatter partition, which avoids the m¹⁶ rules a grid partition would need with 16 inputs). Each epoch solves the consequent parameters by ridge least squares with the premise fixed, then takes one Adam step on the premise parameters (c, s) for the squared error. This is Jang's hybrid learning rule. **Hyperparameters:** R, premise learning rate, ridge penalty. **Default:** 6 rules, 40 epochs.

### 26.6 Logistic regression

Scikit-learn's logistic regression with default regularization is the linear baseline.

### 26.7 Verification of the gradients

For the Elman network and ANFIS we compared the analytic gradients with central finite differences on random data. The relative errors were 7 × 10⁻¹⁰ (Elman input weights), 1 × 10⁻⁹ (Elman recurrent weights), 2 × 10⁻⁹ (ANFIS centres) and 1.4 × 10⁻⁹ (ANFIS widths).

## 27. The metaheuristic tuning framework [P2 §8]

This is the proposed model of the Phase II paper. Each classifier is wrapped in a tuner object (`MetaTuned`) that, given an outer training fold:

1. decodes candidate hyperparameter vectors from the unit cube into real settings;
2. scores each by inner 3-fold cross-validated AUC;
3. refits the best setting on the whole outer training fold.

The searcher is a parameter of the wrapper, so PSO, the GA, random search and the untuned default run with the same classifier code, objective, folds and budget. Any difference between them comes from the search itself.

### 27.1 Search spaces

Each space is mapped to the unit cube; integer parameters are rounded and scale parameters are searched on a log scale. Repeated points are cached, so revisiting a point gives a searcher no extra information.

| Model | Hyperparameters and ranges |
|---|---|
| RBF | centres 4–80; width 0.3–5 (log); C 10⁻³–10² (log) |
| LVQ1 | prototypes per class 1–15; rate 0.005–0.3 (log); epochs 5–40 |
| MLP | width 4–64; L2 10⁻⁵–1 (log); rate 10⁻⁴–10⁻¹ (log) |
| Elman | width 4–32; T 1–5; rate 10⁻³–0.05 (log); L2 10⁻⁵–0.1 (log) |
| ANFIS | rules 2–12; rate 10⁻³–0.1 (log); ridge 10⁻⁴–1 (log) |

### 27.2 The searchers (budget 64 evaluations each)

**PSO:** 8 particles for 8 iterations, constriction coefficients w = 0.729 and c₁ = c₂ = 1.494, velocity clipping at 0.3.

```
initialise 8 particles at random positions in [0,1]^d, velocities 0
evaluate each particle; personal best = own position; global best = best of all
repeat for 8 iterations:
    for each particle:
        v = w*v + c1*r1*(personal_best - x) + c2*r2*(global_best - x)
        clip v to [-0.3, 0.3];  x = clip(x + v, 0, 1)
        evaluate f(x); update personal and global best
return global best
```

**GA (real coded):** 8 individuals for 8 generations, binary tournament selection, BLX-0.3 crossover with probability 0.9, Gaussian mutation (σ = 0.15, rate 1/d) and one elite.

```
initialise 8 random individuals in [0,1]^d; evaluate
repeat for 8 generations:
    keep the best individual (elite)
    fill the rest: pick two parents by tournament,
        child = BLX-0.3 blend of the parents (probability 0.9),
        add Gaussian noise to each gene with probability 1/d, clip to [0,1]
    evaluate the new population
return the best individual found
```

**Random search:** 64 uniform points in the unit cube.

**Default:** each model's untuned settings (Section 26).

### 27.3 Search-quality study

The nested runs use one seed per fold, so their differences mix searcher quality with fold noise. To compare the searchers themselves we fixed one objective (the inner 3-fold AUC on the training part of outer fold 1) and ran PSO, GA and random search with seeds 0 to 9 at the same budget, for the RBF network and LVQ. Paired seeds were compared with Wilcoxon signed-rank tests.

## 28. Nested leaderboard and the effect of tuning [P2 §8.1]

AUC and accuracy are means ± SD over the shared outer folds; F1 and recall at threshold 0.5; "Train" is the mean training AUC; "Gap" = Train − CV AUC; "Search" is the mean search time per outer fold in seconds.

| Model | Tuning | CV AUC | NHANES AUC | Pima AUC | Accuracy | F1 | Recall | Train | Gap | Search (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | default | 0.918 ± 0.008 | 0.878 | 0.842 | 0.905 ± 0.012 | 0.624 | 0.536 | 0.924 | 0.007 | 0.0 |
| Elman | PSO | 0.918 ± 0.004 | 0.875 | 0.843 | 0.901 ± 0.011 | 0.607 | 0.521 | 0.923 | 0.005 | 93.6 |
| RBF network | GA | 0.918 ± 0.005 | 0.875 | 0.843 | 0.898 ± 0.011 | 0.603 | 0.529 | 0.924 | 0.006 | 14.6 |
| RBF network | PSO | 0.917 ± 0.005 | 0.871 | 0.839 | 0.897 ± 0.011 | 0.594 | 0.511 | 0.926 | 0.009 | 17.2 |
| RBF network | random | 0.916 ± 0.004 | 0.871 | 0.841 | 0.899 ± 0.008 | 0.603 | 0.521 | 0.923 | 0.007 | 14.3 |
| MLP | PSO | 0.914 ± 0.008 | 0.860 | 0.846 | 0.901 ± 0.009 | 0.633 | 0.575 | 0.930 | 0.016 | 16.4 |
| ANFIS | PSO | 0.904 ± 0.013 | 0.833 | 0.842 | 0.897 ± 0.011 | 0.599 | 0.525 | 0.931 | 0.028 | 24.6 |
| LVQ1 | PSO | 0.904 ± 0.017 | 0.869 | 0.813 | 0.886 ± 0.019 | 0.638 | 0.679 | 0.909 | 0.005 | 93.5 |
| RBF network | default | 0.900 ± 0.006 | 0.864 | 0.798 | 0.879 ± 0.008 | 0.470 | 0.364 | 0.902 | 0.003 | 0.2 |
| LVQ1 | default | 0.900 ± 0.022 | 0.850 | 0.812 | 0.885 ± 0.016 | 0.633 | 0.671 | 0.909 | 0.010 | 0.7 |
| LVQ1 | GA | 0.894 ± 0.022 | 0.841 | 0.805 | 0.878 ± 0.022 | 0.629 | 0.696 | 0.910 | 0.017 | 71.1 |
| LVQ1 | random | 0.893 ± 0.024 | 0.844 | 0.804 | 0.882 ± 0.018 | 0.634 | 0.689 | 0.909 | 0.017 | 82.7 |
| Elman | default | 0.867 ± 0.017 | 0.862 | 0.739 | 0.857 ± 0.016 | 0.532 | 0.554 | 0.994 | 0.128 | 0.9 |
| ANFIS | default | 0.860 ± 0.027 | 0.790 | 0.773 | 0.876 ± 0.018 | 0.553 | 0.521 | 0.965 | 0.105 | 0.4 |
| MLP | default | 0.849 ± 0.035 | 0.772 | 0.806 | 0.860 ± 0.015 | 0.235 | 0.146 | 0.849 | 0.000 | 0.2 |

**How to read it.** Tuning helps a model in proportion to how badly its default fits this data.

- **Overfitting defaults.** The default Elman network reaches a training AUC of 0.994 and a CV AUC of 0.867, a gap of 0.128. Default ANFIS behaves the same way (0.965 against 0.860). PSO closed both gaps, to 0.005 and 0.028, and raised CV AUC by 0.051 and 0.044. For the Elman network it chose an L2 penalty 18 to 100 times larger than the default in every fold; for ANFIS it chose the smallest premise learning rate in the range and, in four of five folds, two to five rules instead of six.
- **Underfitting default.** The default MLP with early stopping stops so early that it predicts almost everyone as negative: recall 0.146 and F1 0.235 at threshold 0.5, with training and CV AUC both at 0.849. PSO fixed it by choosing learning rates of 0.009 to 0.1 instead of 0.001, which raised CV AUC by 0.065 to 0.914.
- **Well-specified defaults.** The RBF network gains 0.017 from any of the three searchers. PSO widened the kernels (width factor 2.1 to 3.7 against 1.0), moved the output penalty to its upper bound (C = 100) in every fold, and used 20 to 80 centres. The default LVQ is already close to its best: PSO adds 0.004, while GA and random search lose 0.006 and 0.007 on the outer folds although they score higher on their inner folds, a case of selection noise that a non-nested design would have hidden.
- **Against the linear baseline.** Logistic regression ties the best tuned networks: the top three entries lie within 0.0003 AUC. By the pre-set tie rule (NHANES-only AUC, then simplicity) logistic regression is the finalist. F1 at threshold 0.5 is low for all models (0.47 to 0.64) because the overall prevalence is 15%; Section 30 reports the screening threshold.

![Leaderboard and fit diagnosis](../paper/phase2/figures/fig_leaderboard.png)

![What tuning buys against search time](../paper/phase2/figures/fig_cost.png)

### 28.1 What the searchers chose (outer folds 1 to 5)

| Model, searcher | Parameter | Folds 1–5 |
|---|---|---|
| RBF, PSO | centres | 80, 20, 68, 43, 80 |
| | width factor | 3.75, 2.54, 2.10, 3.37, 2.58 |
| | C | 100 in all folds |
| LVQ1, PSO | prototypes per class | 3, 2, 2, 2, 3 |
| | learning rate | 0.048, 0.005, 0.007, 0.006, 0.106 |
| LVQ1, GA | prototypes per class | 3, 4, 2, 2, 2 |
| LVQ1, random | prototypes per class | 3, 4, 2, 2, 2 |
| Elman, PSO | hidden units, T | (19,3), (24,5), (11,3), (20,3), (23,4) |
| | L2 penalty | 0.018, 0.100, 0.050, 0.053, 0.041 |
| MLP, PSO | learning rate | 0.100, 0.018, 0.016, 0.009, 0.062 |
| ANFIS, PSO | rules | 5, 3, 2, 2, 12 |

For the RBF network the number of centres ranged from 20 to 80 with similar outer AUC, so the objective is flat along that axis. For LVQ all three searchers agreed on two or three prototypes per class, the default's value, and differed mainly in the learning rate, which explains why tuning could not improve on the default.

![Hyperparameters chosen by PSO](../paper/phase2/figures/fig_params.png)

## 29. Which searcher is better? [P2 §8.2]

All three searchers reach most of their final value within 15 to 20 evaluations inside the outer folds.

| Model | Searcher | Mean best inner AUC | SD | Min | Max |
|---|---|---|---|---|---|
| RBF | PSO | 0.9162 | 0.0004 | 0.9154 | 0.9167 |
| RBF | GA | 0.9149 | 0.0013 | 0.9123 | 0.9166 |
| RBF | random | 0.9141 | 0.0010 | 0.9123 | 0.9154 |
| LVQ1 | PSO | 0.9020 | 0.0027 | 0.8964 | 0.9049 |
| LVQ1 | GA | 0.9021 | 0.0029 | 0.8963 | 0.9048 |
| LVQ1 | random | 0.9025 | 0.0012 | 0.9005 | 0.9049 |

- **RBF:** PSO found better settings than the GA (mean difference 0.0013, Wilcoxon p = 0.010) and random search (0.0022, p = 0.002), and was the most consistent (SD 0.0004).
- **LVQ:** the three searchers were indistinguishable (p = 0.65 and 0.85); random search even had the highest mean and the smallest spread.
- The significant differences are 0.001 to 0.002 AUC, smaller than the fold-to-fold SD of any model in the leaderboard.

**Why PSO won for RBF but the GA won for feature subsets.** In the continuous RBF space the objective is smooth and flat near the optimum, which suits PSO's velocity updates and convergence to the swarm's best region. In the 15-bit subset space, binary PSO's sigmoid transfer resamples every bit at each step, so it keeps exploring; the GA's elitism and crossover kept the glucose-containing building blocks, which is what the two-band structure of the subset landscape rewards.

![Searcher convergence and seed study](../paper/phase2/figures/fig_search.png)

## 30. Finalist and locked test results [P2 §9, §10]

The test vault was opened once, after the finalist (logistic regression) and its screening threshold (0.198; out-of-fold recall 0.850, specificity 0.856) had been fixed.

| Metric | Development out-of-fold @0.5 | Test @0.5 | Test @0.198 |
|---|---|---|---|
| Accuracy | 0.905 | 0.895 | 0.855 |
| Error rate | 0.095 | 0.105 | 0.145 |
| Precision | 0.746 | 0.706 | 0.509 |
| Recall (sensitivity) | 0.536 | 0.507 | 0.775 |
| Specificity | 0.969 | 0.963 | 0.869 |
| F1 | 0.624 | 0.590 | 0.615 |
| ROC-AUC | 0.917 | 0.910 | 0.910 |
| TN / FP / FN / TP | 1566 / 51 / 130 / 150 | 389 / 15 / 35 / 36 | 351 / 53 / 16 / 55 |

Test AUC was 0.910 (bootstrap 95% CI 0.874–0.943), 0.008 below the CV estimate. At the screening threshold the model found 55 of the 71 diabetic patients.

![Locked test set](../paper/phase2/figures/fig_test.png)

### 30.1 Every model on the test set (comparison only)

To check that the choice did not depend on luck, every other leaderboard entry was also refitted on all development data and scored on the same test patients. This cannot change the finalist.

| Model | Tuning | Accuracy | Recall | F1 | AUC | NHANES AUC |
|---|---|---|---|---|---|---|
| LR | default | 0.895 | 0.507 | 0.590 | 0.910 | 0.885 |
| Elman | PSO | 0.897 | 0.521 | 0.602 | 0.911 | 0.874 |
| RBF | GA | 0.897 | 0.507 | 0.595 | 0.912 | 0.898 |
| RBF | PSO | 0.897 | 0.493 | 0.588 | 0.913 | 0.890 |
| RBF | random | 0.891 | 0.465 | 0.559 | 0.912 | 0.891 |
| MLP | PSO | 0.897 | 0.394 | 0.533 | 0.885 | 0.837 |
| ANFIS | PSO | 0.897 | 0.507 | 0.595 | 0.889 | 0.843 |
| LVQ1 | PSO | 0.880 | 0.662 | 0.623 | 0.903 | 0.895 |
| RBF | default | 0.884 | 0.366 | 0.486 | 0.895 | 0.882 |
| LVQ1 | default | 0.882 | 0.620 | 0.611 | 0.905 | 0.902 |
| LVQ1 | GA | 0.880 | 0.634 | 0.612 | 0.902 | 0.894 |
| LVQ1 | random | 0.878 | 0.634 | 0.608 | 0.902 | 0.895 |
| Elman | default | 0.870 | 0.507 | 0.537 | 0.875 | 0.874 |
| ANFIS | default | 0.882 | 0.493 | 0.556 | 0.865 | 0.715 |
| MLP | default | 0.832 | 0.070 | 0.111 | 0.743 | 0.764 |

The ranking held: the tuned RBF networks (0.912 to 0.913), the tuned Elman network (0.911) and logistic regression (0.910) are within 0.003 of each other, and all defaults stay below them. The CV estimate was within 0.015 of the test AUC for every entry except the two MLPs: the PSO-tuned MLP lost 0.029 and the default MLP 0.107, which shows how unstable an underfitted network is.

![CV against test, and per-cohort AUC](../paper/phase2/figures/fig_test_bars.png)

### 30.2 Errors by cohort

| Cohort | Threshold | TP | FN | FP | TN | Sensitivity | Specificity | Precision |
|---|---|---|---|---|---|---|---|---|
| NHANES | 0.5 | 8 | 9 | 2 | 302 | 0.471 | 0.993 | 0.800 |
| NHANES | 0.198 | 10 | 7 | 8 | 296 | 0.588 | 0.974 | 0.556 |
| Pima | 0.5 | 28 | 26 | 13 | 87 | 0.519 | 0.870 | 0.683 |
| Pima | 0.198 | 45 | 9 | 45 | 55 | 0.833 | 0.550 | 0.500 |

One threshold serves two populations with very different prevalence. In the 321 NHANES test patients (17 diabetic) the model is conservative. In the 154 Pima test patients (54 diabetic) the screening threshold finds 45 of 54 cases but flags 45 of 100 non-diabetic women. The threshold was chosen for 85% recall on the pooled data, and since most positives are Pima patients it mainly moves the Pima decisions. This is why test recall (0.775) fell below the 0.85 target. A deployed tool would need a threshold per population, chosen on that population's own data.

## 31. Over- and underfitting

Three diagnostics agree:
1. **Train-CV gap.** The default Elman network and default ANFIS are overfitted, and the default MLP is underfitted; after tuning every gap is below 0.03.
2. **CV-test difference.** Small for every model except the two MLPs.
3. **Learning curve of the finalist.** Validation AUC rises from 0.904 with 227 training patients to 0.918 with 1,517 and is still rising slowly, while the training AUC settles near 0.925. More patients would help a little, and the model is not overfitted.

## 32. Transfer between cohorts [P2 §11]

**Per-source AUC.** Pooled AUC overstates what the models do within a cohort. The finalist's test AUC is 0.910 pooled, 0.885 within NHANES and 0.797 within Pima. The Pima figure is close to the Phase I test AUC of 0.811 on Pima alone, so the merge did not make Pima itself easier. Within NHANES the default LVQ has the highest test AUC (0.902), which the pooled ranking hides.

**Source-flag ablation.** Without `IsNHANES`, logistic regression drops from 0.918 to 0.857 pooled and from 0.878 to 0.824 within NHANES. The flag captures the prevalence difference and lets the model adjust for the imputed columns of the other cohort.

**External validation on the six shared measurements** (train on all of one cohort, test on all of the other; nothing is structurally missing):

| Model | Train → test | Internal CV | External | Drop |
|---|---|---|---|---|
| LR | Pima → NHANES | 0.835 | 0.877 | −0.042 |
| LR | NHANES → Pima | 0.874 | 0.819 | 0.056 |
| RBF | Pima → NHANES | 0.824 | 0.696 | 0.128 |
| RBF | NHANES → Pima | 0.871 | 0.745 | 0.126 |
| LVQ1 | Pima → NHANES | 0.818 | 0.846 | −0.028 |
| LVQ1 | NHANES → Pima | 0.867 | 0.716 | 0.150 |
| MLP | Pima → NHANES | 0.767 | 0.854 | −0.088 |
| MLP | NHANES → Pima | 0.726 | 0.598 | 0.128 |
| ANFIS | Pima → NHANES | 0.779 | 0.790 | −0.012 |
| ANFIS | NHANES → Pima | 0.787 | 0.584 | 0.203 |

Logistic regression transfers best in both directions. Most models score higher on NHANES than in their own Pima cross-validation, because NHANES has many clear-cut negatives; the RBF network is the exception. From NHANES to Pima every flexible model drops sharply, by 0.126 to 0.203 AUC. A model fitted to one population's decision boundary does not carry it to another, and linear models carry it best.

![Transfer, ablation and learning curve](../paper/phase2/figures/fig_transfer.png)

## 33. Comparison with published work and our contributions [P2 §12]

| Study | Data and protocol | Reported |
|---|---|---|
| Smith 1988 | Pima, one split | sensitivity = specificity = 0.76 |
| Zou 2018 | Pima, 392 complete cases | RF accuracy 0.772 |
| Chang 2022 | Pima, one 70/30 split | RF accuracy 79.6%, AUC 0.862 |
| Cheruku & Edla 2018 | Pima | PSO-clustered RBF + PNN, then SVM; compared with other papers' numbers |
| Leema et al. 2018 | Pima and four other UCI sets | quantum-behaved PSO trains the RBF output weights |
| Permana et al. 2018 | diabetes data | GA-refined LVQ: sensitivity up, specificity down |
| Yu 2010 | NHANES 1999–2004 | SVM AUC 0.835 |
| Dinh 2019 | NHANES, all variables | XGBoost AUC 0.862 without lab data, 0.957 with lab data |
| Abid 2026 | CDC indicators survey, 253,680 records | PSO balancing + GA tuning, AUC about 0.95 |
| Phase I | Pima, locked test | LR test AUC 0.811 |
| **Phase II** | Pima + NHANES, locked test | LR test AUC 0.910; NHANES 0.885; Pima 0.797 |

The rows use different patients and protocols, so the table shows the range of reported values and cannot rank the methods. Our Pima-only AUC (0.797; 0.811 in Phase I) is lower than many published Pima accuracies, which mostly come from single splits or non-nested tuning. Our NHANES-only AUC of 0.885 without HbA1c or fasting glucose is above the SVM of Yu et al. (0.835) and close to the no-laboratory XGBoost of Dinh et al. (0.862), although those studies included men, other survey years and no OGTT.

**Our contributions:**
1. A merged two-cohort benchmark built from the raw CDC files, with insulin kept as two columns, label-defining laboratory values excluded and duplicates checked.
2. Each model run untuned and tuned by PSO, GA and random search with identical objective, folds and budget, so the metaheuristic's effect is measured directly.
3. RBF, LVQ1, Elman and ANFIS written from scratch with verified gradients.
4. A 10-seed searcher study with Wilcoxon tests that separates searcher quality from fold noise.
5. Cross-cohort external validation, which a single-cohort study cannot provide.
6. Clustering, reduction and feature selection checked against an exhaustive search over all 32,767 subsets.

## 34. Discussion

**What metaheuristic tuning buys.** On this data, tuning paid off mainly by repairing poor defaults: an Elman network and an ANFIS that memorized the training folds, and an MLP that stopped training too early. Those repairs were worth 0.044 to 0.065 AUC and did not grow with search time. Once a model was reasonably specified, the choice of searcher mattered little. A study that reports a large gain from a metaheuristic without an untuned control and a random-search control cannot tell these two effects apart.

**Why a linear model ties the networks.** 2-hour glucose alone has an AUC of 0.86, and the remaining signal is spread over a few roughly monotone risk factors (age, waist, BMI). Three measurements and the source flag reach 0.920 in the exhaustive search. A network has little nonlinear structure to exploit, and its extra capacity mostly fits cohort-specific detail that does not transfer, as the external validation shows. This agrees with a systematic review of 71 clinical prediction studies that found no performance benefit of machine learning over logistic regression.

**Clinical reading.** At the screening threshold the model finds 77.5% of diabetic patients while flagging 13.1% of non-diabetic ones. In a population with 15% prevalence about half of the flagged patients would be diabetic (precision 0.509). The inputs are cheap except the 2-hour OGTT, which is also the strongest predictor. The model ranks who most needs confirmatory testing; it does not replace the laboratory criteria that define diabetes.

## 35. Limitations

- The two cohorts use different outcome definitions (a published test result for Pima, ADA laboratory criteria for NHANES), so part of the source effect may be a labelling difference.
- The NHANES sample is unweighted and restricted to women with an OGTT, so it is not nationally representative.
- KNN imputation fills structurally missing columns with estimates from the other cohort; the shared-feature external validation avoids this but uses only six inputs.
- The search budget of 64 evaluations is modest, and larger budgets might widen the gap between searchers.
- The test set has 71 positives, which the bootstrap interval reflects. Phase I's test set had 54.

## 36. Conclusions and future work

Across both phases the same lesson holds: the evaluation protocol decides how much a result can be trusted. Phase I showed that a leaking pipeline can add about 12 accuracy points. Phase II showed that, under a fair protocol, metaheuristic tuning helps when a model's defaults are poor, that PSO's advantage over a GA or random search is real but small, and that plain logistic regression matches tuned neural and neuro-fuzzy models on this data and transfers best to a new population. For metaheuristic tuning studies on clinical tabular data we recommend three controls: the untuned model, random search at equal budget, and a second cohort.

**Future work:**
- A later NHANES cycle (2009 onward) as a time-separated external test, with survey weights for nationally representative estimates.
- Applying the same ADA outcome rule to any cohort with laboratory data, to remove the labelling difference.
- Bayesian optimization as a further search baseline.
- Generalized LVQ with relevance learning, so prototype tuning and feature weighting happen together.
- Extending the transfer analysis to more populations.

---

# Part IV. Code reference

## 37. `phase2_models.py`

All estimators follow the scikit-learn interface (`fit`, `predict`, `predict_proba`, `get_params`), so they work inside `Pipeline`, `cross_val_score` and the nested loops.

| Name | Type | What it does |
|---|---|---|
| `FuzzyCMeans` | clustering | Fuzzy c-means with fuzzifier m; returns memberships `u`, centres and the partition coefficient |
| `SOM` | clustering | 2-D self-organizing map with a shrinking Gaussian neighbourhood; returns best-matching units and quantization error |
| `RBFNetwork` | classifier | K-means centres, Gaussian hidden layer with width factor, logistic output (Section 26.1) |
| `LVQ1` | classifier | Kohonen LVQ1 with per-class K-means initialisation and a distance-ratio score (Section 26.2) |
| `ANFIS` | classifier | First-order Sugeno system, K-means rule centres, hybrid ridge least squares + Adam learning (Section 26.5) |
| `ElmanNet` | classifier | Static-input Elman network trained by back-propagation through time with Adam (Section 26.4) |
| `MLPNet` | classifier | Wrapper around scikit-learn's MLP with early stopping, so it shares the tuning interface |
| `Space` | utility | Describes a search space and decodes unit-cube vectors (integer rounding, log scales) |
| `pso_search` | searcher | PSO with constriction coefficients and velocity clipping (Section 27.2) |
| `ga_search` | searcher | Real-coded GA: tournament, BLX-α crossover, Gaussian mutation, elitism |
| `random_search` | searcher | Uniform random points |
| `inner_auc` | utility | Inner cross-validated AUC of an estimator with given parameters, the shared objective |
| `MetaTuned` | wrapper | Runs a chosen searcher on the outer training fold and refits the best setting (Section 27) |

## 38. `data/build_merged.py`

1. Reads the Pima CSV and recodes the five hidden-zero columns to missing.
2. Reads the 12 NHANES `.xpt` files of each cycle and joins them on `SEQN`.
3. Keeps women aged 21 or older, not pregnant, with a 2-hour OGTT value.
4. Builds the ADA outcome from fasting glucose, HbA1c and the diagnosis question, then drops those three variables.
5. Averages the blood-pressure readings, renames columns to the shared schema and splits insulin into `Insulin2h` and `InsulinFasting`.
6. Stacks NHANES under Pima with `Source` and `Cycle` columns, writes `data/merged_pima_nhanes.csv` and prints an audit (duplicate participants, counts per cohort). The notebook adds the `IsNHANES` flag when it loads the file.

## 39. Notebook section maps

**`phase1.ipynb`**

| Section | Content |
|---|---|
| 0 | Problem introduction and pre-specified protocol |
| 1 | Data provenance, schema and version audit (1.1 provenance; 1.2 same patients and leak; 1.3 class balance and missingness) |
| 2 | Locked split, shared folds and in-fold preprocessing; data analysis before and after preprocessing |
| 3 | Seven classifiers on all 8 features |
| 4 | Linear reduction: PCA, LDA, SVD |
| 5 | Nonlinear reduction (5.1 SNE verification; 5.2 eleven methods) |
| 6 | Clustering without labels |
| 7 | Filter, wrapper and embedded selection |
| 8 | GA vs binary PSO vs random search against the exact optimum (8.1 LR; 8.2 GB) |
| 9 | Prediction comparison on identical folds |
| 10 | Nested hyperparameter tuning |
| 11 | Leaderboard, finalist and screening threshold |
| 12 | Final evaluation (12.1 errors; 12.2 post-hoc diagnostic; 12.3 over/underfitting; 12.4 interpretation) |
| 13 | Comparison with related work |
| 14 | Reconciliation with the old notebook |
| 15 | Rubric checklist |

**`phase2.ipynb`**

| Section | Content |
|---|---|
| 0 | Problem introduction and protocol |
| 1 | Building and auditing the merged cohort (1.1 sources; 1.2 class balance, missingness, source effect) |
| 2 | Locked split, shared folds, in-fold preprocessing, before/after plots |
| 3 | Linear reduction: PCA, LDA, SVD |
| 4 | Nonlinear reduction (4.1 SNE re-verified; 4.2 eleven reducers) |
| 5 | Clustering: agglomerative, K-means, fuzzy c-means, SOM, DBSCAN |
| 6 | Feature selection, exhaustive search, GA/BPSO/random |
| 7 | Neural and neuro-fuzzy models, gradient checks |
| 8 | Metaheuristic tuning (8.1 nested comparison; 8.2 ten-seed study) |
| 9 | Finalist and screening threshold |
| 10 | Final evaluation on the locked test set |
| 11 | Transfer between populations |
| 12 | Comparison with related work |
| 13 | Rubric checklist |

**Suggested cells to show in the discussion:** Phase II §1 (the merge and audit), §2 (the locked split), §7 (the from-scratch models and gradient checks), §8 (the tuning results) and §10 (the test set opened once).

## 40. Result tables and figure scripts

**Phase I (`results/`):** `leaderboard.csv`, `representation_x_classifier_cv.csv`, `representation_x_classifier_folds.csv`, `per_classifier_summary.csv`, `metaheuristics_lr_seeds.csv`, `metaheuristics_gb_seeds.csv`, `embedding_quality.csv`, `final_test_metrics.csv`, `posthoc_test_diagnostic.csv`, `reference_lr_comparison.csv`, `reconciliation.csv`.

**Phase II (`results/phase2/`):** `leaderboard.csv`, `model_tuning_folds.csv`, `tuning_seeds.csv`, `test_all_models.csv`, `final_test_metrics.csv`, `cross_source.csv`, `embedding_quality.csv`, `clustering.csv`, `feature_selection.csv`, `exhaustive_subsets.csv`, `feature_subset_metaheuristics.csv`, `nhanes_file_md5.csv`, and `fig_data.pkl` (arrays used by the figures).

**Figure scripts:** `paper/make_figures.py` (Phase I) and `paper/phase2/make_figures_phase2.py` (Phase II). Both read only the saved results, so every number in a figure is the notebook's number.

---

# Part V. Deliverables and rubric checklists

## 41. Deliverables

| Deliverable | File |
|---|---|
| Phase I notebook | `phase1.ipynb` |
| Phase II notebook | `phase2.ipynb` |
| Model code | `phase2_models.py`, `data/build_merged.py` |
| Phase I IEEE paper | `paper/PimaLens_IEEE_Paper.pdf` (source `paper/pimalens_ieee.tex`) |
| Phase II IEEE paper | `paper/phase2/pimalens2_ieee.tex` (compiled on Overleaf) |
| Full documentation | this file (`docs/Diabetes_Screening_Full_Project_Documentation.pdf`) |
| Per-phase documentation | `docs/PimaLens_Phase1_Technical_Documentation.pdf`, `docs/PimaLens_Phase2_Technical_Documentation.pdf`, `docs/PimaLens_Phase1_Report.pdf` |
| Slides | `presentation/PimaLens_Phase2_Slides.pdf` |
| Video script | `presentation/video_script.md` |

## 42. Phase I cover-sheet checklist

| Item | Where |
|---|---|
| Problem introduction | Section 2; P1 §0 |
| Dataset description and difficulty | Section 6; P1 §1 |
| Preprocessing and data analysis | Sections 6.4, 7; P1 §2 |
| Visualization before and after reduction and clustering | Sections 10, 11; P1 §5, §6 |
| Linear reduction (PCA, LDA, SVD) | Section 9; P1 §4 |
| Nonlinear reduction (Kernel PCA, SNE, t-SNE, UMAP, MDS, Isomap, LLE) | Section 10; P1 §5 |
| Clustering | Section 11; P1 §6 |
| Filter, wrapper, embedded selection | Section 12; P1 §7 |
| GA and other metaheuristics | Section 13; P1 §8 |
| Models, K-fold CV, confusion matrices, metrics, over/underfitting | Sections 8, 14–16; P1 §3, §9–§12 |
| Comparison with other studies | Section 17; P1 §13 |

## 43. Phase II cover-sheet checklist

| Item | Where |
|---|---|
| Problem introduction | Sections 2, 19; P2 §0 |
| Difficult dataset with noise | Section 20.5; P2 §1 |
| Visualization before and after reduction and clustering; preprocessing | Sections 21–24; P2 §2–§5 |
| Hierarchical agglomerative, K-means, fuzzy c-means, SOM, DBSCAN | Section 24; P2 §5 |
| PCA, LDA, SVD | Section 23; P2 §3 |
| Kernel PCA, SNE, t-SNE, UMAP, MDS, Isomap, LLE | Section 23; P2 §4 |
| Filter, wrapper, embedded, GA and other metaheuristics | Section 25; P2 §6 |
| MLP feedforward and feedback (Elman) vs RBF; RBF tuned by metaheuristics; LVQ; ANFIS | Sections 26–29; P2 §7–§8 |
| 80/20 split, K-fold accuracy, confusion matrices, all metrics, over/underfitting | Sections 21, 28, 30, 31; P2 §8–§10 |
| Comparisons with other studies | Section 33; P2 §12 |
| Research paper (IEEE, 15+ pages) | `paper/phase2/pimalens2_ieee.tex` |
| 5–10 minute video | recorded from `presentation/video_script.md` |

---

# Appendices

## A. Glossary of methods and metrics

| Term | Meaning |
|---|---|
| ROC-AUC | Probability that the model ranks a random diabetic patient above a random non-diabetic one; 0.5 is chance, 1.0 is perfect |
| Accuracy / error rate | Share of correct / wrong predictions at a threshold |
| Precision | Of the patients flagged, the share who are diabetic |
| Recall (sensitivity) | Of the diabetic patients, the share flagged |
| Specificity | Of the non-diabetic patients, the share not flagged |
| F1 | Harmonic mean of precision and recall |
| Screening threshold | Probability cutoff chosen in advance for high recall (≥ 0.85 out-of-fold) |
| Nested cross-validation | Tuning runs on inner folds inside each outer training fold, so the outer score is not biased by the tuning |
| Locked test set | Patients set aside before any analysis and scored once at the end |
| Data leakage | Information about the label reaching the model through the inputs or the split |
| Trustworthiness T@k | How well an embedding keeps each point's k nearest neighbours from the original space |
| Silhouette | How well each point fits its own cluster compared with the nearest other cluster (−1 to 1) |
| ARI / NMI | Agreement between a clustering and a known labelling, adjusted for chance / based on shared information |
| Partition coefficient | Average squared fuzzy membership; 1 for crisp clusters, 1/c for fully fuzzy |
| PSO | Particle swarm optimization: candidate solutions move through the space pulled toward their own and the swarm's best points |
| GA | Genetic algorithm: a population evolves by selection, crossover and mutation |
| BLX-α | Blend crossover: a child gene is drawn from an interval around the two parent genes, extended by α |
| Wilcoxon signed-rank test | Non-parametric test for paired differences, here between searchers on the same seeds |
| Bootstrap CI | Confidence interval from resampling the test patients with replacement |
| OGTT | Oral glucose tolerance test; glucose measured 2 hours after a glucose drink |
| ADA criteria | American Diabetes Association diagnostic thresholds (fasting glucose ≥ 126 mg/dL, HbA1c ≥ 6.5%) |

## B. References

1. J. W. Smith et al., "Using the ADAP learning algorithm to forecast the onset of diabetes mellitus," Proc. SCAMC, 1988, pp. 261–265.
2. V. Sigillito, Pima Indians Diabetes Database, UCI Machine Learning Repository, 1990; OpenML dataset 37.
3. Centers for Disease Control and Prevention, National Health and Nutrition Examination Survey 2005–2006 and 2007–2008 data files.
4. American Diabetes Association, "Classification and diagnosis of diabetes: Standards of Medical Care in Diabetes," Diabetes Care, 2021.
5. Q. Zou et al., "Predicting diabetes mellitus with machine learning techniques," Front. Genet., vol. 9, 515, 2018.
6. V. Chang et al., "Pima Indians diabetes mellitus classification based on machine learning algorithms," Neural Comput. Appl., 2022.
7. M. K. Hasan et al., "Diabetes prediction using ensembling of different machine learning classifiers," IEEE Access, vol. 8, pp. 76516–76531, 2020.
8. W. Yu et al., "Application of support vector machine modeling for prediction of common diseases: the case of diabetes and pre-diabetes," BMC Med. Inform. Decis. Mak., 2010.
9. A. Dinh et al., "A data-driven approach to predicting diabetes and cardiovascular disease with machine learning," BMC Med. Inform. Decis. Mak., 2019.
10. R. Cheruku and D. R. Edla, "Selector: PSO as model selector for dual-stage diabetes network," J. Intell. Syst., 2018.
11. N. Leema, H. K. Nehemiah and A. Kannan, "Quantum-behaved particle swarm optimization based radial basis function network for classification of clinical datasets," Int. J. Oper. Res. Inf. Syst., 2018.
12. I. Permana et al., "Optimization learning vector quantization using genetic algorithm for detection of diabetics," Indonesian J. Elect. Eng. Comput. Sci., 2018.
13. M. A. Abid et al., "Metaheuristic class balancing and hyperparameter optimization for diabetes classification: A two-stage PSO-GA framework," Bioengineering, 2026.
14. J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," JMLR, vol. 13, pp. 281–305, 2012.
15. J. Kennedy and R. C. Eberhart, "Particle swarm optimization," Proc. ICNN, 1995; "A discrete binary version of the particle swarm algorithm," Proc. IEEE SMC, 1997.
16. M. Clerc and J. Kennedy, "The particle swarm: explosion, stability, and convergence in a multidimensional complex space," IEEE Trans. Evol. Comput., 2002.
17. J. H. Holland, Adaptation in Natural and Artificial Systems, 1975.
18. L. J. Eshelman and J. D. Schaffer, "Real-coded genetic algorithms and interval-schemata," Foundations of Genetic Algorithms 2, 1993.
19. D. S. Broomhead and D. Lowe, "Multivariable functional interpolation and adaptive networks," Complex Systems, 1988.
20. T. Kohonen, "The self-organizing map," Proc. IEEE, 1990.
21. J. L. Elman, "Finding structure in time," Cognitive Science, 1990.
22. J.-S. R. Jang, "ANFIS: adaptive-network-based fuzzy inference system," IEEE Trans. Syst. Man Cybern., 1993.
23. J. C. Bezdek, R. Ehrlich and W. Full, "FCM: The fuzzy c-means clustering algorithm," Comput. Geosci., 1984.
24. M. Ester et al., "A density-based algorithm for discovering clusters in large spatial databases with noise," Proc. KDD, 1996.
25. G. Hinton and S. Roweis, "Stochastic neighbor embedding," NIPS, 2002.
26. L. van der Maaten and G. Hinton, "Visualizing data using t-SNE," JMLR, vol. 9, 2008.
27. L. McInnes, J. Healy and J. Melville, "UMAP: Uniform manifold approximation and projection for dimension reduction," arXiv:1802.03426, 2018.
28. J. Venna and S. Kaski, "Neighborhood preservation in nonlinear projection methods," Proc. ICANN, 2001.
29. S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," Patterns, 2023.
30. G. C. Cawley and N. L. C. Talbot, "On over-fitting in model selection and subsequent selection bias in performance evaluation," JMLR, 2010.
31. E. Christodoulou et al., "A systematic review shows no performance benefit of machine learning over logistic regression for clinical prediction models," J. Clin. Epidemiol., 2019.
32. F. Wilcoxon, "Individual comparisons by ranking methods," Biometrics Bulletin, 1945.
33. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," JMLR, vol. 12, 2011.

The two IEEE papers list the full set of 89 (Phase II) and Phase I references.
