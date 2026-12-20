# Diabetes Screening on Pima and NHANES, Phase 2: Technical Documentation

**Diabetes screening on a merged Pima + NHANES cohort, with metaheuristic tuning of RBF, LVQ, MLP, Elman and ANFIS models.**

AID427 New Trends in Data Science · Faculty of Computer Science and Information Technology, Egypt-Japan University of Science and Technology (E-JUST), Alexandria, Egypt.

| Name | Student ID |
|---|---|
| Ziad Elsayed Fouad | 320230025 |
| Mohamed Adham Elhadidi | 320230001 |
| Mohamed Hussien Kamal | 320230008 |

Code and data: https://github.com/ziadmohamdd/Diabetes-Screening-Pima-NHANES

This document covers Phase I and Phase II together, as the cover sheet asks. Section numbers in square brackets, such as [§8], point to sections of `phase2.ipynb`. Every number below comes from the executed notebook (run of 2026-12-21, 9.2 minutes on 18 workers) and the tables it writes to `results/phase2/`.

## 1. Summary

* **Data.** Phase 1 used the 768 Pima women and 8 measurements. Phase 2 stacks them with **1,604 women aged 21 or older from NHANES 2005–06 and 2007–08** who took the same 2-hour oral glucose tolerance test (OGTT). The merged set has **2,372 patients, 15 measurements plus a source flag**, structural missingness and a prevalence of 34.9% in Pima against 5.2% in NHANES.
* **Protocol (unchanged from Phase 1).** A stratified 20% test set (475 patients) is locked and opened once. Five shared outer folds are used on the 1,897 development patients. All preprocessing and tuning is fitted inside folds, and every hyperparameter search is nested.
* **Models.** RBF network, LVQ1, feedforward MLP, Elman feedback network and first-order Sugeno ANFIS, each run with defaults and tuned by **PSO, a real-coded GA and random search** with the same budget of 64 inner-CV evaluations. Logistic regression is the linear baseline. RBF, LVQ, Elman, ANFIS, fuzzy c-means and the SOM are written from scratch in `phase2_models.py`.
* **What tuning bought.** CV AUC rose from 0.849 to 0.914 for the MLP (which underfits by default), from 0.867 to 0.918 for the Elman network and from 0.860 to 0.904 for ANFIS (both overfit by default). Tuning added 0.017 for the RBF network and gave no reliable gain for LVQ.
* **Which searcher.** Over 10 seeds PSO found better RBF settings than the GA (Wilcoxon p = 0.010) and random search (p = 0.002), but the advantage is only 0.001–0.002 AUC. There was no difference for LVQ.
* **Finalist.** Logistic regression ties the best tuned networks (CV AUC 0.918) and wins the pre-registered tie rule. On the locked test set it scores **AUC 0.910** (95% CI 0.874–0.943) and **accuracy 89.5%**. At the screening threshold of 0.198 it finds **55 of 71 diabetic patients** (recall 0.775, specificity 0.869).
* **Transfer.** Trained on NHANES and tested on Pima, flexible models lose 0.13–0.20 AUC, while logistic regression loses 0.056.

![Study design](../paper/phase2/figures/fig_design.png)

## 2. Phase 1 recap

Phase 1 (`phase1.ipynb`, paper `paper/PimaLens_IEEE_Paper.pdf`) audited an earlier pipeline that reported 87.8% accuracy. The audit traced that number to two copies of the same patients stacked together, one of them with insulin filled by class-conditional medians, which leaks the label. The study was rebuilt on a checksum-verified copy of the data. On the same protocol used here it compared all 8 features against 3 linear and 8 nonlinear reductions and 7 filter, wrapper and embedded selectors, and graded GA and binary PSO against an exhaustive search of all 255 subsets. The Phase 1 finalist was logistic regression on 4 features, with CV AUC 0.846 and test AUC 0.811. Phase 1 also showed that 8 features leave little room for methods to differ, which motivated the merge in Phase 2.

## 3. Problem

The task is to predict diabetes from routine measurements, for screening. A missed diabetic costs more than a false alarm, so ROC-AUC is the primary metric and a high-recall threshold is reported. Phase 2 adds two questions: does metaheuristic tuning really improve neural and neuro-fuzzy models when everything else is held fixed, and do these models work on a second population?

## 4. Data [§1]

### 4.1 Sources and files

| Source | Patients kept | Outcome | Files |
|---|---|---|---|
| Pima (OpenML 37, verified in Phase 1) | 768 (268 positive) | published test result | `data/pima_indians_diabetes.csv` |
| NHANES 2005–2006 (CDC) | 688 (34 positive) | ADA rule below | 12 `.xpt` files in `data/nhanes_2005_2006/` |
| NHANES 2007–2008 (CDC) | 916 (49 positive) | ADA rule below | 12 `.xpt` files in `data/nhanes_2007_2008/` |

The NHANES files are DEMO, BMX, BPX, OGTT, GLU, GHB, DIQ, MCQ, RHQ, TCHOL, HDL and TRIGLY. They were downloaded on 2026-12-20 from `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<year>/DataFiles/`. Their MD5 checksums are in `results/phase2/nhanes_file_md5.csv`. `data/build_merged.py` joins the files on the participant number `SEQN` and stacks the result under Pima. The notebook reruns this script from the raw files every time.

**Inclusion rule (mirrors Pima):** women, age ≥ 21, not pregnant, with a 2-hour OGTT value.

**NHANES outcome:** fasting plasma glucose ≥ 126 mg/dL, or HbA1c ≥ 6.5%, or told by a doctor (ADA criteria). These three variables define the label and are **never** model inputs. Using them would leak the answer, which is the same mistake Phase 1 found in the old insulin column.

### 4.2 Harmonisation

| Group | Measurements |
|---|---|
| Shared (6) | Pregnancies, 2-h OGTT glucose, diastolic BP (NHANES: mean of up to 4 readings), triceps skin fold, BMI, age |
| Pima only (2) | 2-h insulin (`Insulin2h`), diabetes pedigree function |
| NHANES only (7) | fasting insulin (`InsulinFasting`), waist, systolic BP, total cholesterol, HDL, triglycerides, family history of diabetes |
| Indicator | `IsNHANES` (1 = NHANES) |

**Insulin is two columns.** Pima measured insulin 2 hours after the glucose drink and NHANES measured it fasting. The medians are 125 and 8.8 µU/mL, so one shared column would have mixed two different tests.

### 4.3 Audit (all passed, asserted in the notebook)

* The Pima rows match the Phase 1 file (768 rows, 268 positive).
* No NHANES participant appears twice.
* Every NHANES row is a woman aged ≥ 21 with an OGTT value.
* No row shares all 6 shared values with another row, so there are no copies across sources.
* No label-defining variable is an input.

### 4.4 Why it is a difficult, noisy dataset

| Property | Value |
|---|---|
| Prevalence | 14.8% overall; 34.9% Pima, 5.2% NHANES |
| Structural missingness | 7 columns absent for every Pima patient, 2 for every NHANES patient |
| Hidden zeros (Pima) | insulin missing 48.7%, skin fold 29.6% |
| Cohort shift | median age 29 vs 47, BMI 32.3 vs 27.7 |
| Source effect | `IsNHANES` alone predicts diabetes with AUC 0.758 |

![Cohorts](../paper/phase2/figures/fig_cohorts.png)

## 5. Protocol and preprocessing [§2]

1. **Locked test set.** 20% (475 patients), stratified by source × outcome, seed 42, held in a `TestVault` object that raises an error if it is opened twice.
2. **Shared folds.** One set of 5 stratified folds of the 1,897 development patients, used by every experiment.
3. **In-fold preprocessing.** `StandardScaler` then `KNNImputer(k = 5)`, fitted on the training part of each fold. Pima zeros were recoded to missing when the file was built.
4. **Nested tuning.** Every search uses inner 3-fold CV AUC (seed 7) on the outer training fold.
5. **Finalist rule.** Highest CV AUC. Ties within 0.002 go to the higher NHANES-only AUC, then to the simpler model.
6. **Screening threshold.** The highest threshold with out-of-fold recall ≥ 0.85.

The notebook shows each distribution before and after preprocessing, the correlation matrix and the univariate AUCs [§2]. On NHANES development patients, 2-hour glucose is the strongest single predictor (AUC 0.86), followed by age and waist (0.73).

![Correlation and univariate signal](../paper/phase2/figures/fig_corr.png)

## 6. Linear and nonlinear reduction [§3, §4]

PCA needs 8 of 16 components for 80% of the variance and 11 for 90%. The first two components explain 25.9% and 17.1%. LDA gives one supervised direction and truncated SVD matches PCA.

Eleven reducers embed the same 1,000 development patients. They are PCA, truncated SVD, LDA, Kernel PCA (RBF), SNE (our own implementation, gradient check 1.9 × 10⁻¹⁰), t-SNE, UMAP, metric and non-metric MDS, Isomap and LLE.

| Method | T@10 | Diabetes 10-NN agreement | Source 10-NN agreement |
|---|---|---|---|
| t-SNE | 0.966 | 0.854 | 0.995 |
| UMAP | 0.948 | 0.848 | 0.996 |
| SNE (ours) | 0.877 | 0.843 | 0.992 |
| Metric MDS | 0.853 | 0.795 | 0.795 |
| Non-metric MDS | 0.844 | 0.789 | 0.764 |
| Isomap | 0.837 | 0.830 | 0.994 |
| Truncated SVD | 0.830 | 0.791 | 0.750 |
| PCA | 0.829 | 0.792 | 0.753 |
| Kernel PCA | 0.802 | 0.794 | 0.813 |
| LLE | 0.683 | 0.814 | 0.977 |
| LDA (1-D) | 0.621 | 0.864 | 0.791 |

The local methods keep the two cohorts as separate islands, so the strongest structure in the merged data is the source.

![Embeddings](../paper/phase2/figures/fig_embeddings.png)

## 7. Clustering [§5]

The clustering methods run on the standardised, imputed features without the outcome. The labels are used only for scoring.

| Method | Clusters | Noise | Silhouette | ARI vs diabetes | NMI vs diabetes | NMI vs source |
|---|---|---|---|---|---|---|
| K-means (k by silhouette = 2) | 2 | 0 | 0.165 | 0.087 | 0.114 | 0.058 |
| Agglomerative (Ward) | 2 | 0 | 0.091 | −0.079 | 0.088 | 0.224 |
| Agglomerative (average) | 2 | 0 | 0.580 | −0.001 | 0.000 | 0.001 |
| Fuzzy c-means (m = 1.5, from scratch) | 2 | 0 | 0.163 | 0.074 | 0.115 | 0.050 |
| SOM 10 × 10 (from scratch) | 2 | 0 | 0.161 | 0.124 | 0.115 | 0.069 |
| DBSCAN (min_samples 5, ε 2.45) | 2 | 234 | 0.248 | 0.075 | 0.013 | 0.028 |

* Fuzzy c-means converged in 37 iterations with a partition coefficient of 0.629.
* The SOM's quantization error fell from 3.19 to 2.16.
* DBSCAN settings were chosen without labels: the best silhouette among settings with ≥ 2 clusters and ≤ 25% noise.
* The SOM matches diabetes best. Ward linkage follows the source. Average linkage gets the highest silhouette by isolating a few outliers.

![Clustering](../paper/phase2/figures/fig_clusters.png)

## 8. Feature selection [§6]

Logistic regression is run on the 15 measured features, with `IsNHANES` always kept.

| Method | Features | Nested CV AUC |
|---|---|---|
| Forward SFS | 4 (Preg, Glucose, BMI, Age) | 0.919 |
| Backward SFS | 4 (same) | 0.919 |
| L1 | 8 | 0.918 |
| Elastic net | 12 | 0.917 |
| L2 | 5 | 0.917 |
| Mutual information | 14 | 0.917 |
| Exhaustive optimum (all 32,767 subsets, 75 s) | 3 (Preg, Glucose, Waist) | AUC 0.920 |

GA, binary PSO and random search were graded against the exhaustive optimum, with 10 seeds each. With 100 evaluations none found the optimum. With 400 the GA found it in 5/10 seeds, binary PSO in 1/10 and random search in 0/10. Waist is an NHANES-only measurement, so the merge added a useful variable.

![Feature selection](../paper/phase2/figures/fig_selection.png)

## 9. Models [§7] and metaheuristic tuning [§8]

### 9.1 Implementations (`phase2_models.py`)

| Model | How it works | Tuned hyperparameters |
|---|---|---|
| RBF network | K-means centres → Gaussian hidden units (width = factor × mean nearest-centre distance) → logistic output | centres 4–80, width 0.3–5, C 10⁻³–10² |
| LVQ1 | Kohonen competitive learning; prototypes start at per-class K-means centres; the winner moves toward same-class samples and away from others | prototypes/class 1–15, rate 0.005–0.3, epochs 5–40 |
| MLP (feedforward) | one ReLU hidden layer, Adam, early stopping | width 4–64, L2 10⁻⁵–1, rate 10⁻⁴–10⁻¹ |
| Elman (feedback) | hidden state iterated T times, hₜ = tanh(Wx + Uhₜ₋₁ + b); trained by back-propagation through time | width 4–32, T 1–5, rate 10⁻³–0.05, L2 10⁻⁵–0.1 |
| ANFIS | first-order Sugeno, Gaussian memberships, rules from K-means; hybrid learning (least squares for consequents, Adam for premises) | rules 2–12, rate 10⁻³–0.1, ridge 10⁻⁴–1 |

**Gradient checks against finite differences:** Elman input weights 7 × 10⁻¹⁰, Elman recurrent weights 1 × 10⁻⁹, ANFIS centres 2 × 10⁻⁹, ANFIS widths 1.4 × 10⁻⁹ (relative error).

**Searchers** all get 64 evaluations of the same inner 3-fold AUC:
* **PSO:** 8 particles × 8 iterations, w = 0.729, c₁ = c₂ = 1.494.
* **GA:** 8 individuals × 8 generations, tournament selection, BLX-0.3 crossover, Gaussian mutation, one elite.
* **Random search:** 64 random points.
* **Default:** the untuned settings.

### 9.2 Nested leaderboard (5 shared outer folds)

| Model | Tuning | CV AUC | NHANES AUC | Accuracy | Train AUC | Gap |
|---|---|---|---|---|---|---|
| Logistic regression | default | 0.918 ± 0.008 | 0.878 | 0.905 | 0.924 | 0.007 |
| Elman | PSO | 0.918 ± 0.004 | 0.875 | 0.901 | 0.923 | 0.005 |
| RBF | GA | 0.918 ± 0.005 | 0.875 | 0.898 | 0.924 | 0.006 |
| RBF | PSO | 0.917 ± 0.005 | 0.871 | 0.897 | 0.926 | 0.009 |
| RBF | random | 0.916 ± 0.004 | 0.871 | 0.899 | 0.923 | 0.007 |
| MLP | PSO | 0.914 ± 0.008 | 0.860 | 0.901 | 0.930 | 0.016 |
| ANFIS | PSO | 0.904 ± 0.013 | 0.833 | 0.897 | 0.931 | 0.028 |
| LVQ1 | PSO | 0.904 ± 0.017 | 0.869 | 0.886 | 0.909 | 0.005 |
| RBF | default | 0.900 ± 0.006 | 0.864 | 0.879 | 0.902 | 0.003 |
| LVQ1 | default | 0.900 ± 0.022 | 0.850 | 0.885 | 0.909 | 0.010 |
| LVQ1 | GA | 0.894 ± 0.022 | 0.841 | 0.878 | 0.910 | 0.017 |
| LVQ1 | random | 0.893 ± 0.024 | 0.844 | 0.882 | 0.909 | 0.017 |
| Elman | default | 0.867 ± 0.017 | 0.862 | 0.857 | 0.994 | 0.128 |
| ANFIS | default | 0.860 ± 0.027 | 0.790 | 0.876 | 0.965 | 0.105 |
| MLP | default | 0.849 ± 0.035 | 0.772 | 0.860 | 0.849 | 0.000 |

**Reading the table (over- and underfitting):**
* The default Elman and ANFIS **overfit**: their train AUC is far above their CV AUC. PSO fixed this with a much larger L2 penalty for Elman and a smaller learning rate with fewer rules for ANFIS.
* The default MLP **underfits**: train and CV AUC are both low, and recall is 0.146. PSO fixed this with a larger learning rate.
* The RBF network gains 0.017 from wider kernels and a weaker output penalty.
* LVQ's default is already near its best.

![Leaderboard](../paper/phase2/figures/fig_leaderboard.png)

### 9.3 Searcher quality (10 seeds, fixed objective)

| Model | PSO | GA | Random |
|---|---|---|---|
| RBF (mean ± SD inner AUC) | 0.9162 ± 0.0004 | 0.9149 ± 0.0013 | 0.9141 ± 0.0010 |
| LVQ1 | 0.9020 ± 0.0027 | 0.9021 ± 0.0029 | 0.9025 ± 0.0012 |

Wilcoxon tests for RBF: PSO vs GA p = 0.010, PSO vs random p = 0.002. For LVQ: p = 0.65 and 0.85.

![Search](../paper/phase2/figures/fig_search.png)

## 10. Final evaluation [§9, §10]

The finalist is logistic regression. The screening threshold is 0.198 (out-of-fold recall 0.850, specificity 0.856). The test vault was opened once.

| Metric | Dev out-of-fold @0.5 | Test @0.5 | Test @0.198 |
|---|---|---|---|
| Accuracy | 0.905 | 0.895 | 0.855 |
| Error rate | 0.095 | 0.105 | 0.145 |
| Precision | 0.746 | 0.706 | 0.509 |
| Recall | 0.536 | 0.507 | 0.775 |
| Specificity | 0.969 | 0.963 | 0.869 |
| F1 | 0.624 | 0.590 | 0.615 |
| ROC-AUC | 0.917 | 0.910 | 0.910 |
| TN / FP / FN / TP | 1566 / 51 / 130 / 150 | 389 / 15 / 35 / 36 | 351 / 53 / 16 / 55 |

* **Bootstrap 95% CI** for the test AUC: 0.874–0.943.
* **Per cohort:** NHANES AUC 0.885 and Pima AUC 0.797. The Pima figure is close to the Phase 1 test AUC of 0.811.
* **Learning curve:** validation AUC rises from 0.904 with 227 patients to 0.918 with 1,517, while training AUC stays near 0.925. The model is not overfitted, and more data would help a little.
* **Comparison only:** every model was also refitted and scored on the test set. The tuned RBF networks (0.912–0.913), the tuned Elman network (0.911) and logistic regression (0.910) are within 0.003 of each other.

![Test](../paper/phase2/figures/fig_test.png)

## 11. Transfer between cohorts [§11]

| Model | Pima → NHANES | NHANES → Pima (drop vs internal CV) |
|---|---|---|
| Logistic regression | 0.877 | 0.819 (−0.056) |
| RBF | 0.696 | 0.745 (−0.126) |
| LVQ1 | 0.846 | 0.716 (−0.150) |
| MLP | 0.854 | 0.598 (−0.128) |
| ANFIS | 0.790 | 0.584 (−0.203) |

These models use only the 6 shared measurements, so no column is structurally missing. Removing `IsNHANES` lowers logistic regression from 0.918 to 0.857 pooled and from 0.878 to 0.824 within NHANES.

![Transfer](../paper/phase2/figures/fig_transfer.png)

## 12. Comparison with other studies [§12]

| Study | Data | Reported | Notes |
|---|---|---|---|
| Cheruku & Edla 2018 | Pima | PSO-clustered RBF + PNN + SVM | compared with other papers' numbers |
| Leema et al. 2018 | Pima + 4 UCI sets | QPSO-trained RBF | single-cohort |
| Permana et al. 2018 | diabetes data | GA-refined LVQ: sensitivity up, specificity down | single-cohort |
| Abid et al. 2026 | CDC indicators survey, 253,680 records | PSO balancing + GA tuning, AUC ≈ 0.95 | authors call for independent validation |
| Yu et al. 2010 | NHANES 1999–2004 | SVM AUC 0.835 | different outcome classes, includes men |
| Dinh et al. 2019 | NHANES | XGBoost AUC 0.862 (no lab), 0.957 (lab) | lab variables overlap the label |
| **This work** | Pima + NHANES | LR test AUC 0.910 (NHANES 0.885, Pima 0.797) | locked test, nested CV, untuned and random-search controls, external validation |

**What Phase 2 adds over these studies:**
* Every tuner is compared against the untuned model and random search, on the same folds and with the same budget.
* The searchers are compared over 10 seeds with significance tests.
* Results are reported per cohort.
* There is a real external test on a second population.

## 13. Limitations

* The two cohorts define the outcome differently.
* The NHANES sample is unweighted.
* Structurally missing columns are imputed.
* The search budget is moderate (64).
* The test set has only 71 positives.

## 14. Reproducing the results

```
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace phase2.ipynb --ExecutePreprocessor.timeout=-1
.venv\Scripts\python.exe paper\phase2\make_figures_phase2.py
```

The notebook rebuilds `data/merged_pima_nhanes.csv` from the raw files and writes every table to `results/phase2/`.

## 15. Rubric checklist (Phase II cover sheet)

| Item | Where |
|---|---|
| Problem introduction | §3, notebook §0 |
| Difficult noisy dataset | §4, notebook §1 |
| Visualization before/after reduction and clustering; preprocessing | §5–§7, notebook §2–§5 |
| Hierarchical agglomerative, K-means, fuzzy c-means, SOM, DBSCAN | §7, notebook §5 |
| PCA, LDA, SVD | §6, notebook §3 |
| Kernel PCA, SNE, t-SNE, UMAP, MDS, Isomap, LLE | §6, notebook §4 |
| Filter, wrapper, embedded, GA and other metaheuristics | §8, notebook §6 |
| MLP feedforward and feedback vs RBF; RBF tuned by metaheuristics; LVQ; ANFIS | §9, notebook §7–§8 |
| 80/20 split, K-fold accuracy, confusion matrix, all metrics, over/underfitting | §9.2, §10, notebook §8–§10 |
| Comparisons with other studies | §12, notebook §12 |
| Research paper | `paper/phase2/pimalens2_ieee.tex` |
