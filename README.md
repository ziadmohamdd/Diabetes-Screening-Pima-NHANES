# Diabetes Screening on Pima and NHANES

**Leakage-free machine learning for type 2 diabetes screening, from one small cohort to a merged two-cohort benchmark.** The project was built in two phases for the course AID427 New Trends in Data Science (E-JUST):

- **Phase 1 (PimaLens):** audits the Pima Indians dataset, removes the leakage behind an earlier 87.8% accuracy claim, and compares dimensionality reduction, wrapper and embedded feature selection, and GA vs binary PSO subset search under nested cross-validation.
- **Phase 2:** merges Pima with 1,604 NHANES 2005–2008 women into a 2,372-patient, 15-measurement cohort and benchmarks RBF, LVQ1, MLP, Elman and ANFIS models tuned by PSO, a GA and random search against untuned defaults and logistic regression.

Team: Ziad Elsayed Fouad, Mohamed Adham Elhadidi, Mohamed Hussien Kamal.

| | Phase 1 | Phase 2 |
|---|---|---|
| Notebook | [`phase1.ipynb`](phase1.ipynb) | [`phase2.ipynb`](phase2.ipynb) |
| IEEE paper | [`paper/PimaLens_IEEE_Paper.pdf`](paper/PimaLens_IEEE_Paper.pdf) | [`paper/phase2/pimalens2_ieee.tex`](paper/phase2/pimalens2_ieee.tex) |
| Documentation | [`docs/PimaLens_Phase1_Technical_Documentation.pdf`](docs/PimaLens_Phase1_Technical_Documentation.pdf) | [`docs/PimaLens_Phase2_Technical_Documentation.pdf`](docs/PimaLens_Phase2_Technical_Documentation.pdf) |
| Full documentation (both phases) | [`docs/Diabetes_Screening_Full_Project_Documentation.pdf`](docs/Diabetes_Screening_Full_Project_Documentation.pdf) | same file |
| Report / slides | [`docs/phase1_report.html`](docs/phase1_report.html) | [`presentation/`](presentation/) |

## Phase 1: Pima Indians only

The final model is logistic regression on **4 routine measurements** (pregnancies, 2-hour glucose, BMI, diabetes pedigree function):

| | Cross-validated (614 patients, 5 folds) | Locked test set (154 patients, opened once) |
|---|---|---|
| ROC-AUC | **0.846 ± 0.015** | **0.811** (95% CI 0.736–0.871) |
| Accuracy | **79.2% ± 1.9** | 69.5% at threshold 0.5 |
| Recall at screening threshold 0.235 | 85.0% | **88.9%** (48 of 54 diabetics) |


## Phase 2: merged Pima + NHANES cohort and metaheuristic-tuned neural models

Phase 2 stacks the Pima data with **1,604 women aged 21 or older from NHANES 2005–2008** who took the same 2-hour glucose test. The merged set has **2,372 patients and 15 measurements** plus a source flag. On it, an RBF network, LVQ1, a feedforward MLP, an Elman feedback network and ANFIS are each run with defaults and tuned by **PSO, a GA and random search** with the same budget, inside nested CV with a locked test set.

| Question | Answer |
|---|---|
| Does metaheuristic tuning help? | Mostly where the default is poor: MLP +0.065 AUC (underfits), Elman +0.051 and ANFIS +0.044 (overfit), RBF +0.017, LVQ no reliable gain. |
| Is PSO the better searcher? | For RBF, yes, over 10 seeds (Wilcoxon p = 0.010 vs GA, 0.002 vs random), but only by 0.001–0.002 AUC. No difference for LVQ. |
| Best model? | Logistic regression ties the best tuned networks: CV AUC 0.918, **test AUC 0.910** (95% CI 0.874–0.943), accuracy 89.5%; 55 of 71 diabetics found at the screening threshold. |
| Does it transfer between cohorts? | Trained on NHANES and tested on Pima, logistic regression loses 0.056 AUC; the networks lose 0.13–0.20. |

📄 **Paper:** [`paper/phase2/pimalens2_ieee.tex`](paper/phase2/pimalens2_ieee.tex) · **Documentation:** [`docs/PimaLens_Phase2_Technical_Documentation.pdf`](docs/PimaLens_Phase2_Technical_Documentation.pdf) · **Notebook:** [`phase2.ipynb`](phase2.ipynb) · **Models (from scratch):** [`phase2_models.py`](phase2_models.py) · **Slides:** [`presentation/`](presentation/)

The merged file is rebuilt from the 24 raw CDC files by [`data/build_merged.py`](data/build_merged.py). HbA1c, fasting glucose and the diagnosis question define the NHANES label and are never used as inputs.

---

## Why Phase 1 exists

An earlier version of this notebook reported **87.8% accuracy and 0.942 AUC**. The audit in this repository shows those numbers came from data leakage:

- The two input files were **the same 768 patients twice**, stacked into 1,144 rows. 56% of test rows had their own patient in the training set.
- The "clean" file had filled missing insulin with the **median of the patient's own diagnosis class** (102.5 if healthy, 169.5 if diabetic). For the 374 patients with missing insulin, that value alone predicts the outcome with **AUC 1.000**.
- The model and the decision threshold were chosen by looking at test-set results.

Re-estimated honestly with nested cross-validation, the old pipeline scores **75.9% accuracy and 0.829 AUC**. The corrected 79% cross-validated accuracy matches the 77–80% range of published single-classifier studies on this dataset.

## Phase 1 key findings

| Question | Answer |
|---|---|
| Does nonlinear dimensionality reduction beat using all 8 features? | **No.** The best nonlinear method (Isomap, 4-D) loses 0.014 AUC. UMAP-2 loses 0.068. Across all 7 classifiers the best nonlinear change is −0.026 to +0.001 AUC. |
| Do GA and binary PSO find the exact best feature subset? | **Yes.** Exhaustive search over all 255 subsets gives the ground truth. Binary PSO reached it in **10/10 seeds** using ~25% of the evaluations. The GA reached it in 5/10, and random search in 4/10. |
| Which features matter? | Glucose, BMI and pregnancies appear in every good subset. **Insulin is not needed** once leaked values are removed, which reverses the old finding. |
| Is the final model overfitted? | No. Training AUC is 0.850 and out-of-fold AUC 0.847. The learning curve plateaus at ~0.845. Tree ensembles overfit (train AUC ~0.98) without improving validation AUC. |
| Why is test lower than CV? | Every pipeline drops 0.016–0.038 AUC on this particular 154-patient split. The drop comes from the split, not from overfitting. |

## Phase 1 methods

| Rubric area | Implementation |
|---|---|
| Data audit | OpenML checksum check, independent mirror comparison, reconstruction of the leaked file, missing-value profile |
| Preprocessing | Zeros → missing, standardisation, KNN imputation, all fitted inside each training fold |
| Linear reduction | PCA, LDA, truncated SVD |
| Nonlinear reduction | Kernel PCA, **from-scratch symmetric SNE (gradient-checked)**, t-SNE, UMAP, metric and non-metric MDS, Isomap, LLE, compared by trustworthiness at k = 5/10/30, runtime and class agreement |
| Clustering | K-means without labels, silhouette-selected k, compared with diagnosis by ARI/NMI |
| Feature selection | Mutual information (filter); forward, backward and RFECV (wrapper); L1, L2 and Elastic Net (embedded), each with an explicit selection rule |
| Metaheuristics | Genetic algorithm, **binary particle swarm optimisation** and random search, with equal budget, folds and objective; 10 seeds; exhaustive optimum as reference |
| Models | Logistic regression, KNN, SVM, naive Bayes, decision tree, random forest, gradient boosting; nested grid-search tuning |
| Evaluation | Locked 20% test, shared 5-fold outer CV, inner 5-fold CV for every choice, confusion matrices, all rubric metrics, bootstrap CIs, error analysis, learning curve |

## Repository layout

```
├── phase1.ipynb                     # Phase 1 executed notebook
├── phase2.ipynb                     # Phase 2 executed notebook (merged cohort, tuned networks)
├── phase2_models.py                 # RBF, LVQ1, Elman, ANFIS, FCM, SOM, PSO/GA tuners
├── paper/                           # IEEE papers (Phase 1 PDF + source, Phase 2 source + figures)
├── presentation/                    # Phase 2 slides and video script
├── docs/                            # technical documentation PDFs (both phases) and the Phase 1 report
├── data/
│   ├── pima_indians_diabetes.csv    # verified raw data (768 patients)
│   ├── nhanes_2005_2006/, nhanes_2007_2008/  # raw CDC .xpt files
│   ├── build_merged.py              # builds merged_pima_nhanes.csv
│   └── provenance/                  # OpenML ARFF + metadata, UCI mirror, pima.info
├── results/                         # CSV tables written by the notebook
├── archive/                         # the original notebook and documentation, kept as evidence
└── requirements.txt                 # exact package versions
```

## Reproduce

Requires Python 3.13. Phase 1 runs in about 10 minutes and Phase 2 in about 9 minutes on a 20-thread CPU.

```bash
python -m venv .venv
# Windows
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace phase1.ipynb --ExecutePreprocessor.timeout=-1
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace phase2.ipynb --ExecutePreprocessor.timeout=-1
# macOS / Linux
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m nbconvert --to notebook --execute --inplace phase1.ipynb --ExecutePreprocessor.timeout=-1
.venv/bin/python -m nbconvert --to notebook --execute --inplace phase2.ipynb --ExecutePreprocessor.timeout=-1
```

All randomness is seeded. Two consecutive runs produced identical tables; only runtimes differed.

## Data

The Pima Indians Diabetes Database comes from the National Institute of Diabetes and Digestive and Kidney Diseases and was donated to UCI by V. Sigillito in 1990: 768 women of Pima heritage aged 21 or older, 268 with diabetes. The copy used here is [OpenML dataset 37](https://www.openml.org/d/37). Its MD5 (`3cbaa3e54586aa88cf6aacb4033e4470`) is checked against the checksum OpenML publishes every time the notebook runs.

NHANES 2005–2006 and 2007–2008 come from the CDC National Health and Nutrition Examination Survey (public-use .xpt files, kept under `data/`). Phase 2 keeps non-pregnant women aged 21 or older with an oral glucose tolerance test and labels diabetes by the ADA rule (fasting glucose ≥ 126 mg/dL, HbA1c ≥ 6.5% or a prior diagnosis).

## Limitations

- The test set is small (154 patients), so test metrics carry wide intervals. The cross-validated estimates are more stable.
- Phase 1 uses one cohort of one population. Phase 2 adds NHANES, but the two cohorts define diabetes differently and the NHANES sample is unweighted.

## References

- Smith J.W. et al. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proc. SCAMC*, 261–265.
- Zou Q. et al. (2018). Predicting diabetes mellitus with machine learning techniques. *Front. Genet.* 9:515.
- Chang V. et al. (2022). Pima Indians diabetes mellitus classification based on machine learning algorithms. *Neural Comput. Appl.* doi:10.1007/s00521-022-07049-z.
- Hasan M.K. et al. (2020). Diabetes prediction using ensembling of different machine learning classifiers. *IEEE Access* 8, 76516–76531.
- Kennedy J., Eberhart R.C. (1997). A discrete binary version of the particle swarm algorithm. *IEEE SMC*.
- van der Maaten L., Hinton G. (2008). Visualizing data using t-SNE. *JMLR* 9.
