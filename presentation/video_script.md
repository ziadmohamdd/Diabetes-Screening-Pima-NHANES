# Diabetes Screening on Pima and NHANES, Phase II: video script (about 8 minutes)

Use `PimaLens_Phase2_Slides.pdf`. Each block gives the slide, who speaks, a rough time and what to say. Speak in your own words; the numbers are the part to keep exact. After slide 13, switch to the notebook for about one minute (block 9).

| # | Slide | Speaker | Time |
|---|---|---|---|
| 1 | 1–2 | Ziad | 0:00–0:50 |
| 2 | 3–4 | Ziad | 0:50–1:50 |
| 3 | 5 | Mohamed Adham | 1:50–2:30 |
| 4 | 6–8 | Mohamed Adham | 2:30–4:00 |
| 5 | 9–10 | Mohamed Hussien | 4:00–5:10 |
| 6 | 11 | Mohamed Hussien | 5:10–5:50 |
| 7 | 12–13 | Ziad | 5:50–7:00 |
| 8 | notebook demo | Mohamed Adham | 7:00–7:50 |
| 9 | 14–15 | Mohamed Hussien | 7:50–8:40 |

---

**1. Title and motivation (slides 1–2, Ziad)**
"We are Ziad, Mohamed Adham and Mohamed Hussien, and this is Phase Two of our diabetes screening project. In Phase One, called PimaLens, we audited a Pima diabetes pipeline that claimed 87.8 percent accuracy. That number came from duplicated patients and from filling insulin with the median of each patient's own class, which leaks the answer. After we rebuilt the protocol, the honest test AUC was 0.811. We also learned that eight features leave little room for methods to differ. Many published papers tune RBF networks or LVQ with PSO or a genetic algorithm and report big gains. They compare against other papers' numbers, with no untuned model and no random search on the same folds, and they test on Pima only. So our question is: how much of that gain is real?"

**2. Data (slides 3–4, Ziad)**
"To get a harder dataset we merged Pima with two cycles of the U.S. NHANES survey, 2005 to 2008. We kept women aged 21 or older who took the same 2-hour glucose test. That gives 2,372 patients and 15 measurements plus a source flag. The NHANES label follows the American Diabetes Association: fasting glucose at least 126, HbA1c at least 6.5 percent, or a doctor's diagnosis. Those three variables are never inputs, because they define the label. Insulin stays as two columns, because Pima measured it two hours after the glucose drink and NHANES measured it fasting. The data is difficult: prevalence is 35 percent in Pima and 5 percent in NHANES, seven columns are missing for every Pima patient, and the source flag alone already gives an AUC of 0.758."

**3. Protocol (slide 5, Mohamed Adham)**
"The protocol is the one from Phase One. Twenty percent of the patients are locked away as a test set and opened once. The rest are split into five shared folds. Scaling and KNN imputation are fitted inside each fold, and every hyperparameter search runs in an inner cross-validation, so the outer fold never influences tuning. Our main metric is ROC-AUC, and we always report the NHANES-only AUC as well."

**4. Unsupervised part (slides 6–8, Mohamed Adham)**
"We ran eleven reductions on the same thousand patients. t-SNE and UMAP preserve neighbourhoods best, at 0.97 and 0.95 trustworthiness, and we also wrote SNE from scratch. All the local methods show the same thing: the two cohorts form separate islands. For clustering we used K-means, Ward and average linkage, fuzzy c-means, a self-organizing map and DBSCAN. The silhouette picks two clusters, and the clusters follow cohort and body size more than diabetes; the SOM matches diabetes best with an ARI of 0.12. For feature selection we could check every one of the 32,767 subsets in 75 seconds. The best subset is pregnancies, glucose and waist, and waist only exists in NHANES, so the merge added a useful variable. With 400 evaluations the GA found that optimum in five of ten seeds, binary PSO in one and random search in none."

**5. Models and the main result (slides 9–10, Mohamed Hussien)**
"We compared five models: an RBF network, LVQ, a feedforward MLP, an Elman network with feedback, and ANFIS. We wrote RBF, LVQ, Elman and ANFIS from scratch and checked their gradients against finite differences. Each model was run with its defaults and tuned by PSO, a GA and random search, all with 64 evaluations. The main result: tuning helps most when the default is bad. The default MLP underfits, with a recall of only 0.15, and tuning adds 0.065 AUC. The default Elman and ANFIS overfit, with training AUC near 0.99, and tuning adds about 0.05. RBF gains 0.017 and LVQ gains nothing reliable. Plain logistic regression ties the best tuned networks at 0.918."

**6. Which searcher (slide 11, Mohamed Hussien)**
"Is PSO a better tuner? We ran each searcher with ten seeds on one fixed objective. For the RBF network PSO beat the GA with p equal to 0.010 and random search with p equal to 0.002, but the difference is only 0.001 to 0.002 AUC. For LVQ there was no difference at all."

**7. Test set and transfer (slides 12–13, Ziad)**
"We opened the test set once. Logistic regression scored a test AUC of 0.910, with a 95 percent interval from 0.874 to 0.943, and 89.5 percent accuracy. At our screening threshold it finds 55 of the 71 diabetic patients. The tuned RBF and Elman networks are within 0.003 of it. Then we trained on one cohort and tested on the other. Going from NHANES to Pima, logistic regression loses 0.056 AUC, while the networks lose between 0.13 and 0.20. Removing the source flag drops the pooled AUC from 0.918 to 0.857."

**8. Notebook demo (Mohamed Adham)**
Open `phase2.ipynb`. Show, in order: the audit table in §1 (all checks True); the `TestVault` cell in §2; the gradient-check printout in §7; the leaderboard in §8; the single test-set opening in §10. Say one sentence for each.

**9. Comparison and conclusion (slides 14–15, Mohamed Hussien)**
"Compared with the published PSO and GA papers, our study adds an untuned control, random search at equal budget, ten seeds with significance tests, and a second population. Within NHANES our test AUC is 0.885 without HbA1c or fasting glucose, which is above the 0.835 SVM of Yu and colleagues. Our conclusion: metaheuristic tuning is worth it when a default is badly matched to the data, the choice of searcher matters little after that, and future tuning studies should always report the untuned model, random search and a second cohort. The code, notebook and paper are on GitHub. Thank you."
