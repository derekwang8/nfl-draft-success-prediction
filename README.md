# NFL draft success prediction

**DS 4021 · Group 04 · Henry You, Erik Huisman and Derek Wang**

How well do seven draft-day features identify NFL draft selections who later average at least 6.5 Approximate Value (AV) per recorded season, and how does performance differ between early-round picks (rounds 1–3) and late-round picks (rounds 4–7)? AV is a proxy for a player's career contribution. The data cover the 1985–2015 drafts.

## Repository contents

This repository holds the data, the descriptive analysis, the three individual modeling notebooks, the group's final reporting-set evaluation, the exported results and the final report. The three subsections below list the software used, map every file and record each member's modeling task.

### 1. Software and platform

- **Python:** 3.13 is recommended. Each notebook records the version it ran with: descriptive analysis 3.13.18, ensemble methods 3.11.9, logistic regression and SVM 3.15.2, neural network 3.13.11 and final evaluation 3.13.18.
- **Jupyter:** JupyterLab, with all analysis in Jupyter notebooks (`.ipynb`).
- **Packages:** pandas 2.3.3, NumPy 2.4.1, scikit-learn 1.8.0, Matplotlib 3.10.8, seaborn 0.13.2 and PyTorch 2.14.1, plus joblib 1.5.3 for the neural network's parallel folds. The ensemble notebook recorded NumPy 2.3.5 and Matplotlib 3.10.7.
- **Operating system:** macOS (Apple silicon) for development. The notebooks use only cross-platform packages, and the final evaluation notebook was also executed on Linux with the package versions above.

Install the packages and JupyterLab in a new Python 3.13 environment with this command:

```bash
python -m pip install jupyterlab torch==2.14.1 numpy==2.4.1 pandas==2.3.3 scikit-learn==1.8.0 joblib==1.5.3 matplotlib==3.10.8 seaborn==0.13.2
```

### 2. Documentation map

```
nfl-draft-success-prediction/
├── README.md
├── final_report.pdf                               # 1–2 page final report (to be added)
├── DATA/
│   ├── development_set.csv                        # 5,642 selections for training and cross-validation
│   └── reporting_set.csv                          # 1,411 reserved selections, used only in the final evaluation
├── NOTEBOOKS/
│   ├── notebook1-descriptive_analysis.ipynb       # group: summary statistics and exploratory figures (development set)
│   ├── notebook2-ensemble.ipynb                   # Erik: random forest and histogram gradient boosting
│   ├── derek_logistic_regression_svm.ipynb        # Derek: penalized logistic regression and SVM
│   ├── norebook3-neural_network.ipynb             # Henry: PyTorch neural network
│   └── final_reporting_evaluation.ipynb           # model comparison and final reporting-set evaluation
├── RESULTS/                                       # cross-validation results from the individual notebooks
│   ├── ensemble_model_results.csv                 # tuned random forest and gradient boosting: settings and metrics
│   ├── rf_cv_results.csv                          # every random-forest setting tried
│   ├── gb_cv_results.csv                          # every gradient-boosting setting tried
│   ├── results_by_round_group.csv                 # ensemble results for rounds 1–3 and 4–12
│   ├── college_robustness_check.csv               # ensemble sensitivity to missing-college handling
│   ├── derek_logistic_svm_outer_fold_results.csv  # nested-CV scores for each outer fold
│   ├── derek_logistic_svm_final_search.csv        # settings chosen on the full development set
│   ├── derek_logistic_best_params_by_fold.csv     # logistic-regression settings for each outer fold
│   ├── derek_svm_best_params_by_fold.csv          # SVM settings for each outer fold
│   ├── derek_logistic_oof_predictions.csv         # logistic-regression out-of-fold scores
│   ├── derek_svm_oof_predictions.csv              # SVM out-of-fold scores
│   ├── neural_network_results.csv                 # selected network: settings and metrics *
│   ├── neural_network_cv_results.csv              # all 243 network settings and epoch budgets *
│   └── neural_network_results_by_round_group.csv  # network results for rounds 1–3 and 4–7 *
└── OUTPUT/                                        # figures and tables saved by the descriptive and final evaluation notebooks
    ├── descriptive_av_per_season.png              # descriptive analysis: distribution of AV per season
    ├── descriptive_rate_by_round.png              # descriptive analysis: qualifying rate by draft round
    ├── descriptive_rate_by_position.png           # descriptive analysis: qualifying rate by position
    ├── descriptive_rate_by_year.png               # descriptive analysis: qualifying rate and career length by draft year
    ├── development_model_comparison.csv           # cross-validated comparison of the five models
    ├── development_model_ap.png                   # final evaluation Figure 1: mean validation AP of the five models
    ├── development_precision_recall.png           # final evaluation Figure 2: forest vs draft order, development out-of-fold
    ├── development_oof_by_round_group.csv         # random forest, development out-of-fold, by round group
    ├── development_ap_by_round_group.png          # final evaluation Figure 3: development AP by round group
    ├── reporting_results_by_round_group.csv       # random forest on the reporting set, by round group
    └── reporting_evaluation.png                   # final evaluation Figure 4: reporting-set precision-recall curve, confusion matrix and AP
```

\* Taken from the saved outputs of the neural-network notebook without re-running it.

### 3. Group member responsibilities

| Group member | Assigned modeling task | Individual notebook |
| --- | --- | --- |
| Henry You | Feedforward neural network implemented and trained in PyTorch | [Neural network](NOTEBOOKS/norebook3-neural_network.ipynb) |
| Erik Huisman | Random Forest (bagging) and Histogram Gradient Boosting (boosting) | [Ensemble methods](NOTEBOOKS/notebook2-ensemble.ipynb) |
| Derek Wang | Penalized logistic regression and support vector machine (SVM) | [Logistic Regression and SVM](NOTEBOOKS/derek_logistic_regression_svm.ipynb) |

## Data and target

Ulrik Thyge Pedersen's *NFL Draft 1985–2015* contains 8,435 draft selections and 34 original variables. The group excluded 1,382 selections with missing career AV (`carav`) before splitting the remaining 7,053 selections into 5,642 development records and 1,411 reporting records. [Original dataset on Kaggle](https://www.kaggle.com/datasets/ulrikthygepedersen/nfl-draft-1985-2015)

The binary outcome, `pro_bowl_level`, equals 1 when a player averages **at least 6.5 AV per recorded season** (exactly 6.5 counts). It applies to 291 development selections (5.16%). The inputs are draft year, round, overall pick, age, position, drafting team and college. The three individual notebooks use only the development set.

`DATA/reporting_set.csv` is the November 23 version verified by the instructor (commit `430d74c`). That version still stores some pre-1994 colleges in the sacks column (`sk`) and labels players at 8 AV. The final evaluation notebook corrects both in memory with the same rules used for the development set, and it never changes the file.

## Reproduce the notebooks

1. Download or clone the repository with its folder structure intact. The notebooks expect `DATA/` one level above `NOTEBOOKS/`.
2. Start Jupyter in `NOTEBOOKS/`. Run `notebook1-descriptive_analysis.ipynb` (a few seconds), then open each individual notebook and select **Restart Kernel and Run All Cells**. All three use five stratified validation folds shuffled with seed 42. The neural network trains one fold per CPU worker (about 14 minutes). The ensemble and logistic regression/SVM notebooks write CSV summaries to `RESULTS/`.
3. Run `final_reporting_evaluation.ipynb` last (about one minute). It reads `RESULTS/`, refits the selected random forest on all development selections, scores the reporting set once and saves its tables and figure to `OUTPUT/`.

## Results

Development results are means across the same five validation folds; Derek's are outer-fold means from nested cross-validation. Average precision (AP) is the selection metric because only 5.16% of development selections qualify.

| Model | Mean AP | Mean ROC AUC | Mean recall (default cutoff) |
| --- | ---: | ---: | ---: |
| Random Forest | 0.3149 | 0.8354 | 0.6736 |
| Histogram Gradient Boosting | 0.3047 | 0.8413 | 0.7525 |
| Penalized Logistic Regression | 0.2896 | 0.8405 | 0.0000 |
| PyTorch neural network | 0.2799 | 0.8384 | 0.1306 |
| Support Vector Machine (SVM) | 0.2107 | 0.7551 | 0.0345 |

The random forest had the highest mean AP and was selected. On the 1,411 reporting selections (77 qualifiers, 5.5%), it reached AP 0.370, against 0.315 for ranking by draft order alone, and ROC AUC 0.891. At a 0.50 cutoff it found 66 of the 77 qualifiers, with precision 0.228. It found 65 of the 73 qualifiers from rounds 1–3. Rounds 4–7 had only 4 qualifiers, and it found 1 of them. Full tables are in `OUTPUT/`.
