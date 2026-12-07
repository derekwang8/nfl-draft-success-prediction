# NFL draft success prediction

**DS 4021 · Group 04 · Henry You, Erik Huisman and Derek Wang**

How well do seven draft-day features identify NFL draft selections who later average at least 6.5 Approximate Value (AV) per recorded season, and how does performance differ between rounds 1–3 and rounds 4–7? AV is a proxy for a player's career contribution. The data cover the 1985–2015 drafts.

## Repository contents

The repository holds the data, a descriptive analysis, the three individual modeling notebooks, the final reporting-set evaluation, the exported results and the final report. Sections 1–3 describe the software, map every file and list each member's modeling task.

### Section 1: Software and platform

- **Python:** 3.13 (recommended). The individual notebooks ran on Python 3.11.9 (ensemble), 3.15.2 (logistic regression and SVM) and 3.13.11 (neural network), and the descriptive and final evaluation notebooks on 3.13.18.
- **Jupyter:** JupyterLab. All analysis is in Jupyter notebooks (`.ipynb`).
- **Packages:** pandas 2.3.3, NumPy 2.4.1, scikit-learn 1.8.0, Matplotlib 3.10.8, seaborn 0.13.2, PyTorch 2.14.1 and joblib 1.5.3 (the ensemble notebook ran with NumPy 2.3.5 and Matplotlib 3.10.7).
- **Operating system:** macOS (Apple silicon). The group notebooks were also run on Linux, and every package is cross-platform.

```bash
python -m pip install jupyterlab torch==2.14.1 numpy==2.4.1 pandas==2.3.3 scikit-learn==1.8.0 joblib==1.5.3 matplotlib==3.10.8 seaborn==0.13.2
```

### Section 2: Map of the documentation

```
nfl-draft-success-prediction/
├── README.md
├── final_report.pdf                               # final report, 1–2 pages (to be added)
├── DATA/
│   ├── development_set.csv                        # training set: 5,642 selections
│   └── reporting_set.csv                          # reporting set: 1,411 selections, final evaluation only
├── NOTEBOOKS/
│   ├── notebook1-descriptive_analysis.ipynb       # group: descriptive analysis of the training set
│   ├── notebook2-ensemble.ipynb                   # Erik: random forest and gradient boosting
│   ├── derek_logistic_regression_svm.ipynb        # Derek: penalized logistic regression and SVM
│   ├── norebook3-neural_network.ipynb             # Henry: PyTorch neural network
│   └── final_reporting_evaluation.ipynb           # group: model comparison and reporting-set evaluation
├── RESULTS/                                       # cross-validation results of the individual notebooks
│   ├── ensemble_model_results.csv                 # tuned random forest and gradient boosting
│   ├── rf_cv_results.csv                          # all random-forest settings tried
│   ├── gb_cv_results.csv                          # all gradient-boosting settings tried
│   ├── results_by_round_group.csv                 # ensemble results by round group
│   ├── college_robustness_check.csv               # ensemble check of missing-college handling
│   ├── derek_logistic_svm_outer_fold_results.csv  # logistic regression and SVM scores per outer fold
│   ├── derek_logistic_svm_final_search.csv        # logistic regression and SVM final settings
│   ├── derek_logistic_best_params_by_fold.csv     # logistic-regression settings per outer fold
│   ├── derek_svm_best_params_by_fold.csv          # SVM settings per outer fold
│   ├── derek_logistic_oof_predictions.csv         # logistic-regression out-of-fold scores
│   ├── derek_svm_oof_predictions.csv              # SVM out-of-fold scores
│   ├── neural_network_results.csv                 # selected network: settings and metrics *
│   ├── neural_network_cv_results.csv              # all network settings tried *
│   └── neural_network_results_by_round_group.csv  # network results by round group *
└── OUTPUT/                                        # figures and tables from the group notebooks
    ├── descriptive_av_per_season.png              # descriptive: distribution of AV per season
    ├── descriptive_rate_by_round.png              # descriptive: qualifying rate by round
    ├── descriptive_rate_by_position.png           # descriptive: qualifying rate by position
    ├── descriptive_rate_by_year.png               # descriptive: qualifying rate by draft year
    ├── development_model_comparison.csv           # evaluation Table 1: five-model comparison
    ├── development_model_ap.png                   # evaluation Figure 1: mean AP by model
    ├── development_precision_recall.png           # evaluation Figure 2: precision-recall curves
    ├── development_oof_by_round_group.csv         # evaluation Table 2: forest by round group (training set)
    ├── development_ap_by_round_group.png          # evaluation Figure 3: AP by round group (training set)
    ├── reporting_results_by_round_group.csv       # evaluation Table 3: forest by round group (reporting set)
    └── reporting_evaluation.png                   # evaluation Figure 4: reporting-set results
```

\* Taken from the saved outputs of the neural-network notebook.

### Section 3: Group member responsibilities

| Group member | Assigned modeling task (group of three) | Individual notebook |
| --- | --- | --- |
| Derek Wang | Student 1: penalized logistic regression (L1, L2 and elastic net) and a support vector machine | [derek_logistic_regression_svm.ipynb](NOTEBOOKS/derek_logistic_regression_svm.ipynb) |
| Erik Huisman | Student 2: random forest (bagging) and histogram gradient boosting (boosting) | [notebook2-ensemble.ipynb](NOTEBOOKS/notebook2-ensemble.ipynb) |
| Henry You | Student 3: feedforward neural network implemented and trained in PyTorch | [norebook3-neural_network.ipynb](NOTEBOOKS/norebook3-neural_network.ipynb) |

## Data

Ulrik Thyge Pedersen's [*NFL Draft 1985–2015*](https://www.kaggle.com/datasets/ulrikthygepedersen/nfl-draft-1985-2015) contains 8,435 selections. After 1,382 selections with missing career AV were removed, the remaining 7,053 were split into a training (development) set of 5,642 and a reporting set of 1,411. The outcome, `pro_bowl_level`, is 1 when a player averages at least 6.5 AV per recorded season (291 training players, 5.16%). The reporting set is the November 23 version verified by the instructor. The final evaluation applies the training set's college and 6.5-label corrections to it in memory.

## How to reproduce

1. Clone the repository and start Jupyter in `NOTEBOOKS/`. The notebooks read `../DATA/`.
2. Run `notebook1-descriptive_analysis.ipynb`, then each individual notebook with **Restart Kernel and Run All Cells**. The neural network takes about 14 minutes.
3. Run `final_reporting_evaluation.ipynb` last (about one minute). It saves its tables and figures to `OUTPUT/`.

## Results

| Model | Mean CV average precision | Mean CV ROC AUC |
| --- | ---: | ---: |
| Random forest | 0.3149 | 0.8354 |
| Histogram gradient boosting | 0.3047 | 0.8413 |
| Penalized logistic regression | 0.2896 | 0.8405 |
| PyTorch neural network | 0.2799 | 0.8384 |
| Support vector machine | 0.2107 | 0.7551 |

The random forest had the highest mean cross-validated average precision (AP) and was selected. On the reporting set it reached AP 0.370, against 0.315 for ranking by draft order alone. At a 0.50 cutoff it found 66 of the 77 qualifiers, 65 of them from rounds 1–3.
