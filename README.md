# NFL Draft success prediction

**DS 4021 · Group 04**

Can seven features known on draft day identify players who later average at least 6.5 Approximate Value (AV) per recorded season? The group compares early picks (rounds 1–3) with late picks (rounds 4–7) in the 1985–2015 NFL drafts. AV measures a player’s on-field contribution. [Original dataset on Kaggle](https://www.kaggle.com/datasets/ulrikthygepedersen/nfl-draft-1985-2015)

## 1. Software and platform

The group used **Python 3.13** and **JupyterLab** to run the Jupyter notebooks on macOS (Apple silicon) and Linux. The analysis uses pandas, NumPy, scikit-learn, Matplotlib, seaborn, PyTorch and joblib.

```bash
python -m pip install jupyterlab pandas==2.3.3 numpy==2.4.1 scikit-learn==1.8.0 matplotlib==3.10.8 seaborn==0.13.2 torch==2.14.1 joblib==1.5.3
```

Start JupyterLab in `NOTEBOOKS/` so the relative paths resolve. Run the descriptive analysis first, the three individual modeling notebooks next, and the final reporting-set evaluation last.

## 2. Repository contents

After excluding selections with missing career AV, the group used 5,642 players for model development and reserved 1,411 for final evaluation. The final notebook applies the college-name correction and the 6.5 AV cutoff in memory to the original November 23 reporting set.

```text
nfl-draft-success-prediction/
├── README.md
├── final_report.pdf
├── DATA/        # Development and reporting sets
│   ├── development_set.csv
│   └── reporting_set.csv
├── NOTEBOOKS/   # Group analyses and individual models
│   ├── derek_logistic_regression_svm.ipynb
│   ├── final_reporting_evaluation.ipynb
│   ├── norebook3-neural_network.ipynb
│   ├── notebook1-descriptive_analysis.ipynb
│   └── notebook2-ensemble.ipynb
├── RESULTS/     # Cross-validation results from the individual models
│   ├── college_robustness_check.csv
│   ├── derek_logistic_best_params_by_fold.csv
│   ├── derek_logistic_oof_predictions.csv
│   ├── derek_logistic_svm_final_search.csv
│   ├── derek_logistic_svm_outer_fold_results.csv
│   ├── derek_svm_best_params_by_fold.csv
│   ├── derek_svm_oof_predictions.csv
│   ├── ensemble_model_results.csv
│   ├── gb_cv_results.csv
│   ├── neural_network_cv_results.csv
│   ├── neural_network_results.csv
│   ├── neural_network_results_by_round_group.csv
│   ├── results_by_round_group.csv
│   └── rf_cv_results.csv
└── OUTPUT/      # Figures and tables from the group analyses
    ├── descriptive_av_per_season.png
    ├── descriptive_rate_by_position.png
    ├── descriptive_rate_by_round.png
    ├── descriptive_rate_by_year.png
    ├── development_ap_by_round_group.png
    ├── development_model_ap.png
    ├── development_model_comparison.csv
    ├── development_oof_by_round_group.csv
    ├── development_precision_recall.png
    ├── reporting_evaluation.png
    └── reporting_results_by_round_group.csv
```

The random forest had the highest mean cross-validated average precision (0.3149) and was selected for final evaluation. On the reporting set, its average precision was 0.370, compared with 0.315 for ranking players by draft order. [Five-model comparison](OUTPUT/development_model_comparison.csv) · [Reporting results by draft round group](OUTPUT/reporting_results_by_round_group.csv)

The report summarizes the methods, model comparison, and findings for early- and late-round picks. [Read the project report (PDF)](https://github.com/derekwang8/nfl-draft-success-prediction/blob/main/final_report.pdf)

## 3. Group member responsibilities

| Group member | Assigned modeling task | Individual notebook |
| --- | --- | --- |
| Derek Wang | Penalized logistic regression (L1, L2 and elastic net) and support vector machine (SVM) | [Logistic regression and SVM](NOTEBOOKS/derek_logistic_regression_svm.ipynb) |
| Erik Huisman | Random forest (bagging) and histogram gradient boosting | [Ensemble models](NOTEBOOKS/notebook2-ensemble.ipynb) |
| Henry You | Feedforward neural network built and trained in PyTorch | [Neural network](NOTEBOOKS/norebook3-neural_network.ipynb) |
