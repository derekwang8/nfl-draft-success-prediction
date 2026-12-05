# NFL draft success prediction

**DS 4021 · Group 04**

Can draft-day information identify players who will average at least 6.5 Approximate Value (AV) per recorded NFL season? The project examines how prediction changes as the draft progresses, with particular interest in finding high-performing players in later rounds.

## Model assignments

| Group member | Assigned models | Individual notebook |
| --- | --- | --- |
| Henry You | Feedforward neural network implemented and trained in PyTorch | [Neural network](NOTEBOOKS/norebook3-neural_network.ipynb) |
| Erik Huisman | Random Forest (bagging) and Histogram Gradient Boosting (boosting) | [Ensemble methods](NOTEBOOKS/notebook2-ensemble.ipynb) |
| Derek Wang | Penalized logistic regression and support vector machine (SVM) | [Logistic Regression and SVM](NOTEBOOKS/derek_logistic_regression_svm.ipynb) |

## Data and target

Ulrik Thyge Pedersen’s *NFL Draft 1985–2015* contains 8,435 draft selections and 34 original variables. The group excluded 1,382 selections with missing career AV (`carav`) before splitting the remaining 7,053 selections into 5,642 development records and 1,411 reporting records. [Original dataset on Kaggle](https://www.kaggle.com/datasets/ulrikthygepedersen/nfl-draft-1985-2015)

All three notebooks use only the development CSV. Its binary outcome, `pro_bowl_level`, equals 1 when a player averages **at least 6.5 AV per recorded season**. This proxy for career performance includes 291 development selections (5.16%). Inputs are draft year, round, overall pick, age, position, drafting team, and college. The reporting set is reserved for the final evaluation. [Shared development CSV](https://github.com/derekwang8/nfl-draft-success-prediction/blob/9cc8767014d73b4be86d8cab44db9f6d7dd8eb92/DATA/development_set.csv)

## Reproduce the notebooks

1. Download or clone the repository with its directory structure intact. The notebooks expect `DATA/development_set.csv` one directory above `NOTEBOOKS/`.
2. Start Jupyter in `NOTEBOOKS/`. Use a Python kernel with the packages below. The listed versions were used for the neural-network run.
3. Open the individual notebook and select **Restart Kernel and Run All Cells**. All three notebooks use five stratified validation folds, shuffled with seed 42. The neural network trains one fold per CPU worker and prints total search time. Its five figures and tables appear in the notebook. The ensemble notebook also writes CSV summaries to `RESULTS/`. Penalized logistic regression and SVM generates performance tables, visualizations, and CSV summaries in `RESULTS/`.

For a new environment using Python 3.13, install the analysis packages and JupyterLab with this command.

```bash
python -m pip install jupyterlab torch==2.14.1 numpy==2.4.1 pandas==2.3.3 scikit-learn==1.8.0 joblib==1.5.3 matplotlib==3.10.8 seaborn==0.13.2
```

## Development results

The table shows means across the same five validation folds. Average precision (AP) is the primary measure because only 5.16% of development selections qualify. Recall measures the share of qualifying players classified as positive.

| Model | Average precision | ROC AUC | Recall |
| --- | ---: | ---: | ---: |
| Random Forest | 0.3149 | 0.8354 | 0.6736 |
| Histogram Gradient Boosting | 0.3047 | 0.8413 | 0.7525 |
| PyTorch neural network | 0.2799 | 0.8384 | 0.1306 |
| Penalized Logistic Regression | 0.2896 | 0.8405 | 0.0000 |
| Support Vector Machine (SVM) | 0.2107 | 0.7551 | 0.0345 |

The Random Forest had the highest overall mean AP of these models. The neural network ranked players more successfully in rounds 1–3 (AP 0.2965) than in rounds 4–7 (AP 0.0282). At a probability cutoff of 0.50 it flagged none of the 40 qualifying rounds 4–7 selections. The ensemble notebook uses rounds 4–12 for its late group, so a direct late-round comparison requires a shared round range. These figures summarize development performance on folds also used for model selection. [Ensemble results table](RESULTS/ensemble_model_results.csv)
