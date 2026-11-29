# Adult Census Income Classification – ML Assignment 2

**Student:** Darelli Rahul · BITS Pilani (WILP, M.Tech AIML) · 2026ct05067@wilp.bits-pilani.ac.in

## a. Problem statement
Predict whether a person earns **more than USD 50K per year** (`>50K`) or not (`<=50K`) from demographic and employment attributes (UCI Adult / Census Income data). This is a **binary classification** problem. Five classifiers – Logistic Regression, Decision Tree, kNN, Gaussian Naive Bayes and Random Forest – are trained on the same data with identical preprocessing and compared on Accuracy, AUC, Precision, Recall, F1 and MCC.

## b. Dataset description
- **Source:** UCI Machine Learning Repository – *Adult* (Census Income), obtained from a GitHub mirror (`jbrownlee/Datasets/adult-all.csv`, i.e. `adult.data` + `adult.test` combined).
- **Why chosen:** a real-world, mixed-type tabular problem with missing values and a clear class imbalance, which makes the choice of metric (MCC/F1 rather than accuracy alone) meaningful.
- **Size:** 48,842 rows → **48,790** after dropping 52 exact duplicates; **14 features** (6 numeric, 8 categorical) + target.
- **Target:** `income` (`>50K` = 1, `<=50K` = 0).
- **Numeric features:** age, fnlwgt, education_num, capital_gain, capital_loss, hours_per_week.
- **Categorical features:** workclass, education, marital_status, occupation, relationship, race, sex, native_country.
- **Missing values:** coded as `?` → NaN in workclass (2,799), occupation (2,809) and native_country (857).
- **Class distribution:** `<=50K` 37,109 (76.06 %) vs `>50K` 11,681 (23.94 %) – imbalanced (~3.2 : 1). Handled with a **stratified** split; no resampling is applied so that metrics reflect the real distribution.

**Preprocessing (all fitted on the training set only, inside a scikit-learn `Pipeline`):**
1. `?` → NaN; exact duplicates removed.
2. Stratified 80:20 train/test split, `random_state = 2026` (train 39,032 / test 9,758; positive rate 23.94 % in both).
3. Numeric: median imputation → `StandardScaler`.
4. Categorical: most-frequent imputation → `OneHotEncoder(handle_unknown="ignore")`.

## c. GitHub repository link
`<PASTE YOUR GITHUB REPOSITORY URL HERE>`

```
adult-income-classification/
├── requirements.txt
├── README.md
├── test_data.csv                (20 % hold-out set, raw values + label)
├── model/
│   ├── train_and_evaluate.py    (full pipeline: load → preprocess → train → evaluate → plots)
│   └── saved_models/*.joblib    (5 fitted pipelines)
└── results/                     (metrics.csv and all figures)
```

**How to run**
```
pip install -r requirements.txt
python model/train_and_evaluate.py
```
The script downloads the dataset automatically, writes `test_data.csv`, `results/` and `model/saved_models/`.

## d. Models used
**Model configurations:** Logistic Regression (`max_iter=1000`); Decision Tree (`max_depth=8, min_samples_leaf=20`); kNN (`k=15, weights="distance"`); Gaussian Naive Bayes (defaults); Random Forest (`n_estimators=300, max_depth=18, min_samples_leaf=3`). All with `random_state=2026` where applicable. Positive class = `>50K`.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8520 | 0.9081 | 0.7380 | 0.5920 | 0.6570 | 0.5697 |
| Decision Tree | 0.8583 | 0.9081 | 0.8006 | 0.5432 | 0.6473 | 0.5792 |
| kNN | 0.8451 | 0.8929 | 0.6996 | 0.6182 | 0.6564 | 0.5586 |
| Naive Bayes | 0.6268 | 0.8516 | 0.3850 | 0.9362 | 0.5457 | 0.4028 |
| Random Forest (Ensemble) | **0.8644** | **0.9194** | 0.7946 | 0.5848 | **0.6737** | **0.6017** |

Graphs: `results/metrics_grouped_bar.png`, `results/metrics_per_metric.png`, `results/roc_curves.png`, `results/confusion_matrices.png`.

### Observations
| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Strong linear baseline: 85.2 % accuracy and AUC 0.908, essentially tied with the tree on ranking quality. It trades some precision (0.74) for better recall (0.59) than the tree, giving a higher F1. Scaling and one-hot encoding suit it well; it cannot capture feature interactions, which caps its MCC at 0.570. |
| Decision Tree | Depth-limited tree (depth 8) gives the highest precision (0.80) but the lowest recall (0.54) among the non-NB models: it is conservative about predicting `>50K`. AUC equals logistic regression (0.908). Interpretable, but a single tree is less stable than the ensemble. |
| kNN | Weakest of the "reasonable" models: accuracy 84.5 %, AUC 0.893, MCC 0.559. High-dimensional one-hot space dilutes distances, and prediction is slow. It has the second-best recall (0.62) but at the cost of precision (0.70). |
| Naive Bayes | Clear outlier: recall 0.94 but precision only 0.39 and accuracy 62.7 %. The Gaussian assumption is violated by one-hot binary features and the strong dependence among features (e.g. marital_status/relationship, education/education_num), so it over-predicts `>50K`. Lowest MCC (0.403), showing accuracy alone would hide how poor it is on the minority class. |
| Random Forest (Ensemble) | Best on Accuracy (0.864), AUC (0.919), F1 (0.674) and MCC (0.602). Averaging 300 trees captures non-linear interactions and reduces the tree's variance, balancing precision (0.79) and recall (0.58). |
| **Overall winner for your dataset?** | **Random Forest** – it leads on four of six metrics, including MCC, the most reliable single metric for this imbalanced data. Naive Bayes is only preferable if catching every high earner (recall) matters more than false alarms. |
