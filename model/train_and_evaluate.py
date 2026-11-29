"""
ML Assignment 2 - Five classifiers on the UCI Adult (Census Income) dataset.

Run from the repository root:
    python model/train_and_evaluate.py

Outputs (written next to the repo root):
    test_data.csv            - the 20 % hold-out split (raw values + label)
    results/metrics.csv      - metric table for all 5 models
    results/*.png            - class distribution, metric charts, ROC curves, confusion matrices
    model/saved_models/*.joblib - fitted preprocessing + model pipelines
"""
import os
import urllib.request

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 2026
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
MODELS_DIR = os.path.join(ROOT, "model", "saved_models")
os.makedirs(RES, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

DATA_URL = ("https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
            "adult-all.csv")  # mirror of UCI "Adult" (adult.data + adult.test)
COLUMNS = ["age", "workclass", "fnlwgt", "education", "education_num",
           "marital_status", "occupation", "relationship", "race", "sex",
           "capital_gain", "capital_loss", "hours_per_week", "native_country",
           "income"]
NUMERIC = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss",
           "hours_per_week"]
CATEGORICAL = ["workclass", "education", "marital_status", "occupation",
               "relationship", "race", "sex", "native_country"]
TARGET = "income"

# ------------------------------------------------------------------ 1. load
local_csv = os.path.join(ROOT, "adult_raw.csv")
if not os.path.exists(local_csv):
    urllib.request.urlretrieve(DATA_URL, local_csv)
df = pd.read_csv(local_csv, header=None, names=COLUMNS,
                 skipinitialspace=True, na_values="?")
print("Raw shape:", df.shape)
print("Missing values per column:\n", df.isna().sum()[df.isna().sum() > 0])

# ------------------------------------------------------------ 2. clean data
n_dup = df.duplicated().sum()
df = df.drop_duplicates().reset_index(drop=True)
print(f"Duplicates removed: {n_dup} -> shape {df.shape}")

df[TARGET] = (df[TARGET].str.strip().str.rstrip(".") == ">50K").astype(int)
counts = df[TARGET].value_counts()
print("Class distribution:\n", counts, "\n", (counts / len(df)).round(4))

plt.figure(figsize=(4.5, 3.5))
ax = sns.countplot(x=df[TARGET].map({0: "<=50K", 1: ">50K"}),
                   hue=df[TARGET].map({0: "<=50K", 1: ">50K"}),
                   palette=["#4C78A8", "#F58518"], legend=False)
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
ax.set_title("Target class distribution"); ax.set_xlabel("income")
plt.tight_layout(); plt.savefig(os.path.join(RES, "class_distribution.png"), dpi=150)
plt.close()

# ----------------------------------------------- 3. split (80:20, stratified)
X, y = df.drop(columns=TARGET), df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)
print("Train:", X_train.shape, "Test:", X_test.shape)
print("Train positive rate: %.4f | Test positive rate: %.4f" % (y_train.mean(), y_test.mean()))

# test_data.csv holds raw (un-preprocessed) test rows plus the label
test_out = X_test.copy(); test_out[TARGET] = y_test.values
test_out.to_csv(os.path.join(ROOT, "test_data.csv"), index=False)

# ------------------------------------------- 4. preprocessing (train-fitted)
def make_preprocessor():
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])

# ------------------------------------------------------------- 5. the models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=SEED),
    "kNN": KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1),
    "Naive Bayes": GaussianNB(),
    "Random Forest (Ensemble)": RandomForestClassifier(
        n_estimators=300, max_depth=18, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
}

rows, roc_data, cms = [], {}, {}
for name, clf in models.items():
    pipe = Pipeline([("prep", make_preprocessor()), ("clf", clf)])
    pipe.fit(X_train, y_train)                      # preprocessing fitted on train only
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    rows.append({
        "ML Model Name": name,
        "Accuracy": accuracy_score(y_test, pred),
        "AUC": roc_auc_score(y_test, proba),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "MCC": matthews_corrcoef(y_test, pred),
    })
    roc_data[name] = roc_curve(y_test, proba)
    cms[name] = confusion_matrix(y_test, pred)
    joblib.dump(pipe, os.path.join(
        MODELS_DIR, name.split(" (")[0].lower().replace(" ", "_") + ".joblib"))
    print(f"done: {name}")

res = pd.DataFrame(rows).set_index("ML Model Name")
res.round(4).to_csv(os.path.join(RES, "metrics.csv"))
print("\n", res.round(4).to_string())

# ------------------------------------------------------------ 6. graphs
metrics = list(res.columns)
ax = res[metrics].plot(kind="bar", figsize=(11, 5), width=0.82, colormap="tab10")
ax.set_ylim(0, 1.05); ax.set_ylabel("score"); ax.set_xlabel("")
ax.set_title("All evaluation metrics by model (20 % hold-out set)")
plt.xticks(rotation=15, ha="right"); plt.legend(ncol=6, loc="upper center", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(RES, "metrics_grouped_bar.png"), dpi=150); plt.close()

fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharey=False)
for a, m in zip(axes.ravel(), metrics):
    vals = res[m]
    a.barh(vals.index, vals.values, color=sns.color_palette("tab10", len(vals)))
    a.set_title(m); a.set_xlim(0, 1)
    for i, v in enumerate(vals.values):
        a.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
    if m not in ("Accuracy", "Precision"):
        a.set_yticklabels([])
    a.invert_yaxis()
plt.tight_layout(); plt.savefig(os.path.join(RES, "metrics_per_metric.png"), dpi=150); plt.close()

plt.figure(figsize=(6, 5))
for name, (fpr, tpr, _) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC={res.loc[name, 'AUC']:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=0.8)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("ROC curves"); plt.legend(fontsize=8); plt.tight_layout()
plt.savefig(os.path.join(RES, "roc_curves.png"), dpi=150); plt.close()

fig, axes = plt.subplots(1, 5, figsize=(17, 3.4))
for a, (name, cm) in zip(axes, cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                xticklabels=["<=50K", ">50K"], yticklabels=["<=50K", ">50K"])
    a.set_title(name, fontsize=9); a.set_xlabel("predicted"); a.set_ylabel("actual")
plt.tight_layout(); plt.savefig(os.path.join(RES, "confusion_matrices.png"), dpi=150); plt.close()
print("Winner by MCC:", res["MCC"].idxmax())
