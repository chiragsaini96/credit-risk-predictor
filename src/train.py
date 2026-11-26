import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

data_file = "data/german_credit.csv"

# load dataset locally if already downloaded, else fetch from openml
if os.path.exists(data_file):
    df = pd.read_csv(data_file)
else:
    print("Downloading dataset...")
    raw = fetch_openml(name="credit-g", version=1, as_frame=True, parser="auto")
    df = raw.frame
    df.to_csv(data_file, index=False)

num_cols = ["age", "credit_amount", "duration", "existing_credits"]
cat_cols = ["checking_status", "credit_history", "purpose", "savings_status", "employment"]

X = df[num_cols + cat_cols].copy()
for c in cat_cols:
    X[c] = X[c].astype(str)

# 1 = bad credit (default risk), 0 = good credit
y = (df["class"].astype(str) == "bad").astype(int)

cat_options = {c: sorted(X[c].unique().tolist()) for c in cat_cols}

# class distribution plot
plt.figure(figsize=(6, 4))
counts = y.value_counts().sort_index()
bars = plt.bar(["Good Credit", "Bad Credit"], counts.values, color=["#2ecc71", "#e74c3c"])
plt.title("Class Distribution (German Credit Data)")
plt.ylabel("Applicants")
for b in bars:
    plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 10, str(int(b.get_height())), ha="center")
plt.tight_layout()
plt.savefig("plots/target_distribution.png", dpi=150)
plt.close()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# preprocessing pipeline
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
roc_data = {}

best_name = None
best_auc = 0.0
best_model = None
best_cm = None

for name, clf in models.items():
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])

    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc)

    results[name] = {
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1_score": round(f1 * 100, 2),
        "roc_auc": round(auc * 100, 2),
        "cv_roc_auc": round(cv_auc * 100, 2),
    }

    print(f"\nModel: {name}")
    print(f"CV ROC-AUC: {cv_auc*100:.2f}% | Test ROC-AUC: {auc*100:.2f}% | Accuracy: {acc*100:.2f}%")
    print("Confusion Matrix:\n", cm)
    print(classification_report(y_test, y_pred, target_names=["Good", "Default"]))

    if auc > best_auc:
        best_auc = auc
        best_name = name
        best_model = pipe
        best_cm = cm

# model comparison chart
model_names = list(results.keys())
acc_vals = [results[m]["accuracy"] for m in model_names]
auc_vals = [results[m]["roc_auc"] for m in model_names]

x_idx = np.arange(len(model_names))
w = 0.35

plt.figure(figsize=(8, 4.5))
plt.bar(x_idx - w / 2, acc_vals, w, label="Accuracy (%)", color="#3498db")
plt.bar(x_idx + w / 2, auc_vals, w, label="ROC-AUC (%)", color="#9b59b6")
plt.xticks(x_idx, model_names)
plt.ylim(0, 100)
plt.ylabel("Score (%)")
plt.title("Model Comparison")
plt.legend()
for i in range(len(model_names)):
    plt.text(x_idx[i] - w / 2, acc_vals[i] + 1.5, f"{acc_vals[i]}%", ha="center", fontsize=9)
    plt.text(x_idx[i] + w / 2, auc_vals[i] + 1.5, f"{auc_vals[i]}%", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig("plots/model_comparison.png", dpi=150)
plt.close()

# roc curve chart
plt.figure(figsize=(7, 5))
for name, (fpr, tpr, auc_val) in roc_data.items():
    plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.2f})")
plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC = 0.50)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plots/roc_curve.png", dpi=150)
plt.close()

# confusion matrix plot for best model
plt.figure(figsize=(5.5, 4.5))
plt.imshow(best_cm, cmap="Blues")
plt.title(f"Confusion Matrix ({best_name})")
plt.colorbar()
plt.xticks([0, 1], ["Predicted Safe", "Predicted Risk"])
plt.yticks([0, 1], ["Actual Safe", "Actual Risk"])
mid = best_cm.max() / 2.0
for i in range(2):
    for j in range(2):
        color = "white" if best_cm[i, j] > mid else "black"
        plt.text(j, i, str(best_cm[i, j]), ha="center", va="center", color=color, fontsize=13)
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png", dpi=150)
plt.close()

# save best model and metrics for the app
joblib.dump(best_model, "models/best_model.pkl")

summary = {
    "dataset_name": "UCI Statlog German Credit Data",
    "total_records": int(len(df)),
    "train_records": int(len(X_train)),
    "test_records": int(len(X_test)),
    "default_rate_pct": round(float(y.mean()) * 100, 2),
    "best_model": best_name,
    "best_roc_auc": round(best_auc * 100, 2),
    "best_accuracy": results[best_name]["accuracy"],
    "model_results": results,
    "confusion_matrix": best_cm.tolist(),
    "category_options": cat_options,
}

with open("models/metrics.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nBest model saved: {best_name} (ROC-AUC: {best_auc*100:.2f}%)")