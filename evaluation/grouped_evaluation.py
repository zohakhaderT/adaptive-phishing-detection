
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import (
    GroupShuffleSplit,
    train_test_split,
)
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from xgboost import XGBClassifier


# Resolve paths from the repository structure
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "processed" / "features.csv"
EVALUATION_DIR = PROJECT_DIR / "evaluation"
MODEL_DIR = PROJECT_DIR / "models"

EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

FEATURE_COLUMNS = [col for col in df.columns if col != "label"]

X = df[FEATURE_COLUMNS]
# Raw PhiUSIIL dataset: 0 = Phishing, 1 = Legitimate.
# Project model convention: 0 = Legitimate, 1 = Phishing.
y = (df["label"] == 0).astype(int)


def _phishing_class_index(model):
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Model classes_ does not contain phishing class 1.")
    return classes.index(1)

# Same XGBoost parameters for both evaluations
MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1,
}


# 1. Original stratified random-split baseline
X_train_base, X_test_base, y_train_base, y_test_base = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
)

baseline_model = XGBClassifier(**MODEL_PARAMS)
baseline_model.fit(X_train_base, y_train_base)

baseline_predictions = baseline_model.predict(X_test_base)
baseline_probabilities = baseline_model.predict_proba(
    X_test_base
)[:, _phishing_class_index(baseline_model)]

baseline_accuracy = accuracy_score(
    y_test_base, baseline_predictions
)
baseline_auc = roc_auc_score(
    y_test_base, baseline_probabilities
)


# 2. Grouped evaluation
groups = pd.factorize(pd.MultiIndex.from_frame(X))[0]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42,
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

grouped_model = XGBClassifier(**MODEL_PARAMS)
grouped_model.fit(X_train, y_train)

grouped_predictions = grouped_model.predict(X_test)
grouped_probabilities = grouped_model.predict_proba(X_test)[
    :, _phishing_class_index(grouped_model)
]

grouped_accuracy = accuracy_score(y_test, grouped_predictions)
grouped_auc = roc_auc_score(y_test, grouped_probabilities)
grouped_cm = confusion_matrix(y_test, grouped_predictions, labels=[0, 1])

overlap = len(
    set(groups[train_idx]) & set(groups[test_idx])
)


# 3. Generate comparison report
comparison = pd.DataFrame({
    "Metric": [
        "Training samples",
        "Testing samples",
        "Feature vector overlap",
        "Accuracy",
        "ROC-AUC",
    ],
    "Original baseline": [
        len(X_train_base),
        len(X_test_base),
        "Not checked",
        baseline_accuracy,
        baseline_auc,
    ],
    "Grouped evaluation": [
        len(X_train),
        len(X_test),
        overlap,
        grouped_accuracy,
        grouped_auc,
    ],
})

report_path = EVALUATION_DIR / "baseline_comparison.csv"
comparison.to_csv(report_path, index=False)


# 4. Save grouped model only; preserve baseline model
model_path = MODEL_DIR / "xgboost_grouped.joblib"
joblib.dump(grouped_model, model_path)


# 5. Display results
print("Baseline training samples:", len(X_train_base))
print("Baseline testing samples:", len(X_test_base))
print("Baseline accuracy:", baseline_accuracy)
print("Baseline ROC-AUC:", baseline_auc)

print("\nGrouped training samples:", len(X_train))
print("Grouped testing samples:", len(X_test))
print("Feature vector overlap:", overlap)
print("Grouped accuracy:", grouped_accuracy)
print("Grouped ROC-AUC:", grouped_auc)
print("Grouped confusion matrix (rows/cols: [0=Legitimate, 1=Phishing]):")
print(grouped_cm)

print("\nComparison report saved:", report_path)
print("Grouped model saved:", model_path)
