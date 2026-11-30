import os
import joblib
import pandas as pd

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

DATA_FOLDER = "data/processed"
MODEL_FOLDER = "models"

os.makedirs(MODEL_FOLDER, exist_ok=True)

df = pd.read_csv(os.path.join(DATA_FOLDER, "features.csv"))

feature_columns = [col for col in df.columns if col != "label"]
X = df[feature_columns]

# Dataset label: 0 = phishing, 1 = legitimate.
# Project label: 0 = legitimate, 1 = phishing.
y = (df["label"] == 0).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
phishing_idx = list(model.classes_).index(1)
probabilities = model.predict_proba(X_test)[:, phishing_idx]

print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))
print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Legitimate", "Phishing"],
))
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))

joblib.dump(
    model,
    os.path.join(MODEL_FOLDER, "xgboost_baseline.joblib"),
)
joblib.dump(
    feature_columns,
    os.path.join(MODEL_FOLDER, "feature_columns.joblib"),
)

print("Model and feature columns saved in the models folder.")
