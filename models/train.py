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

# Project folders
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(
    PROJECT_ROOT, "data", "processed", "features.csv"
)
MODEL_FOLDER = os.path.join(PROJECT_ROOT, "models")

os.makedirs(MODEL_FOLDER, exist_ok=True)

def train_model():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}. "
            "Place features.csv in data/processed/."
        )

    df = pd.read_csv(DATA_FILE)

    if "label" not in df.columns:
        raise ValueError("The dataset must contain a 'label' column.")

    feature_columns = [col for col in df.columns if col != "label"]
    X = df[feature_columns]

    # Original dataset: 0 = phishing, 1 = legitimate.
    # Project convention: 0 = legitimate, 1 = phishing.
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

    print("Training complete. Model files saved in models/.")

if __name__ == "__main__":
    train_model()
