"""Train baseline and grouped XGBoost models and save split indices."""

from __future__ import annotations

from pathlib import Path
import platform
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from xgboost import XGBClassifier

from features.feature_extractor import FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "features.csv"
MODEL_FOLDER = PROJECT_ROOT / "models"
EVALUATION_FOLDER = PROJECT_ROOT / "evaluation"

RANDOM_STATE = 42

MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
    # n_jobs=1 keeps histogram accumulation order fixed, so retraining with the
    # pinned requirements.txt reproduces the committed model files byte-for-byte.
    "n_jobs": 1,
}


def write_environment_versions(path: Path) -> None:
    """Record the exact library versions used to produce the model artifacts."""
    import sklearn
    import xgboost

    lines = [
        "Python ML environment used to produce models/*.json and models/*.joblib",
        f"Python: {platform.python_version()}",
        f"XGBoost: {xgboost.__version__}",
        f"scikit-learn: {sklearn.__version__}",
        f"pandas: {pd.__version__}",
        f"numpy: {np.__version__}",
        f"joblib: {joblib.__version__}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _convert_raw_labels(raw_labels: pd.Series) -> pd.Series:
    """Validate PhiUSIIL labels and convert 0=phishing to model label 1."""
    values = set(raw_labels.dropna().unique().tolist())
    if raw_labels.isna().any() or values != {0, 1}:
        raise ValueError(
            f"Raw labels must contain both 0 and 1 only (0=phishing, 1=legitimate); found {sorted(values)}"
        )
    return (raw_labels == 0).astype(int)


def _phishing_class_index(model: XGBClassifier) -> int:
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Model classes_ does not contain phishing class 1.")
    return classes.index(1)


def _evaluate(name: str, model: XGBClassifier, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    predictions = model.predict(X_test)
    phishing_idx = _phishing_class_index(model)
    probabilities = model.predict_proba(X_test)[:, phishing_idx]

    print(f"\n=== {name} ===")
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))
    print("Classification report:")
    print(classification_report(
        y_test, predictions, labels=[0, 1],
        target_names=["Legitimate", "Phishing"], zero_division=0,
    ))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))


def train_model(data_file: Path = DATA_FILE) -> None:
    if not data_file.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_file}. "
            "Run `python -m features.build_features` first."
        )

    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)
    EVALUATION_FOLDER.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_file)
    if "label" not in df.columns:
        raise ValueError("The dataset must contain a 'label' column.")

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required feature columns: {missing}")

    y = _convert_raw_labels(df["label"])

    X = df.loc[:, FEATURE_COLUMNS].copy()
    for column in FEATURE_COLUMNS:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Feature columns must contain only finite numeric values (no NaN or infinity).")

    # _convert_raw_labels maps raw 0=phishing, 1=legitimate to model 1=phishing, 0=legitimate.

    # 1. Stratified random split (baseline)
    all_idx = np.arange(len(df))
    base_train_idx, base_test_idx = train_test_split(
        all_idx,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    baseline_model = XGBClassifier(**MODEL_PARAMS)
    baseline_model.fit(X.iloc[base_train_idx], y.iloc[base_train_idx])
    _evaluate("Baseline Model", baseline_model, X.iloc[base_test_idx], y.iloc[base_test_idx])

    baseline_model.save_model(str(MODEL_FOLDER / "xgboost_baseline.json"))
    joblib.dump(baseline_model, MODEL_FOLDER / "xgboost_baseline.joblib")

    # 2. Grouped split (grouped by identical feature vectors)
    groups = pd.factorize(pd.MultiIndex.from_frame(X))[0]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    grp_train_idx, grp_test_idx = next(splitter.split(X, y, groups))

    grouped_model = XGBClassifier(**MODEL_PARAMS)
    grouped_model.fit(X.iloc[grp_train_idx], y.iloc[grp_train_idx])
    _evaluate("Grouped Model", grouped_model, X.iloc[grp_test_idx], y.iloc[grp_test_idx])

    grouped_model.save_model(str(MODEL_FOLDER / "xgboost_grouped.json"))
    # Keep joblib artifacts available for adaptation workflows that load sklearn estimators.
    joblib.dump(grouped_model, MODEL_FOLDER / "xgboost_grouped.joblib")
    joblib.dump(list(FEATURE_COLUMNS), MODEL_FOLDER / "feature_columns.joblib")

    # 3. Save split_indices.csv
    baseline_split = np.full(len(df), "train", dtype=object)
    baseline_split[base_test_idx] = "test"
    grouped_split = np.full(len(df), "train", dtype=object)
    grouped_split[grp_test_idx] = "test"

    split_df = pd.DataFrame({
        "row_index": all_idx,
        "baseline_split": baseline_split,
        "grouped_split": grouped_split,
    })
    split_df.to_csv(EVALUATION_FOLDER / "split_indices.csv", index=False)

    write_environment_versions(EVALUATION_FOLDER / "environment_versions.txt")

    print(f"\nTraining complete. Saved JSON models to {MODEL_FOLDER} and split_indices.csv to {EVALUATION_FOLDER}.")


if __name__ == "__main__":
    train_model()
