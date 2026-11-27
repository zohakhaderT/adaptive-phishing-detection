
import os
import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier

PROJECT_DIR = "/content/drive/MyDrive/Phishing_Project"
DATA_PATH = os.path.join(PROJECT_DIR, "features.csv")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")

df = pd.read_csv(DATA_PATH)

FEATURE_COLUMNS = [col for col in df.columns if col != "label"]

X = df[FEATURE_COLUMNS]
y = (df["label"] == 0).astype(int)

# Keep identical feature vectors in the same group
groups = pd.factorize(pd.MultiIndex.from_frame(X))[0]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)
roc_auc = roc_auc_score(y_test, probabilities)

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(
    model,
    os.path.join(MODEL_DIR, "xgboost_grouped.joblib")
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print(
    "Overlapping feature vectors:",
    len(set(groups[train_idx]) & set(groups[test_idx]))
)
print("Accuracy:", accuracy)
print("ROC-AUC:", roc_auc)
print("Grouped model saved successfully.")
