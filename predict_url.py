import os
import pandas as pd
import xgboost as xgb

from features.feature_extractor import extract_features

MODEL_FOLDER = os.path.join(
    "/content/drive/MyDrive/Phishing_Project", "models"
)

MODEL_PATH = os.path.join(
    MODEL_FOLDER, "xgboost_baseline.json"
)

FEATURE_COLUMNS_PATH = os.path.join(
    MODEL_FOLDER, "feature_columns.joblib"
)

FEATURE_COLUMNS = __import__("joblib").load(FEATURE_COLUMNS_PATH)

model = xgb.XGBClassifier()
model.load_model(MODEL_PATH)


def predict_url(url):
    features = extract_features(url)

    input_df = pd.DataFrame(
        [[features[col] for col in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]

    return {
        "url": url,
        "prediction": "PHISHING" if prediction == 1 else "LEGITIMATE",
        "model_confidence": round(
            float(probabilities[prediction]) * 100, 2
        )
    }


if __name__ == "__main__":
    url = input("Enter a URL to check: ").strip()

    if url:
        print(predict_url(url))
    else:
        print("Please enter a URL.")
