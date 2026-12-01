from pathlib import Path
import pandas as pd
import xgboost as xgb

from features.feature_extractor import extract_features, FEATURE_COLUMNS

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "xgboost_baseline.json"

model = xgb.XGBClassifier()
model.load_model(str(MODEL_PATH))

# Validate feature names and their order
model_features = list(model.feature_names_in_)

if model_features != FEATURE_COLUMNS:
    raise ValueError(
        "Model features do not match shared FEATURE_COLUMNS."
    )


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
