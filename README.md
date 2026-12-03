# Adaptive Phishing Detection

URL phishing detection pipeline using lexical/structural URL features and XGBoost, with grouped evaluation and a unified inference API.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Rebuilding Data and Models

Place the raw PhiUSIIL CSV at `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv` (or `data/raw/urls.csv`), then run:

```bash
python -m features.build_features
python -m models.train
```

- `python -m features.build_features` extracts the 16 `FEATURE_COLUMNS` plus `label` (and `url` if present) into `data/processed/features.csv`.
- `python -m models.train` trains both `models/xgboost_baseline.json` (stratified 80/20 split) and `models/xgboost_grouped.json` (grouped 80/20 split by identical feature vectors) with `random_state=42`, and writes `evaluation/split_indices.csv` (`row_index,baseline_split,grouped_split`). It also saves matching `.joblib` estimator artifacts for adaptation workflows.
- The raw label column is validated to contain both values `{0, 1}` only before conversion. Features must be numeric and finite.

## Canonical Inference API (for M3, M4, M5)

All serving uses XGBoost JSON (`models/xgboost_grouped.json` via `save_model`/`load_model`).

- `models.predict.predict_proba_phishing(urls_or_features) -> np.ndarray`: returns `P(phishing)` read via `model.classes_`. Accepts a single URL string, a feature mapping, a `pd.DataFrame`, or an iterable of URLs/feature mappings.
- `models.predict.predict_label(urls_or_features, threshold=0.5) -> np.ndarray`: returns binary labels (`1 = phishing`, `0 = legitimate`).
- `models.predict.predict_url(url) -> dict`: returns `{"prediction": "phishing" | "legitimate", "confidence": float}`.

## Label Convention

- **Raw PhiUSIIL dataset**: `0 = phishing`, `1 = legitimate`
- **Project model convention**: `0 = legitimate`, `1 = phishing` (converted via `y = (df["label"] == 0).astype(int)`)

## Running Tests & Parity Verification

```bash
python -m pytest -q
python evaluation/verify_json_prediction_parity.py
```

## Known Limitations

- **Path-feature shortcut in PhiUSIIL**: In the PhiUSIIL dataset, legitimate rows almost exclusively consist of bare root domains without paths. As a result, the grouped model can score real-world legitimate URLs that contain paths (e.g., `http://google.com/`, `https://github.com/torvalds/linux`) as phishing.
- **Conflicting duplicate feature vectors**: The dataset investigation found feature vectors associated with both labels. Grouping identical feature vectors prevents exact-vector overlap between train and test, but it cannot resolve contradictory labels for indistinguishable feature rows. The reported grouped metrics must be interpreted with this limitation; this split is not domain-level or future-time validation.
