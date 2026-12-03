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
- Training is deterministic (`n_jobs=1`): with the pinned `requirements.txt`, rerunning `python -m models.train` reproduces the committed `.json` models byte-for-byte. `evaluation/environment_versions.txt` is rewritten by the training script, so it always records the library versions that produced the artifacts.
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

### F-02: the model learned a dataset shortcut and scores real legitimate URLs as phishing

**Do not quote the 99.6% grouped accuracy as real-world performance.** Evidence (reproduce with `python evaluation/ablation_path_features.py`; outputs in `evaluation/ablation_results.csv` and `evaluation/probe_urls.csv`):

- In `data/processed/features.csv`, **100% of legitimate rows are `https://www.<domain>` homepages with no path and no query**. 0% of legitimate rows have a path or query, 0% lack a subdomain, and 100% use HTTPS. Phishing rows: 59.9% have a path or query, 13.9% have no subdomain, 48.7% use HTTPS.
- A **no-model rule** ("legitimate iff HTTPS + has subdomain + no path/query") scores **99.32%** on the same grouped test split, versus 99.62% for the XGBoost model. The model has essentially learned this rule.
- On 8 hand-picked legitimate probe URLs, the shipped model scores **7 of 8 as phishing**. The only one it gets right is `https://www.google.com`, which looks like a dataset row. `https://google.com` (no `www`) scores 0.9994, and `https://github.com/torvalds/linux` scores 1.0000. (The probes are hand-written, not an evaluation set.)
- Dropping features does not fix it. Without the path features the model still gets 99.2% and still flags 7/8 probes, because `url_length`, `num_dots` and similar features still encode path and `www`. Dropping eight host- and length-related features gets 94.6% accuracy and 3/8 probes flagged, but the 16-feature schema is shared with M2/M5, and the model has still never seen a legitimate URL with a path, so its behaviour on such URLs is accidental rather than learned.
- A real fix needs new data: legitimate URLs with paths, queries and no `www` (for example sampled from a popular-domains list with real page URLs), then retraining. That is not available in this repository.

**Consequences for integration:** the pipeline, API and drift/adaptation plumbing are valid for testing and demos on PhiUSIIL-style data (`https://www.<domain>` for legitimate, anything else for phishing). Any claim of real-world URL classification quality is not supported by this model.

### Conflicting duplicate feature vectors

The dataset investigation found feature vectors associated with both labels. Grouping identical feature vectors prevents exact-vector overlap between train and test, but it cannot resolve contradictory labels for indistinguishable feature rows. The reported grouped metrics must be interpreted with this limitation; this split is not domain-level or future-time validation.
