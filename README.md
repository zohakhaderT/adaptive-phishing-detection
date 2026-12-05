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

Obtain the raw PhiUSIIL CSV (UCI Machine Learning Repository, "PhiUSIIL Phishing URL Dataset", `PhiUSIIL_Phishing_URL_Dataset.csv`) and place it at `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv` (or `data/raw/urls.csv`). It is not committed. The copy used for the committed artifacts has:

- size 56,854,345 bytes, 235,795 rows (134,850 raw label 1 = legitimate, 100,945 raw label 0 = phishing)
- SHA-256 `a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6`

Check yours with `sha256sum data/raw/PhiUSIIL_Phishing_URL_Dataset.csv` before rebuilding. Then run:

```bash
python -m features.build_features
python -m models.train
```

- `python -m features.build_features` extracts the 16 `FEATURE_COLUMNS` plus `label` and the original `url` into `data/processed/features.csv`.
- `python -m models.train` trains both `models/xgboost_baseline.json` (stratified 80/20 split) and `models/xgboost_grouped.json` (grouped 80/20 split by identical feature vectors) with `random_state=42`, and writes `evaluation/split_indices.csv` (`row_index,baseline_split,grouped_split`). It also saves matching `.joblib` estimator artifacts for adaptation workflows.
- Reproducibility: training uses `random_state=42` and `n_jobs=1`, and `evaluation/environment_versions.txt` records the library versions used. The committed models were built on Python 3.14.0. **Byte-for-byte reproduction of the committed `.json` models is NOT guaranteed.** A rebuild on Linux with Python 3.13.18 and the pinned libraries gave probabilities differing by up to 0.21 from the committed models, and no second-machine reproduction has been done. Treat the committed model files as the reference artifacts and do not retrain unless you intend to replace them (and tell M2-M5 if you do).
- `data/processed/features.csv` has the 16 features, `label` (raw convention) and `url`. The `url` column is not a model input; `models.train` selects `FEATURE_COLUMNS` only. `evaluation/split_indices.csv` row `i` refers to row `i` of this file.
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
- A real fix needs new data: legitimate URLs with paths, queries and no `www` (for example sampled from a popular-domains list with real page URLs), then retraining. That is not available in this repository: the supplied raw PhiUSIIL file contains no legitimate URL with a path or query (0 of 134,850), so **this limitation (T1) remains open**. No domain-grouped evaluation on path-bearing legitimate URLs has been run, and the grouped split above is by identical feature vector, not by domain.

### Validation-set confirmation

The separate 56,099-row M5 validation dataset exhibits the same structural
bias:

- All 34,263 legitimate examples (label 1) have zero path and query length.
- 12,147 of 21,836 phishing examples (label 0) have a non-zero path.
- 1,289 phishing examples have a non-zero query.
- All legitimate examples use HTTPS and have at least one subdomain.

This validation dataset therefore does not establish generalisation to
legitimate URLs containing paths or query parameters. It must not be
presented as evidence that the shortcut has been resolved.

The existing model is retained without retraining. A reliable fix requires
a representative, independently labelled dataset containing diverse
legitimate and phishing URLs.

**Consequences for integration:** the pipeline, API and drift/adaptation plumbing are valid for testing and demos on PhiUSIIL-style data (`https://www.<domain>` for legitimate, anything else for phishing). Any claim of real-world URL classification quality is not supported by this model.

### Conflicting duplicate feature vectors

The dataset investigation found feature vectors associated with both labels. Grouping identical feature vectors prevents exact-vector overlap between train and test, but it cannot resolve contradictory labels for indistinguishable feature rows. The reported grouped metrics must be interpreted with this limitation; this split is not domain-level or future-time validation.

## Dataset Safety Warning

**Warning: This repository contains real phishing URLs for research and educational purposes. Do not open, visit, click, or interact with these URLs.** Treat all URL values in the dataset as untrusted. They are retained for offline analysis and model development only.

## Dataset Attribution and License

This project uses data from the **PhiUSIIL Phishing URL (Website) Dataset** by Arvind Prasad and Shalini Chandra, provided through the UCI Machine Learning Repository.

- **Source:** https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- **Dataset citation:** Prasad, A. & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website) [Dataset].* UCI Machine Learning Repository.
- **DOI:** https://doi.org/10.1016/j.cose.2023.103545
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/

The original dataset is attributed to its authors and source. The dataset is used and redistributed in accordance with its stated license. Please retain this attribution when reusing the dataset.
