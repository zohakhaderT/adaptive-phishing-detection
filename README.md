# Drift-Aware Adaptive Phishing URL Detection

Detects phishing URLs from lexical and structural URL features with XGBoost, watches the incoming data for drift, and updates the model when drift is found.

> **Read [Limitations](#limitations) before quoting any score.** The results come from simulated drift and simulated analyst labels, and the base model has learned a shortcut in the dataset.

## How it works

For each window of URLs, the pipeline:

1. predicts with the current model;
2. checks for drift (Population Stability Index, PSI);
3. if drift is found, updates the model using a few verified labels plus replay memory;
4. publishes the updated model for the backend (when `--models-dir` is set).

| Part | Folder | Member |
|---|---|---|
| Data, features, base model | `features/`, `models/` | M1 |
| Drift stream and detection | `drift/` | M2 |
| Adaptation and replay | `adaptation/` | M3 |
| API and web interface | `backend/`, `frontend/` | M4 |
| Pipeline, logging, comparison | `main_pipeline.py`, `integration/`, `evaluation/` | M5 |

## Setup

Tested with Python 3.13. Run all commands from the repository root.

```bash
python -m venv .venv
# Windows:     .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

On Windows, if activation is blocked, first run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

## Run the pipeline

```bash
python main_pipeline.py --models-dir models   # real data, publishes the adapted model
python main_pipeline.py --demo                # synthetic data, not real results
```

Defaults: M2 stream and detector, M3 adaptation in `analyst_verified` mode.

| Option | Values |
|---|---|
| `--strategy` | `static`, `periodic`, `adaptive`, `all` (default) |
| `--drift-kind` | `sudden` (default), `gradual` |
| `--seed` | integer, default 42 |
| `--out-dir` | default `evaluation/results` |
| `--models-dir` | publish adapted models here (not allowed with `--demo`) |

Results are written to `evaluation/results/`: `comparison.md`, `comparison.csv`, and drift and adaptation logs.

## Run the backend and web interface

```bash
uvicorn backend.app:app --port 8000
```

- API docs: <http://localhost:8000/docs>
- Active model: <http://localhost:8000/model/info>

The backend serves `models/active.json` if it exists, otherwise the base model `models/xgboost_grouped.json`. It reloads a changed `active.json` on the next prediction request. See [backend/README.md](backend/README.md).

In a second terminal (needs Node.js):

```bash
cd frontend
cp .env.local.example .env.local
npm install
npm run dev                     # http://localhost:3000
```

The web app has three pages connected to the API: Dashboard, URL Scanner and Drift Monitoring.

## Experiment

- **Data:** PhiUSIIL, 235,795 URLs reduced to 16 features. The stream uses only rows from the grouped test split (56,099 rows).
- **Stream:** 12 windows of 500 URLs. From window 5, a random positive offset is added to six features (URL, hostname and path length; number of digits, hyphens and subdomains) and the result is rounded. With severity 0.8 the offset averages about 0.8 times the feature mean plus one standard deviation. This is not simple multiplication.
- **Static:** never updated.
- **Periodic:** retrained every 4 windows on the labelled URLs of the last 3 windows.
- **Adaptive:** updated only when drift is detected. A simulated analyst reveals the true labels of the 25 most uncertain URLs in that window. Replay memory is also seeded with 522 labelled rows (261 per class) from M3's development partition, which is separate from the stream.

## Results

Mean ± standard deviation over 5 seeds (0 to 4).

| Drift | Strategy | Macro F1 | Phishing recall | Precision | Stream labels used |
|---|---|---|---|---|---|
| Sudden | Static | 0.577 ± 0.003 | 0.997 | 0.487 | 0 |
| Sudden | Periodic | 0.794 ± 0.004 | 0.992 | 0.655 | 3000 |
| Sudden | Adaptive | **0.908 ± 0.021** | 0.990 | 0.818 | 25 |
| Gradual | Static | 0.688 ± 0.003 | 0.996 | 0.557 | 0 |
| Gradual | Periodic | 0.892 ± 0.003 | 0.991 | 0.789 | 3000 |
| Gradual | Adaptive | 0.878 ± 0.061 | 0.991 | 0.775 | about 95 |

- Under sudden drift, adaptive scored higher than periodic in all 5 seeds.
- Under gradual drift, adaptive averaged slightly below periodic and varied much more between seeds (0.79 to 0.96).
- "Stream labels used" does not include the 522 replay seed rows, which only the adaptive strategy gets by default (`--periodic-seed` gives them to periodic too).
- Each adaptive update fits a new model from scratch on the new labels plus up to 500 replay rows. It does not keep the base model's training data.
- Replay memory is deleted and reseeded at the start of every run.

### Reproduce

PowerShell:

```powershell
foreach ($k in "sudden","gradual") { foreach ($s in 0..4) {
  python main_pipeline.py --drift-kind $k --seed $s --out-dir "evaluation/seed_runs/${k}_$s" } }
python evaluation/summarise_seeds.py
```

## Limitations

### The base model learned a dataset shortcut
**External test (URL-Phish, 114,634 URLs after removing URLs already in PhiUSIIL):** the base model flagged 94.0% of legitimate URLs as phishing (phishing recall 98.6%, macro F1 0.187). Every legitimate `http://` URL was flagged. A candidate model trained with extra legitimate URLs still flagged 91.6% and is not used. See `evaluation/M1_REVIEWER_INVESTIGATION.md`.

**Experiment (`python -m models.train_mixed`, not used by the app):** adding LegitPhish and 60% of URL-Phish domains to training lowered false positives on the held-out URL-Phish domains from 94.0% to 8.7%, but phishing recall on the PhiUSIIL test fell from 99.2% to 85.5%. Part of the gain comes from URL formatting (trailing slashes), and many legitimate deep links are still flagged. URL-Phish is no longer an independent test for this candidate.

**Do not quote the 99.6% grouped accuracy as real-world performance.**

- In the dataset, every legitimate URL is an `https://www.<domain>` homepage with no path or query.
- A rule with no model ("legitimate if HTTPS, has a subdomain, and has no path or query") scores 99.32% on the grouped test split, against 99.62% for XGBoost.
- On 8 hand-picked legitimate URLs, the model marked 7 as phishing.
- A real fix needs more varied legitimate URLs and retraining.

Reproduce with `python evaluation/ablation_path_features.py`.

### The experiment is a simulation

- Drift is created by adding random offsets to feature values. It is not taken from real phishing campaigns.
- This is a prequential (test-then-train) simulation of feature (covariate) drift. The detector compares input distributions only; it does not detect concept drift, and a change in the class mix alone can trigger it.
- Analyst labels are the dataset's own labels, assumed correct and available immediately. No person verified them.
- Five seeds on one dataset is a small sample.
- The stream comes from the grouped test split. Each window is scored before any of its labels are used for adaptation, but after that, those labels do enter replay. The stream is therefore not an untouched final test set.

### Adaptation

- Results use `analyst_verified` mode. Label-free (`pseudo`) mode is not recommended: its training labels come from the model's own predictions, which are unreliable under drift.
- M3's validation gate is off by default and was not used for the results table above. With `M3_VALIDATE=1` and `--model data/validation/baseline_validation_safe.joblib`, adaptive macro F1 averaged 0.926 (sudden) and 0.908 (gradual) over seeds 0 to 4, and some gradual updates were rejected. Its validation set uses the same shift function as the stream, so this is optimistic about unknown drift.
- On the clean (undrifted) grouped test split, the model published by `python main_pipeline.py --models-dir models` (seed 42) scored macro F1 0.9939 against 0.9960 for the base model; phishing recall fell from 0.9915 to 0.9852 (`python evaluation/clean_data_check.py`).
- Giving periodic retraining the same 522 seed rows (`--periodic-seed`) barely changed it at seed 42: macro F1 0.7978 against 0.7971.

### Data and evaluation

- Some identical feature vectors carry both labels.
- The grouped split prevents identical feature vectors appearing in both train and test. It is not a split by domain or by time.

## Data and models

`data/processed/features.csv` has the 16 features, `label` (raw convention) and `url`. The URL is not a model input. Row `i` matches row `i` in `evaluation/split_indices.csv`.

> The `url` column contains real phishing URLs from the dataset. Do not open them.

The committed model files are the reference. **Do not retrain unless you mean to replace them:** a rebuild on Linux with Python 3.13 gave different models, with phishing probabilities differing by up to 0.21. The committed models were built on Python 3.14.0.

To rebuild anyway, download `PhiUSIIL_Phishing_URL_Dataset.csv` from the UCI Machine Learning Repository into `data/raw/`. The copy used here has SHA-256 `a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6`. Then run:

```bash
python -m features.build_features
python -m models.train          # overwrites the committed models
```

Tell the team if you do, because the validation and replay files in `data/` would need to be rebuilt too.

## Label convention

| Where | Phishing | Legitimate |
|---|---|---|
| Raw dataset and `features.csv` | 0 | 1 |
| Model, API and pipeline predictions | 1 | 0 |

## Inference from Python

- `models.predict.predict_url(url)` returns `{"prediction": ..., "confidence": ...}`
- `models.predict.predict_label(urls_or_features, threshold=0.5)` returns `1` for phishing
- `models.predict.predict_proba_phishing(urls_or_features)` returns the phishing probability

## Dataset credit

Additional data in `data/external/`, both CC BY 4.0. Only URLs and labels were extracted.

- LegitPhish (Potpelwar, Kulkarni, Waghmare), legitimate URLs used for augmentation: https://doi.org/10.17632/hx4m73v2sf.2
- URL-Phish (Tran Cong Hung and others), external test, two rows removed: https://doi.org/10.17632/65z9twcx3r.2

`test_urls.csv` contains real phishing URLs. Do not open them.

This project uses the PhiUSIIL Phishing URL (Website) dataset by Arvind Prasad and Shalini Chandra, from the UCI Machine Learning Repository, licensed under CC BY 4.0. Features were extracted from its URLs.

- Source: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- DOI: https://doi.org/10.1016/j.cose.2023.103545
- License: https://creativecommons.org/licenses/by/4.0/
