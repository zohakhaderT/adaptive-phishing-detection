# Drift-Aware Adaptive Phishing URL Detection

Detects phishing URLs from lexical and structural URL features with XGBoost, watches the incoming data for drift, and updates the model when drift is found.

> **Read [Limitations](#limitations) before quoting any score.** Drift and analyst labels in the adaptation results are simulated, and the model is not reliable for every kind of URL.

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
python main_pipeline.py                        # real data, does not publish a model
python main_pipeline.py --demo                # synthetic data, not real results
```

Defaults: M2 stream and detector, M3 adaptation in `analyst_verified` mode.

| Option | Values |
|---|---|
| `--strategy` | `static`, `periodic`, `adaptive`, `all` (default) |
| `--drift-kind` | `sudden` (default), `gradual` |
| `--seed` | integer, default 42 |
| `--out-dir` | default `evaluation/results` |
| `--models-dir` | publish adapted models here; experimental, see Limitations (not allowed with `--demo`) |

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
- **Adaptive:** updated only when drift is detected. A simulated analyst reveals the true labels of 25 URLs sampled at random (seeded) from that window. Replay memory is also seeded with 522 labelled rows (261 per class) from M3's development partition, which is separate from the stream.

## Results

Mean ± standard deviation over 5 seeds (0 to 4).

| Drift | Strategy | Macro F1 | Phishing recall | Precision | Stream labels used |
|---|---|---|---|---|---|
| Sudden | Static | 0.573 ± 0.001 | 0.979 | 0.483 | 0 |
| Sudden | Periodic | 0.787 ± 0.003 | 0.975 | 0.651 | 3000 |
| Sudden | Adaptive | **0.928 ± 0.007** | 0.972 | 0.866 | 25 |
| Gradual | Static | 0.680 ± 0.002 | 0.967 | 0.551 | 0 |
| Gradual | Periodic | 0.884 ± 0.002 | 0.973 | 0.786 | 3000 |
| Gradual | Adaptive | **0.957 ± 0.014** | 0.966 | 0.932 | about 95 |

- Adaptive scored higher than periodic in all 5 seeds, for both drift types.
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

### Cross-domain performance of the base model

The base model was retrained with varied URL formats and extra sources. On registered domains not used in training (64,356 URLs):

| Model | Genuine URLs wrongly flagged | Phishing recall | Accuracy |
|---|---|---|---|
| Previous | 39.4% | 99.0% | 71.2% |
| **Current (16 features)** | **3.7%** | 92.6% | 95.3% |

- The gain in false alarms costs phishing recall: about 7 in 100 phishing URLs are missed, against 1 before.
- The overall figure is helped by the easier PhiUSIIL URLs. On URL-Phish alone, about 8% of genuine URLs are still flagged.
- False alarms are higher for genuine URLs with a path (about 9%) or a query or fragment (about 25%). `https://github.com/torvalds/linux` is still flagged.
- URL-Phish was used partly in training (other domains), so it is not a fully independent dataset.
- Results by website category (banking, education, government and so on) have **not** been evaluated. Do not claim the model works for all domains.

Numbers are in `evaluation/m1_experiment_results.json`. `evaluation/M1_REVIEWER_INVESTIGATION.md` describes the previous model.

### Drift on a second real source

`python experiments/real_source_drift.py` compares 500-URL windows with the PhiUSIIL training data.

| URL-Phish windows that raise an alarm | Natural class mix | Matched class mix |
|---|---|---|
| URLs as written | 100% | 98% |
| Scheme, `www.` and trailing slash removed | 2% | 48% |

PhiUSIIL control windows raised no alarm. Much of the difference between the two sources is URL formatting. See `docs/member2_drift_detection.md`.

### The experiment is a simulation

- Drift is created by adding random offsets to feature values. It is not taken from real phishing campaigns.
- This is a prequential (test-then-train) simulation of feature (covariate) drift. The detector compares input distributions only; it does not detect concept drift, and a change in the class mix alone can trigger it.
- Analyst labels are the dataset's own labels, assumed correct and available immediately. No person verified them.
- Five seeds on one dataset is a small sample.
- The stream comes from the grouped test split. Each window is scored before any of its labels are used for adaptation, but after that, those labels do enter replay. The stream is therefore not an untouched final test set.

### Adaptation

- Results use `analyst_verified` mode. Label-free (`pseudo`) mode is not recommended: its training labels come from the model's own predictions, which are unreliable under drift.
- M3's validation gate is off by default and was not used for the results table above. With `M3_VALIDATE=1` and `--model data/validation/baseline_validation_safe.joblib` (a previous-style model), sudden-drift adaptive macro F1 averaged 0.933 over seeds 0 to 4. The drift validation set uses the same shift function as the stream, so this is optimistic about unknown drift.
- **Adapted models are experimental and must not be used for live scanning.** Adaptation trains on old-style replay data, so the adapted model falls back to the format shortcut: at seed 42 it called `https://www.google.com/` phishing, and `https://www.paypa1-secure.com` and `https://www.sbi-kyc-update.in` legitimate. The gate does not test for this.
- On the clean (undrifted) grouped test split, the adapted model (seed 42) scored macro F1 0.9939 against 0.9730 for the base model. This split has the same narrow URL format as the old data, so it does not show the problem above.
- Giving periodic retraining the same 522 seed rows (`--periodic-seed`) barely changed it at seed 42: macro F1 0.7900 against 0.7894.

### Data and evaluation

- Some identical feature vectors carry both labels.
- The grouped split prevents identical feature vectors appearing in both train and test. It is not a split by domain or by time.

## Data and models

`data/processed/features.csv` has the 16 features, `label` (raw convention) and `url`. The URL is not a model input. Row `i` matches row `i` in `evaluation/split_indices.csv`.

> The `url` column contains real phishing URLs from the dataset. Do not open them.

The committed model files are the reference. **Do not retrain unless you mean to replace them.**

The current base model (`models/xgboost_grouped.json` and `.joblib`) is the 16-feature candidate from `python -m models.train_m1_experiment`, which writes to `models/candidate/`. That script compares against the production model, so running it again now overwrites `evaluation/m1_experiment_results.json` with a comparison of the current model against itself.

`python -m models.train` overwrites the production model with the **previous** approach. Do not run it unless you mean to go back.

To rebuild `features.csv`, download `PhiUSIIL_Phishing_URL_Dataset.csv` from the UCI Machine Learning Repository into `data/raw/` (SHA-256 `a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6`) and run `python -m features.build_features`.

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
