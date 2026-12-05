# Backend (Member 4)

Run from the **repo root**:

```bash
pip install -r backend/requirements.txt   # delegates to the pinned root requirements.txt
uvicorn backend.app:app --reload --port 8000
python -m pytest -q backend
```

Interactive docs: http://localhost:8000/docs

## Endpoints

| Method | Path | Source / Behavior |
|---|---|---|
| GET | `/` | Service metadata |
| GET | `/health` | Always `200`; returns `{"status": "ok", "modelLoaded": bool}` |
| GET | `/model/info` | Active model metadata (`loaded`, `version`, `format`, `source`, `loadedAt`, `featureCount`, `error`) |
| POST | `/model/reload` | Reloads `models/active.json` or base model; requires `X-Admin-Token` matching `BACKEND_ADMIN_TOKEN` (`503` if unset, `401` if wrong) |
| POST | `/predict` | Extracts the 16 M1 features (`features.feature_extractor.extract_features`) and scores via `ModelRegistry`. Returns `503` if model is not loaded. Never uses stubs. |
| POST | `/predict-batch` | Same as `/predict`, up to 100 URLs |
| GET | `/status` (alias `/model-status`) | `ModelRegistry` state (`modelVersion`, `servedVersion`) + `evaluation/results/*` (`lastPipelineVersion`, `versionMismatch`, `dataSource`: `"pipeline_logs"`, `"sample"`, or `"none"`) |
| GET | `/drift/status` (alias `/drift-status`) | `evaluation/results/drift_events.csv` (or empty `"STABLE"` / `"No pipeline run yet"` state when absent) |
| GET | `/drift/history` | `evaluation/results/drift_events.csv` + `adaptation_events.csv` (or `[]` when absent) |
| GET | `/drift/distributions` | `evaluation/results/distributions.json` (or `[]` when absent) |

## Environment Variables

- `MODEL_PATH`: Path to the base XGBoost JSON model. Default: `<repo>/models/xgboost_grouped.json`.
- `BACKEND_ADMIN_TOKEN`: Shared secret required in the `X-Admin-Token` header for `POST /model/reload`. If unset/empty, reload returns `503 "reload disabled"`. Never logged or returned.
- `BACKEND_ALLOW_SAMPLE_DATA`: Set to `1` in local development to allow fallback to `backend/data/*` sample fixtures when `evaluation/results/*` does not exist. Disabled by default (`dataSource: "none"`).

## `models/active.json` Contract (M3 / M5 -> M4)

After a successful adaptation, M5's pipeline writes `models/active.json` **atomically** (write to a temp file in `models/` then `os.replace`) with:

```json
{
  "version": "v2",
  "path": "adapted/model_v2.joblib",
  "format": "joblib",
  "updated_at": "2026-12-06T12:00:00Z"
}
```

- M4 only **reads** `models/active.json` (on startup, on `POST /model/reload`, and automatically when `active.json` mtime changes, checked at most once per second).
- `format` must be `"joblib"` (loaded via `joblib.load`) or `"json"` (loaded via `xgb.XGBClassifier().load_model`).
- Loaded models are validated to have `feature_names_in_ == features.feature_extractor.FEATURE_COLUMNS` (exact names and order) and `1 in classes_` (`0 = legitimate`, `1 = phishing`).
- **Broken `active.json` behavior**:
  - **Running server** (`POST /model/reload` or mtime auto-reload): `ModelRegistry` keeps serving the previously loaded valid model and records the short error in `GET /model/info` (`error` field).
  - **Startup / restart**: `ModelRegistry` fails closed rather than silently downgrading to the base model (`loaded: false`, error recorded in `GET /model/info`), and `/predict` returns `HTTP 503` until `active.json` is fixed or removed.
- **Security notice**: `.joblib` files are Python pickles. `ModelRegistry` rejects absolute paths, `..` traversal, and any path resolving outside `<repo>/models/`. Only trusted artifacts written by the pipeline should be placed in `models/`.

## Examples (`curl`)

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/model/info
curl -s http://127.0.0.1:8000/status

curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.wikipedia.org"}'

curl -s -X POST http://127.0.0.1:8000/model/reload \
  -H "X-Admin-Token: $BACKEND_ADMIN_TOKEN"
```

## Known Limitations & Notes

- **Local demo only:** there is no user authentication or HTTPS. Do not expose the port to a network.
- **Limits:** 300 KB request body, `BACKEND_RATE_LIMIT` POSTs per minute per client (default 600), hosts limited by `BACKEND_ALLOWED_HOSTS`.

- **Dataset path shortcut (M1)**: In the PhiUSIIL training dataset, legitimate rows are almost exclusively bare root domains without paths. As documented in M1's README, the base model (`xgboost_grouped.json`) often scores real-world legitimate URLs containing paths (e.g. `https://github.com/torvalds/linux`) as `PHISHING`.
- **Explanations**: `importance` values are the loaded model's global `feature_importances_` (`explanationSource: "global_feature_importance"`), not per-URL SHAP values. Feature `level` badges (`safe` / `warning` / `high`) are display-only UI hints.
- **Stubs**: `backend/stubs.py` is test-only and is never imported by `services.py` or live endpoints.
- **Safety & Privacy**: Submitted URLs are analysed as text only (never fetched), and logs strip query strings and truncate URLs to 80 characters.
- Keep `backend/schemas.py` in sync with `frontend/lib/types.ts`.
