# Backend (Member 4)

Run from the **repo root**:

    pip install -r backend/requirements.txt
    uvicorn backend.app:app --reload --port 8000
    python -m pytest backend

Interactive docs: http://localhost:8000/docs

## Endpoints
| Method | Path | Source |
|---|---|---|
| POST | /predict | M1 `models.predict.predict_url` (stub fallback) |
| POST | /predict-batch | same, up to 100 URLs |
| GET | /status (alias /model-status) | metrics.json + logs |
| GET | /drift/status (alias /drift-status) | drift_events.csv |
| GET | /drift/history | drift_events.csv + adaptation_events.csv |
| GET | /drift/distributions | distributions.json |

## Data sources
Reads `evaluation/results/*` (written by the M5 pipeline). If a file is missing it
uses the sample copy in `backend/data/`. Remove the samples once the pipeline writes real logs.

Optional extra columns in `drift_events.csv`: `f1`, `affected_features` (separate with `|`).

## Notes
- `/predict` expects `predict_url(url)` to return `{"prediction": "phishing"|"legitimate", "confidence": 0-1}`
  (a `(label, confidence)` tuple also works). If it is missing or raises, the rule-based stub is used
  and results are labelled `explanationSource: "mock"`.
- Feature "importance" values are static heuristic weights until M1 exposes real feature importances.
- Submitted URLs are analysed as text only and never fetched.
- Keep `schemas.py` in sync with `frontend/lib/types.ts`.
