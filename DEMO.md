# Demo script

## Before
1. `git pull`, activate `.venv`, `python -m pytest -q`
2. `python main_pipeline.py --models-dir models`
3. Terminal 1: `uvicorn backend.app:app --port 8000`
4. Terminal 2: `cd frontend; npm install; npm run dev`

## Show
1. Scan `https://www.google.com` (legitimate).
2. Scan `http://paypal-secure-login.example.tk/verify?acc=1` (phishing).
3. Scan `https://github.com/torvalds/linux` and explain the dataset shortcut.
4. `python main_pipeline.py --models-dir models` (drift at window 5, update).
5. Show `evaluation/m3_runtime/replay.json` (`simulated_analyst`).
6. `python phase3_experiments_v2.py` (gate accepts and rejects; synthetic data).
7. Refresh Dashboard and Drift Monitoring.
8. Show `evaluation/results/comparison.md`.

## Say
- Drift and analyst labels are simulated.
- Do not open any URL from the dataset.
- On an independent dataset the model flagged 94% of legitimate URLs. It is a research prototype, not a usable detector.
