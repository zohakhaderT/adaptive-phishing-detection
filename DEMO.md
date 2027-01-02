# Demo script

## Before
1. `git pull`, activate `.venv`, `python -m pytest -q`
2. Remove any published model (PowerShell): `if (Test-Path models\active.json) { Remove-Item models\active.json }`, then `python main_pipeline.py` (no `--models-dir`)
3. Terminal 1: `uvicorn backend.app:app --port 8000`
4. Terminal 2: `cd frontend; npm install; npm run dev`

## Show
1. Scan `https://www.google.com/` and `https://www.vtu.ac.in/` (legitimate).
2. Scan `http://paypal-secure-login.example.tk/verify?acc=1` and `https://www.paypa1-secure.com` (phishing).
3. Scan `https://github.com/torvalds/linux`: a false alarm. Explain that links with paths are less reliable.
4. `python main_pipeline.py` (drift at window 5, update).
5. Show `evaluation/m3_runtime/replay.json` (`simulated_analyst`).
6. `python phase3_experiments_v2.py` (gate accepts and rejects; synthetic data).
7. Refresh Dashboard and Drift Monitoring.
8. Show `evaluation/results/comparison.md`.

## Say
- Drift and analyst labels are simulated.
- Do not open any URL from the dataset.
- On unseen domains, wrongly flagged genuine URLs fell from 39% to 4%, while phishing recall fell from 99% to 93%.
- Categories such as banking or education have not been evaluated.
- Adapted models are experimental and are not served by the scanner.
