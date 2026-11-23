# Adaptive Phishing URL Detection Under Concept Drift Using Drift-Triggered Online Learning and Adversarial Replay

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/release/python-3130/)
[![Framework: FastAPI](https://img.shields.io/badge/Framework-FastAPI-teal.svg)](https://fastapi.tiangolo.com/)
[![ML: XGBoost](https://img.shields.io/badge/ML-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: Pytest](https://img.shields.io/badge/Tests-Passing-brightgreen.svg)](tests/)

> **Academic Project** | Department of Computer Science & Engineering  
> **Institution:** BMS Institute of Technology and Management (BMSIT&M), Bengaluru  
> **Course:** Software Engineering (Continuous Comprehensive Assessment - CCA)  
> **SDG Alignment:** SDG 9 — Industry, Innovation and Infrastructure  

---

## 📌 1. Project Overview

Traditional machine-learning-based phishing URL detectors are trained on historical, stationary datasets. However, adversaries continuously evolve URL syntax, domain registration patterns, and obfuscation strategies. This non-stationarity leads to **distribution shift** and **concept drift**, causing static models to suffer silent performance degradation.

This repository implements an **adaptive phishing URL detection framework** that:
1. Classifies streaming URLs as **Likely Legitimate**, **Likely Phishing**, or **Uncertain / Verification Required**.
2. Monitors incoming feature distributions in sliding windows ($W=500$) using the **Population Stability Index (PSI)** with explicit missing-value tracking.
3. Automatically triggers **selective retraining** when statistically significant aggregate drift occurs (aggregate score $\ge 0.25$, evaluated over features with individual threshold $\tau_{\text{feature}} = 0.20$).
4. Maintains a **stratified replay buffer** of historical hard samples to prevent catastrophic forgetting.
5. Employs an **adversarial URL mutation engine** to proactively bolster classifier resilience against evasive attack patterns.
6. Enforces a **shadow model promotion gate** to guarantee zero-regression hot-swapping in production.

---

## 🏛️ 2. System Architecture

```mermaid
flowchart TD
    Client["Client / Web Gateway"] -->|"Raw URL"| API["FastAPI REST Router"]
    StreamFeed["Evolving Stream Feed"] -->|"Batch Windows"| API
    
    API --> FE["Lexical Feature Extractor"]
    FE --> Inference["Active XGBoost Classifier"]
    Inference --> Decision["3-Way Decision Layer"]
    Decision -->|"Verdict + Confidence"| Client
    
    FE --> Drift["PSI Drift Detector (W=500)"]
    Drift -->|"Aggregate Drift >= 0.25"| Adapt["Adaptation Controller"]
    
    Adapt --> VerificationGate["Ground-Truth Verification Gate"]
    Adapt --> AdvGen["Adversarial URL Mutator"]
    Adapt --> Replay["Stratified Replay Buffer (N=1000)"]
    
    AdvGen -->|"Validated Mutations"| Replay
    Replay -->|"Balanced Retrain Batch"| Retrainer["Selective XGBoost Retrainer"]
    Retrainer -->|"Shadow Model Candidate"| Gate["Promotion Gate (Validation)"]
    Gate -->|"Pass (Zero Regression)"| Inference
```

### 2.1 Drift Detection Thresholds & Aggregation Mechanics (Member 2)

The drift detection module distinguishes between individual feature stability and aggregate system drift:

- **Individual Feature Threshold ($\tau_{\text{feature}} = 0.20$):**
  A feature is declared shifted if its individual PSI score satisfies $\text{PSI}(f_j) \ge 0.20$.
- **Aggregate Drift-Score Threshold ($\tau_{\text{drift}} = 0.25$):**
  Determines whether a system retraining alert is emitted to the adaptation controller.
- **Supported Aggregation Methods:**
  - `fraction_shifted` (default): $\text{Score} = \frac{N_{\text{shifted}}}{M}$. Triggers an alert when $\ge 25\%$ of monitored lexical features exhibit significant individual drift.
  - `mean`: $\text{Score} = \frac{1}{M} \sum_{j=1}^M \text{PSI}(f_j)$. Triggers when the arithmetic mean of all feature PSI scores reaches $\ge 0.25$.
  - `max`: $\text{Score} = \max_{j} \text{PSI}(f_j)$. Triggers if any single monitored feature reaches $\ge 0.25$.

> [!NOTE]
> **Threshold Calibration:** The values $\tau_{\text{feature}} = 0.20$ and $\tau_{\text{drift}} = 0.25$ are configurable experimental defaults derived from empirical risk and stream mining heuristics. They are **not** universally optimal constants and should be calibrated against baseline traffic in specific operational environments. Detailed theory and mathematical derivations are available in [`docs/member2_drift_detection.md`](docs/member2_drift_detection.md).

---

## 👥 3. Team Structure & Responsibilities

| Role | Member | Git Branch | Core Responsibilities |
|---|---|---|---|
| **Member 1** | Person 1 | `member1-data-model` | Dataset curation (PhiUSIIL), lexical feature engineering, domain-grouped splitting, and static baseline XGBoost model. |
| **Member 2** | Person 2 (Zoha) | `member2-drift` | Evolving stream simulator, Population Stability Index (PSI) drift detector, and drift sensitivity benchmarks. |
| **Member 3** | Person 3 | `member3-adaptation` | Stratified replay buffer manager, adversarial URL mutation engine, and selective retraining pipeline. |
| **Member 4** | Person 4 | `member4-backend` | FastAPI application layer, 3-way uncertainty routing, SOC monitoring dashboard, and experimental benchmarking. |

---

## 📁 4. Repository Structure

```
adaptive-phishing-detection/
├── adaptation/                  # WP3: Selective retraining, replay buffer & adversarial generator
│   ├── adversarial_generator.py # Generates validated lexical/structural adversarial URLs
│   ├── model_updater.py         # Retrains XGBoost candidate and enforces promotion gates
│   ├── replay_buffer.py         # Stratified memory ring buffer (capacity 1,000)
│   └── sample_selector.py       # Selects hard negative/positive boundary samples
├── backend/                     # WP4: Application service & API
│   └── app.py                   # FastAPI REST service & 3-way decision layer
├── data/
│   ├── raw/                     # Original benchmark datasets (PhiUSIIL)
│   ├── processed/               # Domain-split feature matrices
│   └── streams/                 # Synthetic stream partitions (reference, stable, shifted)
├── docs/                        # Formal documentation & deliverables
│   ├── member2_drift_detection.md # Comprehensive drift methodology, PSI theory & limits
│   └── SE_CCA_Project_Report.md # Full Software Engineering CCA Team Deliverable
├── drift/                       # WP2: Stream simulation & drift detection
│   ├── drift_detector.py        # Population Stability Index (PSI) computation engine
│   └── stream_generator.py      # Evolving stream generator with controlled distribution shifts
├── evaluation/                  # WP5: Benchmark evaluation & logging
│   ├── logs/                    # Audit logs of drift alerts and retraining events
│   ├── results/                 # Comparative experiment outputs and visual figures
│   └── metrics.py               # Classification, episode-aware drift delay, and performance metrics
├── experiments/                 # Controlled drift experiment scripts
│   ├── simulate_drift.py        # Controlled stream drift simulation scenarios
│   ├── evaluate_drift.py        # Drift evaluation benchmarks & visualization generator
│   └── validate_phiusiil_drift.py # Real-dataset PhiUSIIL drift validation workflow
├── features/                    # WP1: Feature extraction
│   └── feature_extractor.py     # Pure URL lexical and structural feature parser
├── models/                      # WP1: Model training & scoring
│   ├── train.py                 # Baseline XGBoost training script
│   └── predict.py               # Standardized scoring interface
├── tests/                       # Automated test suite (pytest)
│   ├── test_drift_detector.py   # Unit tests for PSI computation & missing buckets
│   ├── test_drift_evaluation.py # Unit tests for multi-episode delay & metrics
│   ├── test_phiusiil_validation.py # Unit tests for PhiUSIIL dataset validation
│   ├── test_pipeline.py         # End-to-end integration tests
│   └── test_stream_generator.py # Stream partitioning & drift mode unit tests
├── run_drift_experiments.py     # Member 2 unified verification & reproduction runner
├── config.yaml                  # Global configuration parameters
├── requirements.txt             # Frozen dependencies
└── README.md                    # Project overview & documentation
```

---

## ⚙️ 5. Installation & Quickstart

### Prerequisites
- Python 3.13.1
- Git

### Setup Virtual Environment
```bash
# Clone the repository
git clone https://github.com/zohakhaderT/adaptive-phishing-detection.git
cd adaptive-phishing-detection

# Create and activate virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running Automated Tests
```bash
pytest tests/ -v
```

### Running Drift Detection Simulations & Evaluation (Member 2)
```bash
# 1. Run all Member 2 automated unit tests (44 tests)
pytest tests/ -v

# 2. Run controlled stream simulations (stable, sudden, gradual, recurring)
python experiments/simulate_drift.py --scenario all

# 3. Run full drift evaluation benchmark and generate visual plots
python experiments/evaluate_drift.py

# 4. Run real-dataset PhiUSIIL validation workflow (configurable path)
python experiments/validate_phiusiil_drift.py --data-path data/raw/PhiUSIIL_Phishing_URL_Dataset.csv

# 5. Or run the entire end-to-end Member 2 verification pipeline in one command
python run_drift_experiments.py
```

### Launching the Backend Service
```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```
Access the interactive Swagger API documentation at: `http://127.0.0.1:8000/docs`

---

## 🔬 6. Experimental Benchmark Configurations

| Experiment | Configuration | Description |
|:---:|---|---|
| **E1** | **Static XGBoost** | Baseline classifier trained once on reference distribution; parameters remain fixed. |
| **E2** | **Periodic Retraining** | Retrained at arbitrary fixed window intervals regardless of distribution stability. |
| **E3** | **PSI-Triggered Retraining** | Retrained selectively only when feature PSI exceeds the drift threshold ($\tau \ge 0.25$). |
| **E4** | **PSI + Replay Buffer** | Drift-triggered retraining incorporating a stratified replay buffer of historical samples. |
| **E5** | **PSI + Replay + Adversarial** | Full framework: drift-triggered retraining with historical replay and synthesized adversarial URLs. |

---

## ⚖️ 7. Ethical Standards & Governance
- **Data Privacy:** Sensitive query tokens (passwords, auth tokens) are stripped before feature computation and logging.
- **Fairness & Unseen Business Domains:** Ambiguous domains are assigned to an *Uncertain / Verification Required* state rather than being blacklisted, preventing damage to legitimate enterprises.
- **Responsible Adversarial Research:** Adversarial generation is strictly confined to defensive testing and internal replay buffers.
- **Full Compliance:** Detailed in [`docs/SE_CCA_Project_Report.md`](docs/SE_CCA_Project_Report.md).

---

## 📜 8. References
1. M. Misiek and T. Hyła, "XGBoost-based URL phishing detection method with cross-dataset validation," *IEEE Access*, 2026.
2. A. Ejaz, A. N. Mian, and S. Manzoor, "Life-long phishing attack detection using continual learning," *Scientific Reports*, 2023.
3. F. Rashid et al., "Phishing URL detection generalisation using unsupervised domain adaptation," *Computer Networks*, 2024.
4. S. Khan, "Human in the loop reinforcement learning framework for adaptive phishing detection," *Information Retrieval Journal*, 2025.
5. S. Agrahari and A. K. Singh, "Concept drift detection in data stream mining: A literature review," *J. King Saud Univ. Comput. Inf. Sci.*, 2022.
