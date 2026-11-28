# Drift-Aware Adaptive Phishing URL Detection Framework
## Member 3: Adaptive Learning and Model Adaptation Module

A modular, standalone Python prototype for drift-triggered model adaptation in phishing URL detection.

---

## 1. Project Objective

The overarching research project develops a machine learning system capable of detecting phishing URLs in non-stationary data streams where phishing campaigns evolve over time (concept drift).

The project is divided across four members:
- **Member 1**: Initial classifier and URL feature extraction.
- **Member 2**: Concept drift detection on the streaming URL data.
- **Member 3 (This Module)**: Adaptive learning, informative sample selection, label verification handling, replay buffer management, controlled experimental transformations, and model retraining/versioning.
- **Member 4**: Overall system evaluation, benchmark metrics, and reporting.

---

## 2. Member 3's Scope & Responsibilities

This component receives incoming URL samples after a drift event has been signaled. It is strictly responsible for:
1. **Sample Selection**: Filtering out invalid URLs and selecting uncertain predictions near decision boundaries ($p \approx 0.5$).
2. **Label Verification Enforcement**: Strictly segregating verified from unverified samples. Never guessing or inferring ground truth from uncertainty.
3. **Controlled Experimental Transformations**: Synthesizing safe URL variations (subdomain injection, parameter padding, hyphenation) for robustness analysis.
4. **Replay Buffer Management**: Storing deduplicated, verified samples to prevent catastrophic forgetting.
5. **Model Retraining & Versioning**: Retraining the classifier on verified new and replay samples, creating incremental model versions (`v0`, `v1`, `v2`), and preserving the pristine baseline.
6. **Adaptation Pipeline**: Coordinating the entire workflow cleanly based on the `drift_detected` trigger.

---

## 3. Architecture & Adaptation Workflow

```
Drift Signal (drift_detected: bool from Member 2)
   │
   ├── False ──► Skip update (Model remains unchanged)
   └── True  ──► Incoming URL Stream Window
                    │
                    ▼
          [Sample Selector]
          • Rejects invalid URLs
          • Deduplicates URLs
          • Filters by uncertainty (|p - 0.5| <= threshold)
                    │
                    ▼
          [Label Verification]
          • Verified samples   ──► Eligible for training
          • Unverified samples ──► Stored in Review Queue
                    │
                    ▼
          [Replay Buffer Update]
          • FIFO eviction when capacity exceeded
          • Strict verified-only admission
                    │
                    ▼
          [Model Retraining & Versioning]
          • Retrain estimator (XGBoost / Scikit-Learn)
          • Validate distinct classes & non-empty data
          • Save new version checkpoint (e.g., model_v1.joblib)
          • Preserve baseline model (model_v0.joblib)
                    │
                    ▼
          [Adaptation Report Returned]
```

---

## 4. Folder Structure

```
adaptive-phishing-member3/
│
├── adaptation/
│   ├── __init__.py                # Package exports
│   ├── config.py                 # Central configuration dataclass
│   ├── sample_selector.py         # URL validity, deduplication, and uncertainty filtering
│   ├── verification.py            # Verified/unverified separation and safeguards
│   ├── adversarial_generator.py   # Safe offline experimental transformations
│   ├── replay_buffer.py           # Deduplicated, bounded replay buffer with JSON persistence
│   ├── model_updater.py           # Retraining logic, model versioning, feature placeholder
│   └── adaptation_pipeline.py     # End-to-end drift-triggered coordination
│
├── models/
│   └── README.md                  # Checkpoint storage documentation
│
├── data/
│   └── README.md                  # Replay buffer persistence documentation
│
├── tests/
│   └── test_adaptation.py        # 16 comprehensive unit tests using pytest
│
├── demo.py                        # Runnable demonstration script (Scenarios A, B, C)
├── requirements.txt               # Minimal required dependencies
└── README.md                      # Project documentation
```

---

## 5. Installation

Create a virtual environment (recommended) and install the minimal dependencies:

```bash
# Navigate to the project directory
cd adaptive-phishing-member3

# Install dependencies
pip install -r requirements.txt
```

---

## 6. How to Run the Demonstration

The demonstration uses safe, synthetic URL examples to showcase all three operational scenarios:

```bash
python demo.py
```

### Scenarios Shown:
- **Scenario A**: `drift_detected=False` — pipeline skips adaptation and leaves model untouched.
- **Scenario B**: `drift_detected=True` with verified samples — informative samples selected, replay buffer updated, model retrained, version incremented (`v0` -> `v1`).
- **Scenario C**: `drift_detected=True` with unverified samples — safety check blocks training, queues unverified samples for human/oracle review, prevents model corruption.

---

## 7. How to Run the Tests

Execute the 16 unit tests with `pytest`:

```bash
pytest tests/test_adaptation.py -v
```

All tests run completely offline and require no internet access or external API keys.

---

## 8. Limitations

1. **Placeholder Feature Extractor**: The prototype includes `PlaceholderFeatureExtractor` which extracts basic numeric characteristics or accepts pre-extracted features. It is a testing placeholder and NOT a production URL feature extractor.
2. **Retraining Strategy**: Retraining occurs over the accumulated verified window and replay buffer. Online single-sample incremental learning is not used, ensuring full compatibility with tree-based models like XGBoost.
3. **No External Network / Scraping**: The module operates entirely offline and does not connect to live domains or web services.

---

## 9. Integration Plan with Team Members

When combining all four components into the main repository:

1. **Integrating with Member 1 (Classifier & Feature Extractor)**:
   - Replace `PlaceholderFeatureExtractor` in `model_updater.py` with Member 1's feature extractor function:
     ```python
     features = member1_feature_extractor.extract_features(url)
     ```
   - Initialize `ModelUpdater` with Member 1's trained baseline classifier:
     ```python
     updater = ModelUpdater(base_estimator=member1_initial_model)
     ```

2. **Integrating with Member 2 (Concept Drift Detector)**:
   - Connect Member 2's drift detector output directly to `AdaptationPipeline.run()`:
     ```python
     drift_signal = member2_drift_detector.detect_drift(feature_window)
     report = pipeline.run(incoming_samples, drift_detected=drift_signal.is_drift)
     ```

3. **Integrating with Member 4 (Evaluation & Benchmarks)**:
   - Feed updated model versions from `report['model_version']` / `pipeline.model_updater.model` to Member 4's evaluation module to compute pre-drift vs. post-drift accuracy, F1-score, and recovery latency.
