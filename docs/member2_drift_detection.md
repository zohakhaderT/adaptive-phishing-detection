# Member 2: Drift Detection Module — Methodology, Theory & Evaluation

## 1. Executive Summary & Objective

In modern web security environments, malicious URL generation patterns are inherently non-stationary. Attackers continuously alter lexical signatures, exploit novel top-level domains, obfuscate query strings, and vary path depths to evade static detection heuristics and machine-learning models.

This module delivers the **Drift Detection Engine** for the Adaptive Phishing URL Detection project (Member 2 responsibility). The primary objectives are:
1. Provide an unsupervised, statistically grounded drift detector using the **Population Stability Index (PSI)**.
2. Monitor multi-dimensional lexical URL feature distributions over streaming evaluation windows.
3. Quantify individual per-feature distribution shifts as well as global aggregate drift scores.
4. Support controlled, reproducible stream simulations (stationary, sudden, gradual, recurring) to evaluate drift sensitivity without conflating static dataset order with temporal reality.
5. Provide a separate, configurable real-dataset validation workflow (`experiments/validate_phiusiil_drift.py`) adhering to pure URL lexical feature schemas.
6. Provide quantitative benchmarking (Detection Rate, False Alarm Rate, Multi-Episode Detection Delay, Threshold Sensitivity) accompanied by publication-quality visual diagnostics.

---

## 2. Mathematical Methodology: Population Stability Index (PSI)

### 2.1 Theoretical Formulation & Relation to Jeffreys Divergence
The Population Stability Index (PSI) is calculated from differences in binned empirical probability distributions. Formally, standard PSI is mathematically equivalent to the **Jeffreys divergence** (the symmetric sum of Kullback-Leibler divergences in both forward and reverse directions) evaluated over discrete probability mass vectors:

$$J(P, Q) = D_{\text{KL}}(Q \parallel P) + D_{\text{KL}}(P \parallel Q)$$

$$\text{PSI}(P, Q) = \sum_{b=1}^{B} \left( Q(b) - P(b) \right) \ln\left(\frac{Q(b)}{P(b)}\right)$$

Where:
- $P$ represents the discrete probability distribution of the **reference population** ($W_0$, the training or baseline calibration window).
- $Q$ represents the discrete probability distribution of the **current monitoring window** ($W_t$, streaming batch of size $W$).
- $P(b) = \frac{N_{\text{ref}}(b) + \epsilon}{\sum_{k=1}^B N_{\text{ref}}(k) + B\epsilon}$ is the smoothed proportion of samples falling in bin $b$ for the reference dataset.
- $Q(b) = \frac{N_{\text{cur}}(b) + \epsilon}{\sum_{k=1}^B N_{\text{cur}}(k) + B\epsilon}$ is the smoothed proportion of samples falling in bin $b$ for the current stream window.
- $\epsilon > 0$ (default $10^{-6}$) is a Laplace/epsilon-smoothing parameter ensuring mathematical stability, avoiding undefined division by zero, and bounding logarithmic evaluations.

Because each individual term $(Q(b) - P(b)) \ln(Q(b) / P(b)) \ge 0$, the overall metric satisfies $\text{PSI} \ge 0$, with $\text{PSI} = 0$ if and only if $P \equiv Q$.

### 2.2 Binning Procedure & Edge-Case Engineering
Drift detection accuracy hinges upon reliable probability estimation. Our implementation dynamically applies differentiated binning schemes:

1. **Discrete & Low-Cardinality Features ($|\text{unique}| \le 10$):**
   - Applied to binary indicators (`uses_https`, `has_ip_address`, `has_suspicious_keyword`) and small integer counts.
   - Bins correspond directly to the unique values observed in the reference set.
   - An additional $(K+1)$-th reservoir bin captures unseen/novel categories appearing in the streaming window, preventing silent exceptions.

2. **Continuous & High-Cardinality Features:**
   - Reference-derived empirical quantile binning ($B=10$, configurable).
   - All internal bin edges are derived **exclusively** from the reference dataset $W_0$ and stored as fixed boundaries $[-\infty, e_1, e_2, \dots, e_{B-1}, +\infty]$.
   - **Quantile Collapse Prevention:** In zero-inflated or heavily tied features (e.g., `num_at_symbols`, `num_percent_symbols`), standard quantiles collapse into identical cut-points. The algorithm filters duplicate internal edges. If all internal edges collapse, it smoothly falls back to uniform range partitioning or categorical mode.

3. **Missing-Value Bucket Handling:**
   - Real-world streaming networks often suffer missing, corrupted, or non-finite tokens (`NaN`, `+inf`, `-inf`).
   - A dedicated missing-value bucket is maintained in the count vectors for both reference and current windows.
   - If both reference and current have matching missing proportions (e.g. 5% missing in both), no artificial drift is introduced ($\text{PSI} \approx 0.0$).
   - If missing-value proportions shift significantly (e.g. 0% in reference jumping to 50% in current due to obfuscation or sensor failure), this divergence is captured as statistically significant feature drift.
   - If a feature becomes entirely missing in a current window, the detector computes the divergence against reference valid bins without crashing.

4. **Constant Feature Invariance:**
   - If a feature exhibits zero variance in both reference and current windows ($\min = \max = c$ and zero missing values), $\text{PSI} \equiv 0.0$ by definition.
   - If a previously constant feature shifts to a new value or distribution, the categorical branch assigns an appropriate divergence score.

### 2.3 Threshold Settings & Aggregate Drift Scoring
The system monitors $M$ agreed URL lexical features $F = \{f_1, f_2, \dots, f_M\}$:

1. **Individual Feature Threshold ($\tau_{\text{feature}} = 0.20$):**
   - A feature $f_j$ is declared "shifted" if $\text{PSI}(f_j) \ge \tau_{\text{feature}}$.
   - Standard empirical rules of thumb from credit risk and streaming literature:
     - $\text{PSI} < 0.10$: Negligible or stable distribution.
     - $0.10 \le \text{PSI} < 0.20$: Moderate distribution shift; monitoring advised.
     - $\text{PSI} \ge 0.20$: Significant distribution drift requiring attention.

2. **Aggregate Drift Threshold ($\tau_{\text{drift}} = 0.25$):**
   - Determines whether a system-level adaptation/retraining alert is fired.
   - **Configurable Nature:** Neither $0.20$ nor $0.25$ should be viewed as universally optimal constants; they represent defensible experimental defaults that require empirical calibration based on enterprise false alarm tolerance and threat environment.

3. **Supported Aggregation Methods:**
   - **Fraction Shifted (`fraction_shifted`, Default):**
     $$\text{Score}_{\text{frac}} = \frac{1}{M} \sum_{j=1}^M \mathbb{I}(\text{PSI}(f_j) \ge \tau_{\text{feature}})$$
     Measures the proportion of monitored features exhibiting significant drift. A drift alert is triggered when $\text{Score}_{\text{frac}} \ge \tau_{\text{drift}}$.
   - **Mean PSI (`mean`):**
     $$\text{Score}_{\text{mean}} = \frac{1}{M} \sum_{j=1}^M \text{PSI}(f_j)$$
     Averages PSI across all monitored features; triggers alert when $\text{Score}_{\text{mean}} \ge \tau_{\text{drift}}$.
   - **Max PSI (`max`):**
     $$\text{Score}_{\text{max}} = \max_{j \in \{1,\dots,M\}} \text{PSI}(f_j)$$
     Triggers an alert if even a single feature undergoes extreme distribution shift.

---

## 3. Critical Research Principles & Distinctions

### 3.1 Feature Drift vs. Concept Drift
A cornerstone of this research is the rigorous mathematical separation between **Feature Distribution Drift** and **Concept Drift**:

```
Feature Distribution Shift (Covariate Shift):
    P_t(X) ≠ P_0(X), while P(Y | X) may remain stationary.
    Monitored by PSI directly in an unsupervised manner (labels Y excluded).

Concept Drift:
    P_t(Y | X) ≠ P_0(Y | X).
    Changes the fundamental relationship between URL features X and class labels Y.
```

- **Unsupervised Monitoring in Network Gateways:** In high-throughput network proxies, URLs arrive at thousands of requests per second. True ground-truth security labels ($Y \in \{0, 1\}$) are unavailable or delayed by days or weeks (awaiting threat intelligence feeds, manual sandbox detonations, or abuse reports). PSI provides real-time warning that incoming traffic no longer matches the training distribution $P(X)$.
- **PSI Alone Does Not Establish Performance Degradation:** An alert indicates that feature statistics have shifted. However, unsupervised PSI cannot establish whether the downstream classifier's decision boundary has degraded. A shift in $P(X)$ could represent benign infrastructural changes (e.g. enterprise migration to new CDN paths) or novel adversarial obfuscation. Downstream verification (handled by Member 3's verification gate) is required to establish whether classifier retraining is necessary.
- **Clarification on Online Learning:** The project framework triggers selective retraining when drift occurs. The drift detector itself does **not** perform true online incremental gradient learning; it functions as an unsupervised change-point detector that signals the downstream adaptation controller (Member 3).

### 3.2 Non-Temporal Data Realism & Synthetic vs. Real Experiments
Static tabular datasets (e.g., PhiUSIIL) lack authentic, immutable chronological timestamps.
> [!IMPORTANT]
> **Scientific Integrity Requirement:** Random row shuffling or arbitrary sequential row slicing does **not** represent authentic temporal evolution. Claiming that static row index corresponds to chronological time is scientifically invalid.

To maintain research rigor, Member 2 separates experiments into two distinct paradigms:
1. **Controlled Drift Benchmarks (`experiments/simulate_drift.py`):**
   Parameterized, reproducible distribution mixtures (stationary, sudden, gradual, recurring) where ground-truth shift parameters (onset window, mixture ratio, perturbed dimensions) are mathematically known. This allows rigorous measurement of Detection Delay, False Alarm Rate, and True Positive Rate.
2. **Real-Dataset Validation (`experiments/validate_phiusiil_drift.py`):**
   Applies controlled shifts directly to real URL feature samples from the PhiUSIIL dataset, testing detector sensitivity on empirical feature correlation structures without inventing timestamps or claiming unverified temporal evolution.

### 3.3 Data Leakage Prevention
- Bin edges $[e_1, \dots, e_{B-1}]$ are derived solely from reference data ($W_0$).
- Stream windows ($W_t$) are evaluated strictly in forward chronological order without back-propagating future statistics or looking ahead.
- Labels are completely withheld from the drift detection pipeline.

---

## 4. Controlled Stream Simulation Scenarios

The enhanced `stream_generator.py` and `simulate_drift.py` support four controlled stream regimes:

| Scenario | Distribution Behavior | Ground Truth Description | Primary Benchmark Purpose |
|---|---|---|---|
| **Scenario 1: Stable Baseline** | Stationary: $P_t(X) \equiv P_0(X)$ | No drift throughout all 15 stream windows. | Measures **False Alarm Rate (FAR)** under pure random sampling noise. |
| **Scenario 2: Sudden Shift** | Step Function: $P_t(X) = P_{\text{shift}}(X)$ for $t \ge 6$ | Abrupt lexical evasion shift at Window 6 (e.g. hex-encoding, subdomain bloat). | Measures **Detection Delay** and **True Positive Rate (TPR)** under sudden attacks. |
| **Scenario 3: Gradual Drift** | Mixture: $P_t(X) = (1-\alpha_t)P_0 + \alpha_t P_{\text{shift}}$ | Linear mixture ramp ($\alpha_t \in [0.2, 1.0]$) across Windows 6 through 10. | Evaluates detector responsiveness to progressive phishing campaign rollouts. |
| **Scenario 4: Recurring Shift** | Cyclic Square Wave: Oscillates every 3 windows | Periodic switches between standard campaigns and token-heavy campaigns. | Evaluates detector change-point behavior when distributions revert to baseline and re-trigger. |

---

## 5. Quantitative Evaluation Benchmark Results & Episode Delay Definition

### 5.1 Definition of Detection Delay
Detection delay is defined as the number of streaming windows elapsed between the ground-truth onset window of a drift episode ($W_{\text{onset}}$) and the first drift alert triggered within that episode:

$$\text{Detection Delay} = W_{\text{first\_alert}} - W_{\text{onset}} \quad (W_{\text{first\_alert}} \ge W_{\text{onset}})$$

- Alerts occurring prior to onset ($W < W_{\text{onset}}$) represent false alarms in stationary windows; they are recorded as false positives and do not satisfy detection for the upcoming episode (delays are not clamped to zero).
- In multi-episode recurring scenarios, delay is evaluated independently for each episode, and missed episodes (episodes with zero alerts) are reported explicitly.

### 5.2 Mathematical Handling of Undefined Metrics in Stable Streams
In a purely stationary stream where no positive drift events exist ($N_{\text{drifted}} = 0$) and no false alarms are fired ($N_{\text{alerts}} = 0$):
- **Precision:** $0 / 0$ is mathematically **undefined (`None` / `null` / `"N/A"`)**, not zero.
- **Recall (Detection Rate):** $0 / 0$ is mathematically **undefined (`None` / `null` / `"N/A"`)**, not zero.
- **F1 Score:** The harmonic mean of undefined components is **undefined (`None` / `null` / `"N/A"`)**.
- **False Alarm Rate:** $0 / N_{\text{stable}} = 0.0000$ (well-defined and zero).
Reporting undefined metrics as `0.0` would falsely indicate total model failure when in fact zero false alarms occurred.

### 5.3 Quantitative Performance Summary

The benchmark was executed using `experiments/evaluate_drift.py` on 15 sliding windows of size $W=500$ across all four scenarios with standard thresholds ($\tau_{\text{feature}} = 0.20$, $\tau_{\text{drift}} = 0.25$):

| Scenario | Windows Evaluated | True Positives (TP) | False Positives (FP) | Detection Rate (TPR) | False Alarm Rate (FAR) | Detection Delay | Precision | F1 Score |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Stable (Baseline)** | 15 | 0 | 0 | **N/A** | **0.0000** | N/A | **N/A** | **N/A** |
| **Sudden Shift** | 15 | 10 | 0 | **1.0000** | **0.0000** | **0 windows** | **1.0000** | **1.0000** |
| **Gradual Shift** | 15 | 10 | 0 | **1.0000** | **0.0000** | **0 windows** | **1.0000** | **1.0000** |
| **Recurring Shift** | 15 | 6 | 0 | **1.0000** | **0.0000** | **0 windows** (Mean) | **1.0000** | **1.0000** |

---

## 6. Generated Visual Artifacts

The evaluation pipeline produces three visual figures saved in `evaluation/results/`:

1. **`drift_trajectory_comparison.png`:**
   A 4-panel comparison illustrating window-by-window aggregate drift scores, mean feature PSI, drift decision thresholds, and triggered alerts against ground truth regions.

2. **`feature_psi_heatmap.png`:**
   A temporal heatmap displaying the magnitude of PSI across all 16 monitored lexical features over streaming windows, highlighting the precise lexical drivers of each drift event.

3. **`threshold_sensitivity.png`:**
   Sensitivity curves demonstrating the trade-offs between $\tau_{\text{feature}}$ and $\tau_{\text{drift}}$ with respect to False Alarm Rate, Detection Delay, and F1 Score.

---

## 7. Assumptions, Operational Boundaries & Limitations

1. **Window Size Trade-Off ($W$):**
   - Small windows ($W < 200$) increase variance in quantile estimation, potentially elevating false alarm rates.
   - Large windows ($W > 2000$) smooth out subtle drifts and introduce latency into detection delay.
   - Recommended operational default: $W \in [500, 1000]$.

2. **Unsupervised Nature:**
   - PSI detects changes in feature space $P(X)$, not label space $P(Y \mid X)$. A legitimate infrastructure change (e.g., enterprise migration to longer domain names or new content delivery networks) will trigger feature drift. Downstream integration with Member 3's verification gate is required to confirm whether retrained classifiers need promotion.

3. **Threshold Calibration:**
   - Standard empirical rules of thumb ($\text{PSI} < 0.10$: stable; $0.10 \le \text{PSI} < 0.20$: moderate shift; $\text{PSI} \ge 0.20$: significant shift) are adopted as default, but should be calibrated against domain-specific network baselines.
