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

### 3.1 Five Distinct Concepts (Scope & Research Integrity)
A cornerstone of this research is keeping five distinct concepts strictly separated in both code and claims:

1. **Synthetic Injected Covariate Shift (`stream_generator.py`, `simulate_drift.py`):**
   Controlled perturbations of $P(X)$ via `synthesize_feature_shift()` or mixtures with an independent `shifted_data` pool. Ground-truth onset windows and shift ratios are known by construction.
2. **Real Chronological Concept Drift (NOT Demonstrated Here):**
   Authentic temporal drift in live traffic where $P_t(Y \mid X) \neq P_0(Y \mid X)$ over real timestamps. Static tabular datasets such as PhiUSIIL lack authentic chronological timestamps; row order must **not** be claimed as genuine temporal evolution.
3. **Unsupervised Distribution Drift Detection (`drift_detector.py`):**
   PSI monitors marginal shifts in $P(X)$ over the 16 canonical URL lexical features (`FEATURE_COLUMNS`), strictly excluding labels (`Y`) and metadata (`source_row_id`).
4. **Model Performance Degradation (Downstream Evaluation):**
   A PSI alert does **not** prove classifier accuracy or F1 has degraded (e.g., benign CDN or URL-length shifts can move $P(X)$ without changing $P(Y \mid X)$). Performance degradation and recovery require downstream labeled verification and evaluation coordinated with Member 3 and Member 5.
5. **Adversarial URL Transformations (Out of Member 2 Scope):**
   Member 3 provides an offline `adversarial_generator.py` transformation utility. Member 2 does **not** implement or claim adversarial replay or adversarial training.

- **Unsupervised Monitoring in Network Gateways:** In high-throughput network proxies, true ground-truth security labels ($Y \in \{0, 1\}$) are unavailable or delayed. PSI provides real-time warning that incoming lexical feature distributions no longer match the reference distribution $P_0(X)$.
- **Clarification on Online Learning:** The drift detector itself does **not** perform incremental gradient learning; it functions as an unsupervised change-point detector that emits structured drift alerts and adaptation-ready window payloads (`window_to_adaptation_payload`) to downstream consumers (Member 3 / Member 5).

### 3.2 Non-Temporal Data Realism & Synthetic vs. Real Experiments
Static tabular datasets (e.g., PhiUSIIL) lack authentic, immutable chronological timestamps.
> [!IMPORTANT]
> **Scientific Integrity Requirement:** Random row shuffling or arbitrary sequential row slicing does **not** represent authentic temporal evolution. Claiming that static row index corresponds to chronological time is scientifically invalid.

To maintain research rigor, Member 2 separates experiments into two distinct paradigms:
1. **Controlled Drift Benchmarks (`experiments/simulate_drift.py`):**
   Parameterized, reproducible distribution mixtures (stationary, sudden, gradual, recurring) where ground-truth shift parameters (onset window, mixture ratio, perturbed dimensions) are mathematically known. This allows rigorous measurement of Detection Delay, False Alarm Rate, and True Positive Rate.
2. **Real-Dataset Validation (`experiments/validate_phiusiil_drift.py`):**
   Applies controlled shifts directly to real URL feature samples from the PhiUSIIL dataset, testing detector sensitivity on empirical feature correlation structures without inventing timestamps or claiming unverified temporal evolution.

### 3.3 Data Leakage Prevention & Split Enforcement
- Bin edges $[e_1, \dots, e_{B-1}]$ are derived solely from reference data ($W_0$).
- Stream windows ($W_t$) are evaluated strictly in forward order without back-propagating future statistics or looking ahead.
- Labels (`label`) and row-tracking metadata (`source_row_id`) are excluded from PSI feature calculations.
- **Held-Out Split Requirement (`experiments/validate_phiusiil_drift.py`):** Because the 235,795-row processed dataset (`data/processed/features.csv`) contains 207,667 exact duplicate feature rows, running drift evaluation on the unsplit dataset leaks Member 1's training rows into the stream. `validate_phiusiil_drift.py` enforces Member 1's `evaluation/split_indices.csv` (supporting M1's `row_index, baseline_split, grouped_split` format via `--split-variant {baseline,grouped}`, defaulting to `grouped`) or explicit `split_indices` / `split_indices_path` to filter strictly to held-out test rows, and refuses to run on `features.csv` if the split file is missing rather than inventing a split. Ambiguous split column combinations raise `ValueError`.

---

## 4. Controlled Stream Simulation, Configuration & Adaptation Contract

### 4.1 Stream Modes & Shift Ratio Calculation
`drift/stream_generator.py` (`generate_stream`) supports four controlled stream modes over windows of size $W$ (default from `config.yaml`: `stream.window_size = 500`):

1. **Stationary (`none`):** Yields original rows sequentially (`window_id`, `start_index`, `end_index`, `data`).
2. **Sudden (`sudden`):** `shift_ratio = 0.0` (`"stable"`) for `window_id < drift_start_window`, then `shift_ratio = 1.0` (`"drifted"`) for `window_id >= drift_start_window`.
3. **Gradual (`gradual`):** `shift_ratio = 0.0` before `drift_start_window`; `shift_ratio = 1.0` at/after `effective_end_window` (`drift_start_window + 4` if omitted); for intermediate transitioning windows, `shift_ratio = (window_id - drift_start_window + 1) / (effective_end_window - drift_start_window + 1)`.
4. **Recurring (`recurring`):** Alternates every `recurrence_period` windows between `"stable"` (`shift_ratio = 0.0`) and `"drifted"` (`shift_ratio = 1.0`).

When `shifted_data is None`, `synthesize_feature_shift()` perturbs default lexical evasion features (`url_length`, `path_length`, `query_length`, `num_dots`, `num_hyphens`, `num_percent_symbols`, `num_query_parameters`, `num_subdomains`) or a user-specified `features_to_shift` list, producing a row-aligned shifted copy. In transitioning windows (`0 < shift_ratio < 1`), baseline rows occupy `[start, start + n_base)` and shifted rows occupy the disjoint complement `[start + n_base, start + window_len)`, guaranteeing each source row appears exactly once without duplication or skipping. When an independent `shifted_data` DataFrame is provided, schema is validated against `data.columns` and shifted rows are drawn sequentially without replacement (raising `ValueError` if shorter than required unless `allow_shifted_replacement=True` is explicitly set).

### 4.2 Configuration Wiring (`config.yaml` & `drift/config.py`)
`drift/config.py` (`load_drift_config`) loads and validates `project.random_seed`, `stream.window_size`, `drift.enabled`, `drift.psi_feature_threshold`, `drift.drift_score_threshold`, `drift.bins`, `drift.epsilon`, `drift.aggregation_method`, and `drift.monitored_features`. Both `detect_drift()`, `generate_stream()`, and the experiment scripts (`experiments/simulate_drift.py`, `experiments/evaluate_drift.py`, `experiments/validate_phiusiil_drift.py`, `experiments/calibrate_drift_thresholds.py`) read from this configuration layer while allowing explicit call-site overrides.

Validation rules enforced by `DriftConfig` and `detect_drift()`:
- **Strict key validation:** Unknown keys in `project` (allowed: `name`, `random_seed`), `stream` (allowed: `window_size`), or `drift` (allowed: `enabled`, `psi_feature_threshold`, `drift_score_threshold`, `bins`, `epsilon`, `aggregation_method`, `monitored_features`) raise `ValueError` so typos such as `drift.psi_feature_treshold` fail fast instead of silently falling back to defaults. Other members' top-level sections in shared `config.yaml` (e.g. `model`, `adaptation`, `replay`) are left untouched.
- **Strictly positive `drift_score_threshold`:** `drift_score_threshold <= 0` is rejected outright (`0.0 < drift_score_threshold <= 1.0`) because `PSI >= 0` implies `drift_score >= 0.0` on every window, which would trigger false drift on 100% of windows.
- **Canonical `monitored_features`:** Must match the 16 canonical `FEATURE_COLUMNS` or an explicit non-empty subset of them; when a subset is used, a warning is logged and `detect_drift()` includes `"monitored_features"` in its returned dict.

### 4.3 Stream-to-Adaptation Interface (`window_to_adaptation_payload`)
`generate_stream` preserves the `"data"` DataFrame key for backward compatibility and also emits `"urls_consistent"` (`bool`) and `"shifted_row_mask"` (`list[bool]`). For downstream adaptation (Member 3 / Member 5), `drift/stream_generator.py` provides `window_to_adaptation_payload(window, ...)` which validates required/allowed window keys and canonical feature dimensions, and emits:
`{"window_id", "start_index", "end_index", "features", "urls", "labels", "drift_type", "shift_ratio", "drift_status", "urls_consistent", "shifted_row_mask"}`.
- **Label Convention (`label_convention`):** Raw PhiUSIIL CSVs encode `0 = phishing, 1 = legitimate`, whereas the project / Member 3 convention encodes `0 = legitimate, 1 = phishing`. `window_to_adaptation_payload` requires label_convention whenever labels exist (no default). "raw_phiusiil" converts labels via (label == 0).astype(int)`. Pass `label_convention="project"` when labels are already in project convention. Labels are validated to contain strictly `{0, 1}` (raising `ValueError` otherwise), or `None` for unlabeled streams.
- **URL Consistency (`urls_consistent`, `shifted_row_mask`):** When `generate_stream` applies `synthesize_feature_shift()` (`shifted_data=None`), the stored feature columns are perturbed while original `url` strings remain unchanged, so re-extracting features from `url` disagrees with stored features on 100% of shifted rows. To prevent downstream callers from treating mismatched URLs as feature-consistent, `urls_consistent` is set to `False` and `window_to_adaptation_payload` sets `urls=None` by default unless `keep_urls_for_shifted=True` is passed (in which case `urls_consistent` remains `False`). Unlabeled/URL-less streams yield `labels=None` / `urls=None`, and URLs are never fabricated from feature vectors.

| Scenario | Distribution Behavior | Ground Truth Description | Primary Benchmark Purpose |
|---|---|---|---|
| **Scenario 1: Stable Baseline** | Stationary: $P_t(X) \equiv P_0(X)$ | No drift throughout all 15 stream windows. | Measures **False Alarm Rate (FAR)** under pure random sampling noise. |
| **Scenario 2: Sudden Shift** | Step Function: $P_t(X) = P_{\text{shift}}(X)$ for $t \ge 6$ | Abrupt lexical evasion shift at Window 6. | Measures **Detection Delay** and **True Positive Rate (TPR)** under sudden shift. |
| **Scenario 3: Gradual Drift** | Mixture: $P_t(X) = (1-\alpha_t)P_0 + \alpha_t P_{\text{shift}}$ | Linear mixture ramp across Windows 6 through 9, full shift from Window 10. | Evaluates detector responsiveness to progressive shift ramps. |
| **Scenario 4: Recurring Shift** | Cyclic Square Wave: Oscillates every 3 windows | Switches between baseline (W1–3, W7–9, W13–15) and shifted (W4–6, W10–12). | Evaluates multi-episode delay and missed-episode tracking. |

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

3. **Threshold Calibration & the 4-of-16 Rule (F-29):**
   - Standard empirical rules of thumb ($\text{PSI} < 0.10$: stable; $0.10 \le \text{PSI} < 0.20$: moderate shift; $\text{PSI} \ge 0.20$: significant shift) are adopted as default, but should be calibrated against domain-specific network baselines.
   - **The 4-of-16 Rule:** With `aggregation_method="fraction_shifted"` and `drift_score_threshold=0.25` over the 16 canonical features, an alert requires $\lceil 0.25 \times 16 \rceil = 4$ monitored features to exceed `psi_feature_threshold=0.20`. Consequently, a strong attack that shifts only 1–3 lexical features (e.g., `url_length`, `path_length`, `num_digits`) yields `drift_score = 3/16 = 0.1875 < 0.25` and is missed unless a 4th feature crosses `0.20`.
   - **Zero-Inflated / Heavy-Tailed `query_length` False Alarms:** On PhiUSIIL, `query_length` is ~97.4% zeros and heavy-tailed (max up to 515). With a small reference window (`ref_size=500`), if `unique_ref <= 10`, `_feature_psi` enters the categorical branch where any unseen positive query length falls into the empty-reference `unseen_cur_count` bin (smoothed only by `epsilon=1e-6`), producing high PSI (`mean_psi = 0.4763`, firing in 96/96 windows on unshuffled grouped test). If `unique_ref > 10`, all 10 deciles (`0%..90%`) collapse to `0.0`, triggering the uniform-width fallback over `[0, max]` where sparse/empty upper tail bins (`[494, 3, 0, 0, 2, 0, 0, 0, 0, 1]`) similarly spike against `epsilon=1e-6` (`28/93` stationary false alarms on baseline split `ref=500`; `18/96` on shuffled grouped `ref=500`). Increasing reference size reduces tail sparsity (`4/96` at `ref=2000`; `0/96` with the full training split).
   - **Calibration Measurements (PhiUSIIL grouped held-out test, 96 windows of `W=500`, `shift_magnitude=1.5`; via `experiments/calibrate_drift_thresholds.py`):**

| Aggregation Method | Threshold | Ref Size | Stationary FAR | TPR (3-Feature Shift) | TPR (8-Feature Shift) |
|---|---|---|---|---|---|
| `fraction_shifted` (current default) | `0.25` | `500` | `0.0000` | `0.4062` | `1.0000` |
| `fraction_shifted` (current default) | `0.25` | `2000` | `0.0000` | `0.1146` | `1.0000` |
| `fraction_shifted` (recommended) | `0.1875` | `2000` | `0.0000` | `1.0000` | `1.0000` |
| `mean` (recommended) | `0.15` | `2000` | `0.0000` | `1.0000` | `1.0000` |
| `mean` | `0.20` | `2000` | `0.0000` | `1.0000` | `1.0000` |
| `max` | `0.25` | `500` | `0.1875` | `1.0000` | `1.0000` |
| `max` | `0.50` | `2000` | `0.0000` | `1.0000` | `1.0000` |

   - **Recommendation (defaults unchanged pending approval):** Keep `config.yaml` defaults (`fraction_shifted`, `0.25`) unchanged until approved, and consider either lowering `drift_score_threshold` to `0.1875` (3-of-16) / `0.15` or switching `aggregation_method` to `mean` (`0.15`–`0.20`) paired with a reference sample size `>= 2000`.

4. **Cross-Member Integration Dependencies & Limitations:**
   - **Shared Schema (`features/feature_extractor.py`):** Currently empty on `member2-drift`; `drift/schema.py` imports `FEATURE_COLUMNS` from `features.feature_extractor` when populated, logs a one-time warning when using the fallback, and falls back to the identical 16-feature definition until merged.
   - **Held-Out Split (`evaluation/split_indices.csv`):** Member 1 exports `row_index, baseline_split, grouped_split`; `experiments/validate_phiusiil_drift.py` supports both variants via `--split-variant` (default `grouped`).
   - **Real URLs for Adaptation:** `data/processed/features.csv` does not include raw URL strings, and synthetically shifted windows (`urls_consistent=False`) drop `urls` (`None`) by default so mismatched URLs are never paired with shifted features.

---

## 8. Integration Contract (Member 2 -> Member 3 / Member 5)

### 8.1 Public API
- `drift.config.load_drift_config(config=None, *, overrides=None) -> DriftConfig`
- `drift.stream_generator.generate_stream(data, window_size=None, drift_type="none", ..., config=None) -> Iterator[dict[str, Any]]`
- `drift.drift_detector.detect_drift(reference_data, current_window, window_id, ..., config=None, enabled=None) -> dict[str, Any]`
- `drift.stream_generator.window_to_adaptation_payload(window, *, feature_columns=None, urls=None, labels=None, url_column="url", label_column="label", label_convention=None, keep_urls_for_shifted=False, strict_features=True) -> dict[str, Any]`

> [!IMPORTANT]
> Member 5 (`main_pipeline.py`) **must** read `window_size = load_drift_config().window_size` from `config.yaml` instead of hard-coding a window size of `1000`.

### 8.2 Input & Output Schemas

1. **`load_drift_config()` -> `DriftConfig`:**
   - Reads `project.random_seed`, `stream.window_size` (default `500`), and `drift.*` from `config.yaml` (or injected dict/path). Raises `ValueError` on unknown keys in `project`/`stream`/`drift` or invalid ranges (`drift_score_threshold <= 0`).

2. **`generate_stream(data, ...)` yields window `dict[str, Any]`:**
   - `window_id` (`int`, 1-based), `start_index` (`int`), `end_index` (`int`), `data` (`pd.DataFrame` of size `<= window_size`)
   - `urls_consistent` (`bool`), `shifted_row_mask` (`list[bool]`)
   - When `drift_type != "none"`: `drift_type` (`str`), `shift_ratio` (`float`), `drift_status` (`"stable" | "transitioning" | "drifted"`)

3. **`detect_drift(reference_data, current_window, window_id, ...)` returns `dict[str, Any]`:**
   - Input DataFrames must contain all `monitored_features` (canonical 16 `FEATURE_COLUMNS` by default, or an explicit canonical subset); non-feature columns (`label`, `url`, `source_row_id`) are ignored.
   - Output keys: `drift_detected` (`bool`), `enabled` (`bool`), `window_id` (`int`), `drift_score` (`float`), `feature_psi` (`dict[str, float]`), `shifted_features` (`list[str]`), `monitored_features` (`list[str]`), `mean_psi` (`float`), `max_psi` (`float`), `thresholds` (`{"psi_feature_threshold": float, "drift_score_threshold": float}`), `aggregation_method` (`str`).

4. **`window_to_adaptation_payload(window, ...)` returns `window_data` for Member 3:**
   - `window_id` (`int`), `start_index` (`int`), `end_index` (`int`)
   - `features` (`pd.DataFrame` with exact 16 canonical columns in `FEATURE_COLUMNS` order)
   - `urls` (`list[str] | None` — `None` if absent or dropped due to `urls_consistent=False`)
   - `labels` (`pd.Series` of ints in `{0, 1}` using **project convention: `0 = legitimate, 1 = phishing`**, or `None`)
   - `drift_type` (`str`), `shift_ratio` (`float`), `drift_status` (`str`)
   - `urls_consistent` (`bool`), `shifted_row_mask` (`list[bool]`)

### 8.3 Label Convention & URL-Consistency Caveats
- **Labels:** Raw PhiUSIIL CSVs use `0 = phishing, 1 = legitimate`. `window_to_adaptation_payload` requires label_convention when labels exist and converts raw labels to project convention. Pass `label_convention="project"` if labels were already converted upstream. Non-`{0, 1}` values raise `ValueError`.
- **URLs:** In synthetically shifted windows, features are perturbed without regenerating URLs, so `urls_consistent` is `False` and `urls` is set to `None` by default (`keep_urls_for_shifted=False`). Member 3 must not assume `urls` matches `features` when `urls_consistent=False`.

### 8.4 Minimal Member 5 Integration Example

```python
import numpy as np
import pandas as pd
from adaptation import AdaptationConfig, AdaptationPipeline

adaptation_pipeline = AdaptationPipeline(
    config=AdaptationConfig(label_mode="analyst_verified")
)
from drift.config import load_drift_config
from drift.drift_detector import detect_drift
from drift.stream_generator import generate_stream, window_to_adaptation_payload

cfg = load_drift_config()  # Uses stream.window_size (500), never hard-code 1000
for window in generate_stream(stream_df, drift_type="sudden", config=cfg):
    drift_event = detect_drift(
        reference_data=reference_df,
        current_window=window["data"],
        window_id=window["window_id"],
        config=cfg,
    )
    window_data = window_to_adaptation_payload(
        window,
        label_convention="raw_phiusiil",  # or "project" if already converted
    )
    if drift_event["drift_detected"]:
         truth = window_data["labels"]
         prob = model_pipeline.predict_proba(window_data["features"])[:, 1]
         pick = np.argsort(np.abs(prob - 0.5))[:25]   # 25 least certain rows
         verified = pd.Series(np.nan, index=truth.index)
         verified.iloc[pick] = truth.iloc[pick]
         window_data["labels"] = verified             # all other rows unlabelled
         result = adaptation_pipeline.run_adaptation(
            drift_event,
            window_data,
            pipeline=model_pipeline,
            predict_proba=predict_proba_fn,
         )
         print(result["status"], result["reason"])
```
# label_convention is required; a wrong value silently inverts all labels.

---

## 9. Real-Source Cross-Domain Drift Validation (`experiments/real_source_drift.py`)

To test PSI drift detection without synthetic feature offsets, `experiments/real_source_drift.py` compares `500`-row windows against the PhiUSIIL grouped training split (`179,696` rows, `44.02%` phishing) using the unchanged `config.yaml` thresholds (`psi_feature_threshold = 0.20`, `drift_score_threshold = 0.25`, `fraction_shifted`):

- **Control (`phiusiil_control`):** Windows from PhiUSIIL `grouped_split == "test"` (`56,099` rows) to measure False Alarm Rate (FAR).
- **Real shift (`external_url_phish`):** Windows from `data/external/test_urls.csv` after removing `595` exact URL overlaps with PhiUSIIL (`114,634` rows remaining), extracted via `features.feature_extractor.extract_features` (URLs treated strictly as text), to measure Detection Rate (TPR).
- **Conditions:** Evaluated across `5` seeds (`0..4`, `20` windows/seed = `100` windows/condition) under both **natural** and **matched** (`44.00%` phishing) class mixes, and under both **raw** URLs and **format-normalised** URLs (scheme, leading `www.`, and trailing slashes stripped from reference, control, and external URLs before feature extraction).

| URL Format | Class Mix | Source | Alert Rate (Mean ± Std) | Mean Drift Score | Shifted Features (Windows Out of 100) |
|---|---|---|---:|---:|---|
| Raw | Natural | `phiusiil_control` (FAR) | `0.0000 ± 0.0000` | `0.1256` | `url_length` (100), `hostname_length` (100), `num_subdomains` (1) |
| Raw | Natural | `external_url_phish` (TPR) | `1.0000 ± 0.0000` | `0.3362` | `hostname_length` (100), `path_length` (100), `num_slashes` (100), `uses_https` (100), `url_length` (61), `num_subdomains` (58), `num_dots` (19) |
| Raw | Matched | `phiusiil_control` (FAR) | `0.0000 ± 0.0000` | `0.1263` | `url_length` (100), `hostname_length` (100), `num_subdomains` (2) |
| Raw | Matched | `external_url_phish` (TPR) | `0.9800 ± 0.0245` | `0.3312` | `hostname_length` (100), `path_length` (100), `num_slashes` (100), `num_subdomains` (97), `num_dots` (86), `url_length` (41), `uses_https` (6) |
| Format-normalised | Natural | `phiusiil_control` (FAR) | `0.0000 ± 0.0000` | `0.1250` | `url_length` (100), `hostname_length` (100) |
| Format-normalised | Natural | `external_url_phish` (TPR) | `0.0200 ± 0.0245` | `0.1313` | `hostname_length` (100), `url_length` (75), `num_slashes` (28), `num_subdomains` (7) |
| Format-normalised | Matched | `phiusiil_control` (FAR) | `0.0000 ± 0.0000` | `0.1250` | `url_length` (100), `hostname_length` (100) |
| Format-normalised | Matched | `external_url_phish` (TPR) | `0.4800 ± 0.0748` | `0.2131` | `num_slashes` (100), `url_length` (92), `hostname_length` (91), `path_length` (39), `num_subdomains` (19) |

**Findings:**
- The PhiUSIIL grouped control **always** flags `url_length` (100/100) and `hostname_length` (100/100) in every condition (`drift_score = 0.1250`), because the grouped split separates distinct feature vectors between train and test.
- Most of the raw external detection disappears after format normalisation: under the natural class mix, external TPR drops from `1.0000` to `0.0200` (**98% of alerts disappear**); under the matched class mix, external TPR drops from `0.9800` to `0.4800` (**51% of alerts disappear**, 50 of 98 alerts). Thus, a large share of the raw cross-source PSI signal is driven by URL formatting conventions (`http://` vs `https://`, `www.`, trailing `/`) rather than domain/structural differences alone.
- Per-window scores and shifted features are written to `evaluation/results/real_source_drift_windows.csv` and `evaluation/results/real_source_drift_summary.json`. This validates M2 drift detection only and does not claim classifier recovery (which requires M3).

