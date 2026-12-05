# M1 Reviewer Investigation: External Dataset Evaluation and Training Diversity

## 1. Executive Summary

This investigation evaluates the provenance and consistency of the external datasets, URL and hostname overlap, false-positive patterns, label reliability limitations, and the effect of alternative training-data selection strategies.

The random-augmentation candidate performs better than the baseline on the evaluated external dataset in legitimate recall, macro F1, and false-positive rate. However, its false-positive rate remains 91.39% on the URL-overlap-screened subset. This is not acceptable for production deployment.

Hostname-grouped and diversity-aware experiments did not outperform the random-augmentation candidate. No production model or shared inference interface was changed as part of this investigation.

## 2. Dataset Provenance and Label Mapping

### 2.1 LegitPhish augmentation source

The original `url_features_extracted1.csv` contains 101,219 rows and 18 columns.

Original label distribution:
- ClassLabel 0: 63,678 phishing rows.
- ClassLabel 1: 37,540 legitimate rows.
- Missing ClassLabel: 1 row.

The legitimate augmentation file, `data/external/legit_urls.csv`, contains the unique URLs extracted from the original ClassLabel 1 subset.

- Original legitimate rows: 37,540.
- Unique legitimate URLs extracted: 37,380.
- Duplicate URL rows removed: 160.
- Missing URL values in the selected legitimate subset: 0.

The original source uses 0 for phishing and 1 for legitimate. The project maps these labels to 1 for phishing and 0 for legitimate.

The source documentation describes phishing URLs as coming from URLhaus and other threat-intelligence sources, with legitimate URLs drawn from sources including Wikipedia and Stack Overflow. These source descriptions provide dataset-level provenance, not independent verification of every URL label.

### 2.2 URL-Phish external test dataset

The original `Dataset.csv` contains 116,600 rows and 26 columns.

Original label distribution:
- Benign: 100,000.
- Phishing: 16,600.

The dataset documentation identifies the benign URLs as coming from the Registry of Open Repositories (ROR) and the phishing URLs from PhishTank, covering November 2024 to September 2025.

The extracted `data/external/test_urls.csv` contains 115,229 unique URL rows. Two source rows were excluded during GitHub secret-scanning remediation: one benign and one phishing.

Extracted label distribution:
- Benign (0): 98,640.
- Phishing (1): 16,589.

The external dataset's label convention matches the project's convention: 0 for legitimate and 1 for phishing.

## 3. Duplicate and Overlap Analysis

### 3.1 Source-level duplicate consistency

For the original external test dataset:
- Total rows: 116,600.
- Unique URLs: 115,231.
- Duplicate URL rows: 1,369.
- URLs appearing with conflicting labels: 0.
- Rows belonging to conflicting-label URL groups: 0.

The duplicate rows therefore have consistent labels within this source. This does not independently establish that the labels are correct.

### 3.2 Training and test overlap

The overlap audit identified:
- Exact URL overlaps: 603.
- Normalized URL overlaps: 5,484.
- Shared hostnames: 1,790.
- External test rows associated with shared hostnames: 2,292.

The URL-overlap-screened evaluation subset contains 109,745 rows after excluding exact and normalized URL overlaps.

**Important limitation:** The evaluation subset is URL-overlap-screened, not fully leakage-free. Shared hostnames remain because the evaluation did not exclude every hostname appearing in training data. The earlier CSV subset label `leakage_free` should therefore be interpreted as URL-overlap-screened, not hostname-independent.

## 4. False-Positive Analysis by URL Structure

The investigation examined false positives across:
- `www` and non-`www` URLs.
- HTTPS and HTTP.
- URLs with and without paths.
- URLs with and without query parameters.
- Different subdomain counts.

### 4.1 Random-augmentation candidate versus baseline

False-positive counts on the URL-overlap-screened legitimate subset:

| URL feature | Group | Baseline FP | Augmented FP |
|---|---|---:|---:|
| www | Present | 65,746 | 64,410 |
| www | Absent | 21,576 | 20,728 |
| HTTPS | Absent (HTTP) | 61,256 | 61,256 |
| HTTPS | Present | 26,066 | 23,882 |
| Path | Absent | 64,232 | 62,800 |
| Path | Present | 23,090 | 22,338 |
| Query | Absent | 85,342 | 83,161 |
| Query | Present | 1,980 | 1,977 |

The HTTP group has 61,256 false positives for all evaluated models. The candidate reduces false positives in several other groups, but the overall error burden remains very high.

The grouped and diversity-aware experiment reports show broadly similar structural patterns. These are associations in the evaluated data; they do not establish that an individual URL feature causes a false positive.

The structural CSVs report false-positive counts rather than the total number of legitimate URLs in each feature group. Therefore, these counts should not be interpreted as group-specific false-positive rates.

## 5. External Label Reliability Review

The investigation checked source documentation, label mapping, duplicate-label consistency, and a local sample of external URLs.

A private local sample of 50 URLs was reviewed structurally:
- 25 benign and 25 phishing-labelled URLs.
- 50 unique URLs.
- 42 unique hostnames.
- No missing URL values.
- No unparseable hostnames.
- No hostname appeared under both labels in the sample.

No URLs were submitted to third-party services for verification.

The source files do not provide per-URL verification status, confidence scores, or complete individual collection records. Consequently, this investigation cannot independently establish the correctness of every individual label.

**Conclusion:** Dataset-level provenance and internal label consistency are documented, but individual URL labels still require independent verification before they can be treated as ground truth.

## 6. Training-Data Diversity Experiments

The investigation compared three augmentation strategies.

### Experiment A: Random augmentation

The existing augmentation workflow uses a random 80/20 split of the legitimate URL source.

- Training examples added: 29,904.
- Random holdout examples: 7,476.
- Hostnames shared between the random training and holdout portions: 13.
- Holdout URLs associated with shared hostnames: 45.

The internal holdout false-positive rate was approximately 0.60%.

This internal result does not represent performance on an independently sourced external dataset. The training and holdout portions still originate from the same source and labeling pipeline.

### Experiment B: Hostname-grouped augmentation

The hostname-grouped experiment separates hostnames between training and holdout.

- Training examples: 29,950.
- Holdout examples: 7,430.
- Shared hostnames between these partitions: 0.
- Internal holdout false positives: 36.
- Internal holdout false-positive rate: 0.4845%.

The internal holdout contains legitimate examples only, so it cannot measure phishing recall or provide a meaningful full binary-classification macro F1.

### Experiment C: Diversity-aware hostname-grouped augmentation

This experiment applies hostname grouping and caps the number of examples selected from any one structural combination.

- Grouped training candidates: 29,950.
- Holdout examples: 7,430.
- Selected training examples: 9,762.
- Structural combinations represented: 17.
- Shared hostnames between training and holdout: 0.
- Internal holdout false positives: 36.
- Internal holdout false-positive rate: 0.4845%.

The diversity-aware selection did not improve the internal holdout result over the hostname-grouped experiment.

### Experiment comparison

On the URL-overlap-screened external subset:
- Random augmentation: macro F1 0.2175; FPR 91.39%.
- Hostname-grouped: macro F1 0.2101; FPR 92.16%.
- Diversity-aware: macro F1 0.2106; FPR 92.10%.

The alternative strategies did not outperform random augmentation on the external evaluation. The internal holdout results alone should not be used to select a production model.

## 7. Baseline and Candidate Evaluation on the Same External Subset

All four models were evaluated on the same 109,745-row URL-overlap-screened subset at threshold 0.5.

| Model | Legitimate recall | Phishing recall | Macro F1 | FPR |
|---|---:|---:|---:|---:|
| Baseline | 6.27% | 98.64% | 0.1949 | 93.73% |
| Random augmentation | 8.61% | 98.50% | 0.2175 | 91.39% |
| Hostname-grouped | 7.84% | 98.53% | 0.2101 | 92.16% |
| Diversity-aware | 7.90% | 98.48% | 0.2106 | 92.10% |

### 7.1 Confusion matrices

Rows are actual labels and columns are predicted labels. Class 0 is legitimate; class 1 is phishing.

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Baseline | 5,841 | 87,322 | 225 | 16,357 |
| Random augmentation | 8,025 | 85,138 | 248 | 16,334 |
| Hostname-grouped | 7,303 | 85,860 | 243 | 16,339 |
| Diversity-aware | 7,362 | 85,801 | 252 | 16,330 |

The random-augmentation candidate has the strongest macro F1 and legitimate recall among these four evaluated models. The baseline has marginally higher phishing recall.

However, all models produce an extremely high false-positive rate. The random-augmentation candidate still incorrectly classifies 85,138 legitimate URLs in this subset.

For completeness, on all 115,229 unique external test URLs, the random-augmentation candidate achieved:
- Legitimate recall: 8.97%.
- Phishing recall: 98.50%.
- Macro F1: 0.2153.
- False-positive rate: 91.03%.

## 8. Findings and Recommendations

1. **Do not replace the production model with any candidate from these experiments.** The external false-positive rates remain unacceptable.
2. The random-augmentation candidate is the strongest experimental candidate among the four tested, but it is not production-ready.
3. Improve legitimate training-data diversity through broader and independently sourced domains, registrable-domain grouping, and more representative URL structures rather than simply increasing the number of URLs.
4. Investigate the persistent HTTP-related false positives and path/query patterns using additional labelled examples and feature-level analysis.
5. Obtain independently verified labels and document per-URL provenance, collection time, and verification status where possible.
6. Conduct a stricter evaluation that excludes shared hostnames as well as exact and normalized URL overlaps.
7. Preserve a fixed, independently labelled external test set for future baseline-versus-candidate comparisons.
8. Tune thresholds only on a separate validation set, not on the final external test set.

## 9. Limitations

- Source-level provenance does not establish the correctness of every individual URL label.
- The local label review was a small structural sample, not independent manual verification of all URLs.
- The URL-overlap-screened test subset still contains shared hostnames.
- The internal augmentation holdouts contain legitimate examples only and cannot establish phishing recall.
- Structural false-positive counts are not group-specific rates without group denominators.
- The external test set is a particular dataset snapshot and may not represent future URL distributions.
- All reported external metrics use a classification threshold of 0.5.

## 10. Scope and Artifacts

This work was limited to investigation, evaluation scripts, experimental training scripts, and diagnostic reports.

No production model replacement or shared inference-interface change was made.

The original tracked files were preserved:
- `data/external/legit_urls.csv`
- `data/external/test_urls.csv`
- `models/candidate/xgboost_augmented.joblib`

Investigation scripts and aggregate diagnostic outputs are retained separately from the original application pipeline. URL-level diagnostic outputs and the private label-review sample should remain local and must not be committed.
