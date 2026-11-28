"""Model updater component for retraining/adapting the phishing URL classifier.

Implements a retraining mechanism compatible with scikit-learn and XGBoost estimators.
Does NOT assume XGBoost supports incremental partial_fit; instead retrains on combined
verified new and replay samples. Preserves baseline models, validates training inputs,
tracks model versions, and records sample counts.
"""

from copy import deepcopy
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np


class PlaceholderFeatureExtractor:
    """PLACEHOLDER FEATURE EXTRACTOR INTERFACE.

    NOTICE: This is a prototype placeholder interface for demonstration and testing.
    It is NOT a production URL feature extractor. In the integrated team system,
    this interface will be replaced by Member 1's comprehensive URL feature extraction module.
    """

    def extract(self, sample: Dict[str, Any]) -> List[float]:
        """Extract or pass-through numeric features for a URL sample.

        If the sample already contains a 'features' key with a numeric list/array,
        those features are returned directly. Otherwise, a basic set of 5 synthetic
        lexical indicators is computed:
        [url_length, dot_count, hyphen_count, slash_count, has_https_flag]
        """
        if "features" in sample and sample["features"] is not None:
            return [float(x) for x in sample["features"]]

        url = sample.get("url", "")
        return [
            float(len(url)),
            float(url.count(".")),
            float(url.count("-")),
            float(url.count("/")),
            1.0 if url.startswith("https") else 0.0,
        ]


class ModelUpdater:
    """Manages retraining, versioning, and validation for adaptive phishing URL detection."""

    def __init__(
        self,
        base_estimator: Optional[Any] = None,
        model_storage_dir: str = "models",
        baseline_version: str = "v0",
        feature_extractor: Optional[PlaceholderFeatureExtractor] = None,
    ):
        """Initialize ModelUpdater.

        Args:
            base_estimator: Scikit-learn or XGBoost classifier instance. If None,
                            defaults to LogisticRegression (or XGBClassifier).
            model_storage_dir: Directory where versions of trained models are stored.
            baseline_version: Identifier for the initial baseline model.
            feature_extractor: Feature extractor interface (defaults to placeholder).
        """
        self.model_storage_dir = Path(model_storage_dir)
        self.model_storage_dir.mkdir(parents=True, exist_ok=True)
        self.current_version = baseline_version
        self.version_counter = 0 if baseline_version == "v0" else 1
        self.sample_counts: Dict[str, int] = {}
        self.feature_extractor = feature_extractor or PlaceholderFeatureExtractor()

        # Instantiate default classifier if none provided
        if base_estimator is None:
            try:
                from xgboost import XGBClassifier
                self.model = XGBClassifier(
                    n_estimators=20, max_depth=3, eval_metric="logloss", random_state=42
                )
            except ImportError:
                from sklearn.linear_model import LogisticRegression
                self.model = LogisticRegression(random_state=42)
        else:
            self.model = base_estimator

        # Preserve the pristine baseline model separately so it is NEVER overwritten
        self.baseline_model = deepcopy(self.model)
        self._save_model_version(self.current_version, self.model)

    def validate_training_data(
        self, samples: List[Dict[str, Any]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Strictly validate training samples before model adaptation.

        Checks:
        1. Samples list is non-empty.
        2. Every single sample must be explicitly verified (sample['verified'] is True).
        3. Every sample must have a valid non-null label.
        4. Validates that feature vectors can be extracted.
        5. At least two distinct class labels must be present in the dataset.

        Args:
            samples: List of candidate training samples.

        Returns:
            Tuple[np.ndarray, np.ndarray]: (X_features, y_labels)

        Raises:
            ValueError: If validation fails for any reason.
        """
        if not samples:
            raise ValueError("Training data cannot be empty.")

        features_list: List[List[float]] = []
        labels_list: List[int] = []

        for idx, item in enumerate(samples):
            if not isinstance(item, dict):
                raise ValueError(f"Sample at index {idx} must be a dictionary.")

            # Strict verification check: Never train on unverified data
            if not item.get("verified", False):
                raise ValueError(
                    f"Refusing to train: Sample at index {idx} ({item.get('url')}) is UNVERIFIED."
                )

            if "label" not in item or item["label"] is None:
                raise ValueError(f"Sample at index {idx} ({item.get('url')}) lacks a valid label.")

            try:
                label_val = int(item["label"])
            except (ValueError, TypeError) as err:
                raise ValueError(f"Invalid label '{item['label']}' at index {idx}.") from err

            feat = self.feature_extractor.extract(item)
            if not feat:
                raise ValueError(f"Feature vector for sample {item.get('url')} is empty.")

            features_list.append(feat)
            labels_list.append(label_val)

        y_arr = np.array(labels_list, dtype=np.int32)
        distinct_classes = np.unique(y_arr)
        if len(distinct_classes) < 2:
            raise ValueError(
                f"Retraining requires at least 2 distinct classes, but found only {distinct_classes}."
            )

        X_arr = np.array(features_list, dtype=np.float32)
        return X_arr, y_arr

    def _save_model_version(self, version_name: str, model_obj: Any) -> str:
        """Save a specific model version artifact without overwriting prior versions."""
        filename = self.model_storage_dir / f"model_{version_name}.joblib"
        joblib.dump(model_obj, filename)
        return str(filename)

    def update(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Update model by retraining on verified samples (new incoming + replay).

        Args:
            samples: Combined pool of verified samples.

        Returns:
            Dict[str, Any]: Update summary including new version, sample count, and path.

        Raises:
            ValueError: If validation fails (e.g. unverified samples, single class, empty).
        """
        # Validate data
        X, y = self.validate_training_data(samples)

        # Clone base estimator architecture for clean retraining
        new_model = deepcopy(self.baseline_model)
        new_model.fit(X, y)

        # Advance model version
        self.version_counter += 1
        new_version = f"v{self.version_counter}"

        # Persist new model artifact
        saved_path = self._save_model_version(new_version, new_model)

        # Update active model and state
        self.model = new_model
        self.current_version = new_version
        self.sample_counts[new_version] = len(samples)

        return {
            "updated": True,
            "previous_version": f"v{self.version_counter - 1}",
            "current_version": self.current_version,
            "sample_count": len(samples),
            "model_path": saved_path,
        }

    def predict_proba(self, samples: List[Dict[str, Any]]) -> np.ndarray:
        """Generate prediction probabilities using the current model."""
        features = [self.feature_extractor.extract(s) for s in samples]
        X = np.array(features, dtype=np.float32)
        return self.model.predict_proba(X)
