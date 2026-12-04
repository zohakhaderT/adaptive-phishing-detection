"""Backward-compatible imports for the canonical feature extractor."""

from features.feature_extractor import FEATURE_COLUMNS, SUSPICIOUS_KEYWORDS, extract_features

__all__ = ["FEATURE_COLUMNS", "SUSPICIOUS_KEYWORDS", "extract_features"]
