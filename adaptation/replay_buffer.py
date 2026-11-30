"""Replay buffer module for storing verified historical samples.

Prevents catastrophic forgetting during model adaptation by maintaining a deduplicated,
capacity-bounded pool of verified samples. Unverified samples are strictly prohibited.
Supports local JSON persistence for inspection and recovery.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class ReplayBuffer:
    """Bounded, deduplicated replay buffer for verified phishing and legitimate URLs."""

    def __init__(self, capacity: int = 1000, storage_path: Optional[str] = None):
        """Initialize replay buffer.

        Args:
            capacity: Maximum number of samples the buffer can store.
            storage_path: Optional file path for JSON persistence.
        """
        if capacity <= 0:
            raise ValueError(f"Capacity must be positive, got {capacity}")

        self.capacity = capacity
        self.storage_path = storage_path
        self._buffer: List[Dict[str, Any]] = []
        self._urls = set()

    def __len__(self) -> int:
        return len(self._buffer)

    def add_sample(self, sample: Dict[str, Any]) -> bool:
        """Add a single verified sample to the replay buffer.

        Args:
            sample: Sample dictionary containing 'url', 'label', and 'verified'=True.

        Returns:
            bool: True if sample was added, False if duplicate or rejected.

        Raises:
            ValueError: If sample is not verified or lacks a label.
        """
        if not isinstance(sample, dict):
            raise ValueError("Sample must be a dictionary.")

        # Replay buffer strictly accepts verified samples only
        if not sample.get("verified", False):
            raise ValueError(
                f"Cannot insert unverified sample into ReplayBuffer: {sample.get('url')}"
            )

        if "label" not in sample or sample["label"] is None:
            raise ValueError("Sample must contain a non-null label.")

        url = sample.get("url", "").strip()
        if not url:
            raise ValueError("Sample URL cannot be empty.")

        # Avoid duplicates
        if url in self._urls:
            return False

        # If at capacity, remove the oldest sample (FIFO eviction)
        if len(self._buffer) >= self.capacity:
            oldest = self._buffer.pop(0)
            self._urls.discard(oldest.get("url"))

        stored_record = {
            "url": url,
            "label": sample["label"],
            "features": sample.get("features"),
            "window_id": sample.get("window_id"),
            "sample_type": sample.get("sample_type", "historical_verified"),
            "transformation_metadata": sample.get("transformation_metadata"),
            "verified": True,
        }

        self._buffer.append(stored_record)
        self._urls.add(url)
        return True

    def add_samples(self, samples: List[Dict[str, Any]]) -> int:
        """Add multiple verified samples.

        Args:
            samples: List of verified sample dictionaries.

        Returns:
            int: Number of samples successfully added.
        """
        added_count = 0
        for s in samples:
            if self.add_sample(s):
                added_count += 1
        return added_count

    def get_samples(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve stored samples up to an optional limit.

        Args:
            limit: Maximum number of samples to retrieve (None returns all).

        Returns:
            List[Dict[str, Any]]: Copies of stored samples.
        """
        if limit is None or limit >= len(self._buffer):
            return [dict(s) for s in self._buffer]
        return [dict(s) for s in self._buffer[-limit:]]

    def clear(self) -> None:
        """Clear all samples from the buffer."""
        self._buffer.clear()
        self._urls.clear()

    def save(self, filepath: Optional[str] = None) -> str:
        """Persist buffer contents to a local JSON file.

        Args:
            filepath: Destination file path. Defaults to self.storage_path.

        Returns:
            str: Path to saved file.
        """
        target = filepath or self.storage_path
        if not target:
            raise ValueError("No storage path specified for replay buffer saving.")

        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._buffer, f, indent=2)
        return str(path)

    def load(self, filepath: Optional[str] = None) -> int:
        """Load samples from a local JSON file into the buffer.

        Args:
            filepath: Source file path. Defaults to self.storage_path.

        Returns:
            int: Number of loaded samples.
        """
        source = filepath or self.storage_path
        if not source:
            raise ValueError("No storage path specified for replay buffer loading.")

        path = Path(source)
        if not path.exists():
            return 0

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.clear()
        count = 0
        for item in data:
            if self.add_sample(item):
                count += 1
        return count
