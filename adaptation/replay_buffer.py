"""Bounded, deduplicated replay buffer for drift-aware experience replay.

Maintains verified historical samples and (optionally) high-confidence
pseudo-labeled samples with strict provenance separation, 0/1 label validation,
capacity management, evaluation-leakage guards, and compatible Member 1 features.
"""

import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from .feature_adapter import (
    extract_sample_features,
    normalize_feature_vector,
    resolve_feature_columns,
)
from .verification import (
    LABEL_LEGITIMATE,
    LABEL_PHISHING,
    is_accepted_pseudo_label,
    is_sample_verified,
    validate_label,
)


class ReplayBuffer:
    """Bounded, deduplicated replay buffer with verified/pseudo provenance."""

    _EVAL_SPLITS = {
        "test", "eval", "evaluation", "validation", "valid",
        "holdout", "heldout", "held_out", "hold-out", "held-out", "hold_out",
        "stream_test", "test_stream", "stream_holdout", "holdout_stream",
        "heldout_stream", "held_out_stream", "held-out-stream", "stream_heldout",
        "future", "future_stream", "untouched_test"

    }

    def __init__(
        self,
        capacity: int = 1000,
        storage_path: Optional[str] = None,
        allow_pseudo_labels: bool = True,
        feature_columns: Optional[Sequence[str]] = None,
    ):
        if capacity <= 0:
            raise ValueError(f"Capacity must be positive, got {capacity}")

        self.capacity = int(capacity)
        self.storage_path = storage_path
        self.allow_pseudo_labels = bool(allow_pseudo_labels)
        self.feature_columns = (
            list(feature_columns)
            if feature_columns is not None
            else resolve_feature_columns()
        )
        self._buffer: List[Dict[str, Any]] = []
        self._key_to_index: Dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._buffer)

    @classmethod
    def _is_eval_sample(cls, sample: Dict[str, Any]) -> bool:
        """Reject evaluation and held-out partitions from replay/training."""
        forbidden_flags = (
            "is_eval", "eval_only", "evaluation_only", "is_holdout",
            "is_heldout", "is_held_out", "held_out", "is_test",
            "held_out_stream", "is_held_out_stream", "is_future_stream",
        )
        for flag in forbidden_flags:
            value = sample.get(flag)
            if value is True or (isinstance(value, str) and value.strip().lower() in {"1", "true", "yes"}):
                return True
        split_fields = ("split", "validation_split", "grouped_split", "stream_partition", "stream_split", "stream_role", "stream_status", "partition", "dataset_role", "data_role")
        for field in split_fields:
            value = str(sample.get(field, "")).strip().lower().replace(" ", "_")
            if value in cls._EVAL_SPLITS:
                return True
        return False

    def _dedup_key(self, sample: Dict[str, Any], features: Optional[List[float]]) -> str:
        url = sample.get("url")
        if isinstance(url, str) and url.strip():
            return f"url:{url.strip()}"
        if features is not None:
            sig = ",".join(f"{float(v):.17g}" for v in features)
            return f"feat:{sig}"
        raise ValueError("Sample must provide a non-empty 'url' or 'features'.")

    def _evict_one(self) -> None:
        """Evict one sample: prefer evicting oldest pseudo-label before verified anchors."""
        evict_idx = 0
        for idx, rec in enumerate(self._buffer):
            if rec.get("is_pseudo_label", False) or not rec.get("verified", False):
                evict_idx = idx
                break
        self._buffer.pop(evict_idx)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self._key_to_index = {
            rec["_dedup_key"]: idx for idx, rec in enumerate(self._buffer)
        }

    def add_sample(self, sample: Dict[str, Any]) -> bool:
        """Add a verified or accepted pseudo-labeled sample to the replay buffer."""
        if not isinstance(sample, dict):
            raise ValueError("Sample must be a dictionary.")

        if self._is_eval_sample(sample):
            raise ValueError(
                f"Refusing evaluation/test sample in ReplayBuffer to prevent leakage: {sample.get('url')}"
            )

        verified = is_sample_verified(sample)
        accepted_pseudo = self.allow_pseudo_labels and is_accepted_pseudo_label(sample)

        if not verified and not accepted_pseudo:
            raise ValueError(
                f"Cannot insert unverified/uncertain sample into ReplayBuffer: {sample.get('url')}"
            )

        label = validate_label(sample.get("label"))

        url_raw = sample.get("url")
        url = url_raw.strip() if isinstance(url_raw, str) and url_raw.strip() else None

        cols = (
            list(sample["feature_columns"])
            if sample.get("feature_columns")
            else self.feature_columns
        )
        if sample.get("features") is not None:
            features = normalize_feature_vector(sample["features"], cols)
        elif url is not None:
            features = extract_sample_features({"url": url}, cols)
        else:
            raise ValueError("Sample must contain 'url' or 'features'.")

        key = self._dedup_key({"url": url}, features)

        record = {
            "url": url,
            "label": label,
            "features": features,
            "feature_columns": list(cols),
            "window_id": sample.get("window_id"),
            "verified": bool(verified),
            "is_pseudo_label": bool(not verified),
            "label_source": ((sample.get("label_source") or "verified") if verified else "pseudo"),
            "verification_method": sample.get("verification_method"),
            "confidence": sample.get("confidence"),
            "sample_type": "replay",
            "_dedup_key": key,
        }
        # Retain audit metadata for historical replay provenance. Label provenance
        # is canonicalized above and is never inferred from a pseudo-label.
        for field in ("timestamp", "split", "validation_split", "grouped_split", "source", "sample_id", "stream_id", "verification_method"):
            if sample.get(field) is not None:
                record[field] = sample[field]
        if verified:
            record["verification_status"] = "verified"

        if key in self._key_to_index:
            existing_idx = self._key_to_index[key]
            existing = self._buffer[existing_idx]
            # Upgrade pseudo-label to verified ground truth if the same sample is verified later.
            if verified and not existing.get("verified", False):
                self._buffer[existing_idx] = record
                return True
            return False

        if len(self._buffer) >= self.capacity:
            self._evict_one()

        self._key_to_index[key] = len(self._buffer)
        self._buffer.append(record)
        return True

    def snapshot_state(self) -> List[Dict[str, Any]]:
        """Return an isolated snapshot for coordinating a pipeline transaction."""
        return deepcopy(self._buffer)

    def restore_state(self, snapshot: List[Dict[str, Any]]) -> None:
        """Restore a previously captured replay state and rebuild its index."""
        self._buffer = deepcopy(snapshot)
        for rec in self._buffer:
            if "_dedup_key" not in rec:
                rec["_dedup_key"] = self._dedup_key(rec, rec.get("features"))
        self._rebuild_index()

    def add_samples(self, samples: List[Dict[str, Any]]) -> int:
        """Add multiple eligible samples atomically, returning inserted/upgraded count."""
        snapshot = self.snapshot_state()
        added = 0
        try:
            for item in samples:
                if self.add_sample(item):
                    added += 1
        except Exception:
            self.restore_state(snapshot)
            raise
        return added

    def get_samples(
        self,
        limit: Optional[int] = None,
        exclude_urls: Optional[Iterable[str]] = None,
        feature_columns: Optional[Sequence[str]] = None,
        balanced: bool = True,
        verified_only: bool = False,
        require_both_classes: bool = False,
    ) -> List[Dict[str, Any]]:
        """Retrieve eligible replay samples, optionally excluding current-window URLs."""
        excluded: Set[str] = {
            u.strip() for u in (exclude_urls or []) if isinstance(u, str) and u.strip()
        }
        expected_cols = list(feature_columns) if feature_columns is not None else None

        eligible: List[Dict[str, Any]] = []
        for rec in self._buffer:
            if self._is_eval_sample(rec):
                continue
            if verified_only and not is_sample_verified(rec):
                continue
            url = rec.get("url")
            if url and url in excluded:
                continue
            if expected_cols is not None and rec.get("feature_columns") != expected_cols:
                # Re-extract from URL if feature schema differs and URL is available
                if url:
                    re_feats = extract_sample_features({"url": url}, expected_cols)
                    copy_rec = {k: v for k, v in rec.items() if k != "_dedup_key"}
                    copy_rec["features"] = re_feats
                    copy_rec["feature_columns"] = list(expected_cols)
                    copy_rec["sample_type"] = "replay"
                    eligible.append(copy_rec)
                continue
            copy_rec = {k: v for k, v in rec.items() if k != "_dedup_key"}
            copy_rec["sample_type"] = "replay"
            eligible.append(copy_rec)

        if require_both_classes:
            verified_classes = {
                int(item["label"]) for item in eligible if is_sample_verified(item)
            }
            if verified_classes != {LABEL_LEGITIMATE, LABEL_PHISHING}:
                return []
            if limit is not None and limit < 2:
                raise ValueError("replay sample limit must be at least 2 to retain both verified classes")

        if limit is None or limit >= len(eligible):
            return eligible
        if limit <= 0:
            return []

        if not balanced and not require_both_classes:
            return eligible[-limit:]

        # Balanced selection across class 0 (Legitimate) and class 1 (Phishing),
        # preferring verified samples and more recent entries.
        legit = [r for r in eligible if r["label"] == LABEL_LEGITIMATE]
        phish = [r for r in eligible if r["label"] == LABEL_PHISHING]
        legit.sort(key=lambda r: (bool(r.get("verified")),), reverse=False)
        phish.sort(key=lambda r: (bool(r.get("verified")),), reverse=False)

        half = limit // 2
        take_legit = legit[-half:] if half > 0 else []
        take_phish = phish[-(limit - len(take_legit)) :]
        selected = take_legit + take_phish

        if len(selected) < limit:
            used_ids = {id(r) for r in selected}
            remainder = [r for r in eligible if id(r) not in used_ids]
            selected.extend(remainder[-(limit - len(selected)) :])

        return selected[:limit]

    def clear(self) -> None:
        """Clear all stored replay samples."""
        self._buffer.clear()
        self._key_to_index.clear()

    def stage_save(self, filepath: Optional[str] = None) -> tuple[str, Path]:
        """Serialize replay buffer to a temporary file without modifying the target."""
        target = filepath or self.storage_path
        if not target:
            raise ValueError("No storage path specified for replay buffer saving.")

        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = [
            {k: v for k, v in rec.items() if k != "_dedup_key"} for rec in self._buffer
        ]
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=str(path.parent),
                prefix=f".{path.name}.", suffix=".tmp", delete=False
            ) as handle:
                temp_name = handle.name
                json.dump(serializable, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            return temp_name, path
        except Exception:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)
            raise

    @staticmethod
    def commit_staged_save(temp_name: str, target_path: Path) -> str:
        """Atomically replace target_path with staged temp file, cleaning up on error."""
        try:
            os.replace(temp_name, target_path)
            temp_name = ""
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)
        return str(target_path)

    @staticmethod
    def abort_staged_save(staged: Optional[tuple[str, Path]]) -> None:
        """Remove a staged temporary replay file without touching the target."""
        if not staged:
            return
        temp_name = staged[0]
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)

    def save(self, filepath: Optional[str] = None) -> str:
        """Persist replay buffer to JSON atomically via staging + os.replace."""
        temp_name, target_path = self.stage_save(filepath)
        return self.commit_staged_save(temp_name, target_path)

    def load(self, filepath: Optional[str] = None) -> int:
        """Load replay entries safely without partially replacing current state."""
        source = filepath or self.storage_path
        if not source:
            raise ValueError("No storage path specified for replay buffer loading.")

        path = Path(source)

        if not path.exists():
            return 0

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Malformed replay buffer JSON in '{path}' "
                f"(line {exc.lineno}, column {exc.colno}): {exc.msg}"
            ) from exc
        except (UnicodeDecodeError, OSError) as exc:
            raise ValueError(
                f"Unable to read replay buffer file '{path}': {exc}"
            ) from exc

        if not isinstance(data, list):
            raise ValueError(
                f"Invalid replay buffer file '{path}': expected a JSON list, "
                f"got {type(data).__name__}."
            )

        staged = ReplayBuffer(
            capacity=self.capacity,
            storage_path=self.storage_path,
            allow_pseudo_labels=self.allow_pseudo_labels,
            feature_columns=self.feature_columns,
        )

        try:
            loaded = staged.add_samples(data)
        except Exception as exc:
            raise ValueError(
                f"Invalid replay buffer records in '{path}': {exc}"
            ) from exc

        # Replace current state only after successful loading.
        self._buffer = staged._buffer
        self._key_to_index = staged._key_to_index

        return loaded