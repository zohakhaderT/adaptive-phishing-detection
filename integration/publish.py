import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib


def publish_model(model, version, models_dir):
    root = Path(models_dir)
    (root / "adapted").mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    rel = f"adapted/model_{version}_{now.strftime('%Y%m%dT%H%M%S%f')}.joblib"
    joblib.dump(model, root / rel)
    manifest = {"version": version, "path": rel, "format": "joblib",
                "updated_at": now.isoformat(),
                "sha256": hashlib.sha256((root / rel).read_bytes()).hexdigest()}
    with open(root / "adapted" / "history.jsonl", "a", encoding="utf-8") as history:
        history.write(json.dumps(manifest) + "\n")
    tmp = root / "active.json.tmp"
    tmp.write_text(json.dumps(manifest), encoding="utf-8")
    os.replace(tmp, root / "active.json")


def reset_active(models_dir):
    (Path(models_dir) / "active.json").unlink(missing_ok=True)
