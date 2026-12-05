import json, os
from datetime import datetime, timezone
from pathlib import Path
import joblib

def publish_model(model, version, models_dir):
    root = Path(models_dir)
    (root / "adapted").mkdir(parents=True, exist_ok=True)
    rel = f"adapted/model_{version}.joblib"
    joblib.dump(model, root / rel)
    tmp = root / "active.json.tmp"
    tmp.write_text(json.dumps({"version": version, "path": rel, "format": "joblib",
                               "updated_at": datetime.now(timezone.utc).isoformat()}))
    os.replace(tmp, root / "active.json")

def reset_active(models_dir):
    (Path(models_dir) / "active.json").unlink(missing_ok=True)