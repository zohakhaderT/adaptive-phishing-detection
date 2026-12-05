import json
import time
from pathlib import Path

from adaptation import AdaptationConfig, AdaptationPipeline, ModelUpdater

ROOT = Path(__file__).resolve().parents[1]
DEV_SEED = ROOT / "data" / "replay" / "development_seed.json"       # read only
RUN_REPLAY = ROOT / "evaluation" / "m3_runtime" / "replay.json"     # rewritten each run


class M3Updater:
    name = "Member 3 AdaptationPipeline (analyst_verified)"

    def __init__(self, seed=0):
        RUN_REPLAY.unlink(missing_ok=True)
        self.pipe = AdaptationPipeline(
            config=AdaptationConfig(label_mode="analyst_verified",
                                    replay_buffer_path=str(RUN_REPLAY)),
            model_updater=ModelUpdater(retrain_from_scratch=True))

    def seed(self, X=None, y=None):
        """Seed replay from M3's development partition, never from stream or test rows."""
        self.pipe.replay_buffer.add_samples(json.loads(DEV_SEED.read_text(encoding="utf-8")))
        self.pipe.replay_buffer.save()

    def __call__(self, event, data, model, predict_proba=None):
        t0 = time.perf_counter()
        payload = {**data, "label_source": "simulated_analyst",
                   "verification_method": "simulated_oracle"}
        r = self.pipe.run_adaptation(event, payload, pipeline=model)
        if r["status"] == "failed":
            raise RuntimeError(r["error"])
        return {"updated": r["updated"], "model": r["model"], "model_version": r["model_version"],
                "samples_used": r["new_samples_used"], "status": r["status"], "reason": r["reason"],
                "adaptation_seconds": time.perf_counter() - t0}
