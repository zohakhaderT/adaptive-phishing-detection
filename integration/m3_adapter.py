import time
from adaptation import AdaptationConfig, AdaptationPipeline, ModelUpdater


class M3Updater:
    name = "Member 3 AdaptationPipeline (analyst_verified)"

    def __init__(self, seed=0):
        self.pipe = AdaptationPipeline(
            config=AdaptationConfig(label_mode="analyst_verified"),
            model_updater=ModelUpdater(retrain_from_scratch=True))

    def seed(self, X, y, n=500):
        pick = X.sample(min(n, len(X)), random_state=0).index
        self.pipe.replay_buffer.add_samples(
            [{"features": X.loc[i].to_dict(), "label": int(y.loc[i]), "verified": True} for i in pick])

    def __call__(self, event, data, model, predict_proba=None):
        t0 = time.perf_counter()
        r = self.pipe.run_adaptation(event, data, pipeline=model)
        if r["status"] == "failed":
            raise RuntimeError(r["error"])
        return {"updated": r["updated"], "model": r["model"], "model_version": r["model_version"],
                "samples_used": r["new_samples_used"], "status": r["status"], "reason": r["reason"],
                "adaptation_seconds": time.perf_counter() - t0}