import glob, pandas as pd
rows = []
for k in ("sudden", "gradual"):
    for s in range(5):
        d = pd.read_csv(f"evaluation/seed_runs/{k}_{s}/comparison.csv")
        rows.append(d.assign(drift=k, seed=s))
a = pd.concat(rows)
print(a.groupby(["drift", "strategy"])[["macro_f1", "recall", "precision", "updates", "labels_used"]].agg(["mean", "std"]).round(3).T.to_string())
w = a.pivot_table(index=["drift", "seed"], columns="strategy", values="macro_f1")
print(w.round(3).to_string())
