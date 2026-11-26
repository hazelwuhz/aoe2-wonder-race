"""Benchmark snapshot predictors using leave-one-map-out validation.

The archived policy supplies the outcome label. Runtime is repeated scalar
inference, including feature extraction. Historical full-game times provide
context and do not measure the incremental rollout from a snapshot.
"""

import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parents[1] / "results_v11"
data = []
for line in (root / "twohour_build_v16.jsonl").read_text().splitlines():
    row = json.loads(line)
    game = row["game"]
    if game["wonder"] is not None and 0 <= game["wonder"] <= 3600:
        continue
    snapshot = next((s for s in game["snaps"] if s["t"] == 3600), None)
    if snapshot is not None:
        data.append((game, snapshot))
groups = np.array([game["map"] for game, _ in data])
y = np.array([game["wonder"] is not None and game["wonder"] >= 0 for game, _ in data])
print("n", len(y), "finish", sum(y), "groups", len(set(groups)))
print("model,auc,brier,us_per_snapshot")
for label, extract in {
    "Age": lambda s: [s["age"]],
    "Villagers": lambda s: [s["villagers"]],
    "Resource/tech/exploration": lambda s: [math.log1p(sum(s["gathered"])), len(s["techs"]), s["explored"]],
    "Wonder readiness": lambda s: [s["age"], s["villagers"], s["wonder"], s["stock"][1], s["stock"][2], s["stock"][3]],
}.items():
    X = np.array([extract(s) for _, s in data])
    pred = np.zeros(len(y))
    for group in sorted(set(groups)):
        test = groups == group
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[~test], y[~test])
        pred[test] = model.predict_proba(X[test])[:, 1]
    snapshot = data[0][1]
    start = time.perf_counter()
    for _ in range(4000):
        model.predict_proba([extract(snapshot)])
    microseconds = (time.perf_counter() - start) / 4000 * 1e6
    print(f"{label},{roc_auc_score(y,pred):.3f},{brier_score_loss(y,pred):.3f},{microseconds:.0f}")
print("median historical end-to-end game wall s",statistics.median(g["wall"] for g,_ in data))
