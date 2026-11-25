#!/usr/bin/env python3
"""Fitness F2 (18 Nov 2026): score an unfinished game by what predicts a Wonder later, not by the age reached.

User's proposal: "late Imperial doesn't help much - what matters is resources (log transform), map explored, and technologies
researched". Data: the two-hour games (twohour_build_v11x.jsonl, twohour_build_v16.jsonl: 8 vectors x 30 test games x 2 engines,
7,200 s, with a snapshot every 600 s). For every game without a Wonder at 60 minutes, the snapshot at 3,600 s gives the state and
the label is whether its Wonder finished by 120 minutes.

Models (logistic regression, features standardized, L2 C = 1), scored by leave-one-map-out cross-validation (all games of one map
held out at a time, so a model cannot memorise a map):
  A  age only (what F's partial credit uses: 0.999 x (stage + progress) / 4)
  B  the user's three: log(1 + resources gathered), fraction of the map explored, technologies researched
  C  B + age + Wonder progress
Reported: AUC (probability a game that later finishes ranks above one that does not) and Brier score. F2 is then
  F2 = 1 + (3600 - t_wonder) / 3600       if the Wonder finishes within the hour (unchanged),
  F2 = 0.999 x P_B(Wonder within the next hour | state at 60 min)   otherwise,
with P_B the model B fitted on all games. Writes results_v11/fitness_f2.json.
"""
import json
import math
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(os.path.dirname(HERE), "results_v11")


def rows():
    out = []
    for b in ("build_v11x", "build_v16"):
        p = os.path.join(R, f"twohour_{b}.jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p):
            r = json.loads(line)
            g = r["game"]
            w = g.get("wonder")
            if w is not None and w >= 0 and w <= 3600:
                continue  # finished in the first hour: F already scores it
            s = next((x for x in g.get("snaps", []) if x["t"] == 3600), None)
            if s is None:
                continue
            out.append({"build": b, "cand": r["cand"], "map": g["map"], "seed": g["seed"],
                        "log_res": math.log1p(sum(s["gathered"])), "explored": s["explored"], "techs": len(s.get("techs", [])),
                        "age": s["age"], "wonder_prog": float(s.get("wonder", 0) or 0), "villagers": s["villagers"],
                        "y": int(w is not None and w >= 0), "t_wonder": w})
    return out


FEATS = {"A: age only": ["age"],
         "B: log resources + explored + techs": ["log_res", "explored", "techs"],
         "C: log resources + explored + techs + age + Wonder progress": ["log_res", "explored", "techs", "age", "wonder_prog"],
         "D: villagers only": ["villagers"],
         "E: log resources + explored + techs + villagers": ["log_res", "explored", "techs", "villagers"],
         "F: villagers + log resources + techs": ["villagers", "log_res", "techs"],
         "G: villagers + techs": ["villagers", "techs"]}


def cv(data, feats):
    X = np.array([[d[f] for f in feats] for d in data], float)
    y = np.array([d["y"] for d in data])
    maps = np.array([d["map"] for d in data])
    pred = np.zeros(len(data))
    for m in sorted(set(maps)):
        te, tr = maps == m, maps != m
        if len(set(y[tr])) < 2:
            pred[te] = y[tr].mean()
            continue
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        pred[te] = lr.predict_proba(sc.transform(X[te]))[:, 1]
    # within-game concordance: pairs of vectors on the same game (build, map, seed) where exactly one finishes in the second hour;
    # how often does the score rank the finisher higher (ties count half)? This is what matters when F compares candidates.
    conc = n = 0
    by_game = {}
    for i, d in enumerate(data):
        by_game.setdefault((d["build"], d["map"], d["seed"]), []).append(i)
    for idx in by_game.values():
        for a in idx:
            for b in idx:
                if y[a] == 1 and y[b] == 0:
                    n += 1
                    conc += 1.0 if pred[a] > pred[b] else (0.5 if pred[a] == pred[b] else 0.0)
    return {"auc": float(roc_auc_score(y, pred)), "brier": float(brier_score_loss(y, pred)), "base_rate": float(y.mean()),
            "within_game": conc / n if n else None, "within_pairs": n}


def main():
    data = rows()
    out = {"games": len(data), "finish_in_second_hour": int(sum(d["y"] for d in data)), "models": {}}
    for name, feats in FEATS.items():
        out["models"][name] = cv(data, feats)
    y = np.array([d["y"] for d in data])
    for key, model in (("F2_model", "B: log resources + explored + techs"), ("F2_villagers_model", "D: villagers only")):
        feats = FEATS[model]
        X = np.array([[d[f] for f in feats] for d in data], float)
        sc = StandardScaler().fit(X)
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X), y)
        out[key] = {"model": model, "features": feats, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_[0].tolist(),
                    "intercept": float(lr.intercept_[0])}
    feats = FEATS["B: log resources + explored + techs"]
    # how each feature differs between games that finish in the second hour and games that never finish
    out["feature_means"] = {f: {"finish": float(np.mean([d[f] for d in data if d["y"]])), "never": float(np.mean([d[f] for d in data if not d["y"]]))}
                            for f in ("log_res", "explored", "techs", "age", "villagers", "wonder_prog")}
    json.dump(out, open(os.path.join(R, "fitness_f2.json"), "w"), indent=1)
    print(f"{out['games']} games without a Wonder at 60 min; {out['finish_in_second_hour']} finish by 120 min")
    for k, v in out["models"].items():
        print(f"  {k:40s} AUC {v['auc']:.3f}  Brier {v['brier']:.3f}  within-game {v['within_game']:.3f} ({v['within_pairs']} pairs)")
    print("  F2 model (standardized coefficients):", dict(zip(feats, [round(c, 2) for c in out["F2_model"]["coef"]])), "intercept", round(out["F2_model"]["intercept"], 2))
    for f, v in out["feature_means"].items():
        print(f"  {f:12s} finish {v['finish']:.3f}  never {v['never']:.3f}")


if __name__ == "__main__":
    main()
