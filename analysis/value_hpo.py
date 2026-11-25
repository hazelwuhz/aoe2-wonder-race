"""Value models with proper model selection (16 Nov 2026).

Target: will this game finish the Wonder by 3,600 s (classification), and its Wonder time
(regression, finished games only), from a game snapshot (features as value_models.py).
Data: every logged 1-hour game with snapshots (results_v4 + results_v5 + results_v6 datasets).

Protocol (no information from the test maps before the last step):
  1. Maps are split once (seed 0): 4 test maps (one per class: land, water, mixed, nomad) and 4
     validation maps; generator seeds are split the same way (1 test, 1 validation). Everything
     else is training.
  2. On the training maps, each model family's hyperparameters are tuned by 10-fold
     cross-validation grouped by game (no game split across folds).
  3. Each family's best configuration is refitted on all training rows and scored on the
     validation maps; the best family, and a soft-vote ensemble of the top three, are compared
     on validation and the winner is chosen there.
  4. The chosen model is refitted on training + validation and scored once on the test maps.
Families: logistic regression, random forest, gradient boosting, SVM (RBF), MLP, kNN.
Writes results_v8/value_hpo.json. Usage: python3 analysis/value_hpo.py [--budget-min 60]
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import value_models as vm  # noqa: E402

CLASSES = {"land": ["salt_marsh", "alpine_lakes", "socotra", "border_dispute", "chaos_pit", "enclosed", "crater"],
           "water": ["migration", "pacific_islands", "bog_islands", "crater_lake", "shipwreck"],
           "nomad": ["pilgrims", "nomad", "mired", "graupel", "water_nomad"],
           "mixed": ["city_of_lakes", "dorothea_quarry", "volcanic_island"]}

CLF = {
    "logistic": (lambda p: make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], max_iter=3000)), {"C": [0.01, 0.1, 1, 10]}),
    "random_forest": (lambda p: RandomForestClassifier(n_estimators=300, max_depth=p["max_depth"], min_samples_leaf=p["leaf"], n_jobs=2, random_state=0),
                      {"max_depth": [8, 16, None], "leaf": [1, 5, 20]}),
    "gbm": (lambda p: GradientBoostingClassifier(n_estimators=p["n"], max_depth=p["depth"], learning_rate=p["lr"], subsample=0.8, random_state=0),
            {"n": [150, 300], "depth": [2, 4], "lr": [0.05, 0.1]}),
    "svm_rbf": (lambda p: make_pipeline(StandardScaler(), SVC(C=p["C"], probability=False, random_state=0)), {"C": [0.3, 3]}),
    "mlp": (lambda p: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=p["h"], alpha=p["alpha"], max_iter=600, early_stopping=True, random_state=0)),
            {"h": [(64, 32), (128,)], "alpha": [1e-4, 1e-2]}),
    "knn": (lambda p: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=p["k"])), {"k": [5, 15, 45]}),
}
REG = {
    "ridge_linear": (lambda p: make_pipeline(StandardScaler(), Ridge(alpha=p["alpha"])), {"alpha": [0.1, 10, 1000]}),
    "random_forest": (lambda p: RandomForestRegressor(n_estimators=300, max_depth=p["max_depth"], min_samples_leaf=p["leaf"], n_jobs=2, random_state=0),
                      {"max_depth": [8, None], "leaf": [1, 10]}),
    "gbr": (lambda p: GradientBoostingRegressor(n_estimators=p["n"], max_depth=p["depth"], learning_rate=0.05, subsample=0.8, random_state=0),
            {"n": [200, 400], "depth": [2, 4]}),
    "svr": (lambda p: make_pipeline(StandardScaler(), SVR(C=p["C"])), {"C": [10, 100]}),
    "mlp": (lambda p: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=p["h"], max_iter=800, early_stopping=True, random_state=0)), {"h": [(64, 32), (128,)]}),
    "knn": (lambda p: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=p["k"])), {"k": [5, 25]}),
}


def score_clf(m, X):
    return m.decision_function(X) if not hasattr(m, "predict_proba") or isinstance(m[-1] if hasattr(m, "__getitem__") else m, SVC) else m.predict_proba(X)[:, 1]


def proba(m, X):
    last = m[-1] if hasattr(m, "steps") else m
    if isinstance(last, SVC):
        return 1 / (1 + np.exp(-m.decision_function(X)))
    return m.predict_proba(X)[:, 1]


def grid(space):
    keys = list(space)
    for vals in itertools.product(*[space[k] for k in keys]):
        yield dict(zip(keys, vals))


def subsample(idx, n, seed=0):
    return idx if len(idx) <= n else np.random.default_rng(seed).choice(idx, n, replace=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-min", type=float, default=60)
    a = ap.parse_args()
    t_start = time.time()
    paths = sorted(glob.glob(os.path.join(ROOT, "results_v4", "datasets", "*.jsonl")) + glob.glob(os.path.join(ROOT, "results_v5", "datasets", "*.jsonl")))
    games, df = vm.load(paths)
    df = df[df["horizon"] == 3600].reset_index(drop=True)
    X = vm.features(df, False).values
    y = df["y_wonder"].values
    groups = df["game"].values
    rng = np.random.default_rng(0)
    test_maps, val_maps = [], []
    for cls, maps in CLASSES.items():
        m = list(rng.permutation(maps))
        test_maps.append(m[0])
        val_maps.append(m[1])
    gens = list(rng.permutation([7000, 7001, 7002, 7003, 7004]))
    is_test = np.array([(mp in test_maps) or (mp == "gen" and games[g]["seed"] == gens[0]) for mp, g in zip(df["map"], groups)])
    is_val = np.array([(mp in val_maps) or (mp == "gen" and games[g]["seed"] == gens[1]) for mp, g in zip(df["map"], groups)])
    is_tr = ~(is_test | is_val)
    out = {"rows": int(len(df)), "games": int(df["game"].nunique()), "test_maps": test_maps + [f"gen {gens[0]}"], "val_maps": val_maps + [f"gen {gens[1]}"],
           "train_rows": int(is_tr.sum()), "val_rows": int(is_val.sum()), "test_rows": int(is_test.sum()), "classification": {}, "regression": {}}
    print(f"rows {len(df)} train {is_tr.sum()} val {is_val.sum()} test {is_test.sum()}; test maps {out['test_maps']}", flush=True)
    tr = np.where(is_tr)[0]
    per_family = a.budget_min * 60 / (len(CLF) + len(REG))
    # ---------------- classification
    best_cfg = {}
    for fam, (make, space) in CLF.items():
        t0 = time.time()
        res = []
        for p in grid(space):
            if time.time() - t0 > per_family:
                break
            oof = np.full(len(tr), np.nan)
            for f_tr, f_te in GroupKFold(10).split(tr, y[tr], groups[tr]):
                fit_idx = subsample(tr[f_tr], 6000 if fam == "svm_rbf" else 10 ** 9)
                if len(np.unique(y[fit_idx])) < 2:
                    continue
                m = make(p).fit(X[fit_idx], y[fit_idx])
                oof[f_te] = proba(m, X[tr[f_te]])
            ok = ~np.isnan(oof)
            auc = roc_auc_score(y[tr][ok], oof[ok])
            res.append({"params": {k: str(v) for k, v in p.items()}, "cv_auc": float(auc)})
            print(f"  clf {fam} {p} cv AUC {auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        best = max(res, key=lambda r: r["cv_auc"])
        best_cfg[fam] = next(p for p in grid(space) if {k: str(v) for k, v in p.items()} == best["params"])
        m = make(best_cfg[fam]).fit(X[subsample(tr, 6000 if fam == "svm_rbf" else 10 ** 9)], y[subsample(tr, 6000 if fam == "svm_rbf" else 10 ** 9)])
        pv = proba(m, X[is_val])
        out["classification"][fam] = {"grid": res, "best": best["params"], "cv_auc": best["cv_auc"], "val_auc": float(roc_auc_score(y[is_val], pv)),
                                      "val_brier": float(brier_score_loss(y[is_val], np.clip(pv, 0, 1)))}
        out["classification"][fam]["_val_pred"] = pv.tolist()
        print(f"clf {fam}: best {best['params']} cv {best['cv_auc']:.4f} val {out['classification'][fam]['val_auc']:.4f}", flush=True)
    ranked = sorted(CLF, key=lambda f: -out["classification"][f]["val_auc"])
    ens_val = np.mean([out["classification"][f]["_val_pred"] for f in ranked[:3]], axis=0)
    ens_auc = float(roc_auc_score(y[is_val], ens_val))
    choice = "ensemble" if ens_auc > out["classification"][ranked[0]]["val_auc"] else ranked[0]
    trv = np.where(is_tr | is_val)[0]
    if choice == "ensemble":
        pt = np.mean([proba(CLF[f][0](best_cfg[f]).fit(X[subsample(trv, 6000 if f == "svm_rbf" else 10 ** 9)], y[subsample(trv, 6000 if f == "svm_rbf" else 10 ** 9)]), X[is_test]) for f in ranked[:3]], axis=0)
    else:
        pt = proba(CLF[choice][0](best_cfg[choice]).fit(X[subsample(trv, 6000 if choice == "svm_rbf" else 10 ** 9)], y[subsample(trv, 6000 if choice == "svm_rbf" else 10 ** 9)]), X[is_test])
    yt = y[is_test]
    pred = pt >= 0.5
    out["classification"]["_selection"] = {"ranked_on_validation": ranked, "ensemble_of": ranked[:3], "ensemble_val_auc": ens_auc, "chosen": choice,
                                           "test_auc": float(roc_auc_score(yt, pt)) if len(np.unique(yt)) > 1 else None,
                                           "test_brier": float(brier_score_loss(yt, np.clip(pt, 0, 1))),
                                           "test_TPR": float(pred[yt == 1].mean()) if (yt == 1).any() else None, "test_TNR": float((~pred[yt == 0]).mean()) if (yt == 0).any() else None,
                                           "test_positive_rate": float(yt.mean())}
    for f in CLF:
        out["classification"][f].pop("_val_pred", None)
    print("classification selection", out["classification"]["_selection"], flush=True)
    # ---------------- regression (finished games: Wonder time)
    fin = y == 1
    yr = df["wonder_time"].values
    trr = np.where(is_tr & fin)[0]
    best_r = {}
    for fam, (make, space) in REG.items():
        t0 = time.time()
        res = []
        for p in grid(space):
            if time.time() - t0 > per_family:
                break
            oof = np.full(len(trr), np.nan)
            for f_tr, f_te in GroupKFold(10).split(trr, yr[trr], groups[trr]):
                fit_idx = subsample(trr[f_tr], 6000 if fam == "svr" else 10 ** 9)
                m = make(p).fit(X[fit_idx], yr[fit_idx])
                oof[f_te] = m.predict(X[trr[f_te]])
            res.append({"params": {k: str(v) for k, v in p.items()}, "cv_mae": float(mean_absolute_error(yr[trr], oof)), "cv_r2": float(r2_score(yr[trr], oof))})
            print(f"  reg {fam} {p} cv MAE {res[-1]['cv_mae']:.0f}", flush=True)
        best = min(res, key=lambda r: r["cv_mae"])
        best_r[fam] = next(p for p in grid(space) if {k: str(v) for k, v in p.items()} == best["params"])
        m = make(best_r[fam]).fit(X[subsample(trr, 6000 if fam == "svr" else 10 ** 9)], yr[subsample(trr, 6000 if fam == "svr" else 10 ** 9)])
        vi = is_val & fin
        pv = m.predict(X[vi])
        out["regression"][fam] = {"grid": res, "best": best["params"], "cv_mae": best["cv_mae"], "val_mae": float(mean_absolute_error(yr[vi], pv)) if vi.any() else None,
                                  "val_r2": float(r2_score(yr[vi], pv)) if vi.sum() > 2 else None}
        print(f"reg {fam}: best {best['params']} cv MAE {best['cv_mae']:.0f} val MAE {out['regression'][fam]['val_mae']}", flush=True)
    rr = sorted([f for f in REG if out["regression"][f]["val_mae"] is not None], key=lambda f: out["regression"][f]["val_mae"])
    if rr:
        f = rr[0]
        trv_f = np.where((is_tr | is_val) & fin)[0]
        ti = is_test & fin
        m = REG[f][0](best_r[f]).fit(X[subsample(trv_f, 6000 if f == "svr" else 10 ** 9)], yr[subsample(trv_f, 6000 if f == "svr" else 10 ** 9)])
        pt = m.predict(X[ti]) if ti.any() else np.array([])
        out["regression"]["_selection"] = {"chosen": f, "test_mae": float(mean_absolute_error(yr[ti], pt)) if ti.any() else None,
                                           "test_r2": float(r2_score(yr[ti], pt)) if ti.sum() > 2 else None, "test_rows": int(ti.sum())}
    out["wall_minutes"] = (time.time() - t_start) / 60
    os.makedirs(os.path.join(ROOT, "results_v8"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results_v8", "value_hpo.json"), "w"), indent=1, default=str)
    print("done", out.get("regression", {}).get("_selection"), f"{out['wall_minutes']:.0f} min", flush=True)


if __name__ == "__main__":
    main()
