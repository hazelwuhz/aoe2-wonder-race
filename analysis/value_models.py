"""Value approximation from C++ game snapshots (15 Nov 2026).

Data: every game played by the C++ searches (aoe2sim ... --dataset FILE.jsonl). Each game
line has snapshots every 600 s and the outcome. One row = one (game, snapshot time).

Predictors (as requested): time, number of villagers, population and cap, amount of each
resource gathered (and in stock), age (dark/feudal/castle/imperial, one-hot), average
distance walked per villager, average idle seconds per villager, fraction of map explored,
Town Center idle seconds, pop-capped seconds, count of each building (log1p), and whether
each technology is researched. Map class is added as a one-hot as well (reported both ways).

Classification targets: will the game reach Feudal / Castle / Imperial, and will it complete
the Wonder, by the 3600 s horizon. For an age target, only rows where that age is not yet
reached are used (otherwise the label is known).
Models: logistic regression, random forest, gradient boosting, SVM (RBF), MLP, kNN.

Regression target: Wonder completion time, two ways.
  A) drop rows whose game did not complete the Wonder;
  B) keep them and impute: worst observed completion time plus an estimate of how far the
     maximum lies beyond it. The estimate uses the top order statistics: for an upper tail
     that is locally uniform, the MLE of the endpoint is the sample maximum, and its
     quantile-spacing bias correction is (x_(n) - x_(n-k)) / k (Robson & Whitlock 1964 for
     k = 1). Imputed value = max(horizon, x_(n) + (x_(n) - x_(n-k)) / k), k = 5. An
     unfinished game ran out the horizon, so its true time is at least the horizon.
Models: gradient boosting, linear regression on PCA components, random forest, kNN, SVR.

Cross-validation is grouped by game (all snapshots of a game in the same fold) so that the
score is not inflated by near-duplicate rows. A second split holds out whole maps.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.compose import TransformedTargetRegressor
import time

HERE = os.path.dirname(os.path.abspath(__file__))
AGES = ["dark", "feudal", "castle", "imperial"]


def load(paths):
    games, rows = [], []
    for p in paths:
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            try:
                g = json.loads(line)
            except json.JSONDecodeError:
                continue
            gid = len(games)
            games.append(g)
            for s in g["snaps"]:
                r = {"game": gid, "map": g["map"], "class": g["class"], "civ": g["civ"], "tag": g["tag"], "t": s["t"],
                     "villagers": s["villagers"], "pop": s["pop"], "pop_cap": s["pop_cap"], "age": s["age"],
                     "walked_per_villager": s["walked_per_villager"], "idle_per_villager": s["idle_per_villager"],
                     "explored": s["explored"], "tc_idle": s["tc_idle"], "pop_capped": s["pop_capped"]}
                for i, k in enumerate(["food", "wood", "gold", "stone"]):
                    r["gathered_" + k] = s["gathered"][i]
                    r["stock_" + k] = s["stock"][i]
                for b, n in s["buildings"].items():
                    r["bld_" + b] = np.log1p(n)
                for tech in s["techs"]:
                    r["tech_" + tech] = 1
                h = g["horizon"]
                r["y_feudal"] = int(g["feudal"] >= 0)
                r["y_castle"] = int(g["castle"] >= 0)
                r["y_imperial"] = int(g["imperial"] >= 0)
                r["y_wonder"] = int(g["wonder"] >= 0)
                r["wonder_time"] = g["wonder"] if g["wonder"] >= 0 else np.nan
                r["horizon"] = h
                rows.append(r)
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c.startswith("bld_") or c.startswith("tech_"):
            df[c] = df[c].fillna(0)
    return games, df


def features(df, with_class):
    base = ["t", "villagers", "pop", "pop_cap", "walked_per_villager", "idle_per_villager", "explored", "tc_idle", "pop_capped"]
    base += [c for c in df.columns if c.startswith("gathered_") or c.startswith("stock_") or c.startswith("bld_") or c.startswith("tech_")]
    X = df[base].astype(float).copy()
    for a in range(4):
        X["age_" + AGES[a]] = (df["age"] == a).astype(float)
    if with_class:
        for c in ["gen", "land", "water", "mixed", "nomad"]:
            X["class_" + c] = (df["class"] == c).astype(float)
    return X


def classifiers():
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=2, random_state=0),
        "gbm": GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.08, subsample=0.8, random_state=0),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(C=2.0, random_state=0)),  # scored by decision_function
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800, early_stopping=True, random_state=0)),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    }


def regressors(n_features):
    return {
        "gbr": GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.08, subsample=0.8, random_state=0),
        "linear_pca": make_pipeline(StandardScaler(), PCA(n_components=min(15, n_features)), LinearRegression()),
        "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=2, random_state=0),
        "knn": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=15)),
        "svr": TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.05)), transformer=StandardScaler()),
    }


def cv_splits(df, mode, k=5):
    groups = df["game"].values if mode == "by_game" else df["map"].values
    n_groups = len(np.unique(groups))
    return list(GroupKFold(n_splits=min(k, n_groups)).split(df, groups=groups))


def run_classification(df, X, mode):
    out = {}
    for target, need_age in [("y_feudal", 1), ("y_castle", 2), ("y_imperial", 3), ("y_wonder", 4)]:
        mask = (df["age"] < need_age).values if need_age <= 3 else (df["y_wonder"].notna()).values
        if target == "y_wonder":
            mask = np.ones(len(df), bool)
        d, Xm = df[mask].reset_index(drop=True), X[mask].reset_index(drop=True)
        y = d[target].values
        if len(np.unique(y)) < 2 or len(d) < 40:
            out[target] = {"skipped": f"rows {len(d)}, classes {np.unique(y).tolist()}"}
            continue
        res = {"rows": int(len(d)), "positive_rate": float(y.mean())}
        for name, model in classifiers().items():
            t0 = time.time()
            Xs = Xm.values
            prob = np.full(len(d), np.nan)
            for tr, te in cv_splits(d, mode):
                if len(np.unique(y[tr])) < 2:
                    prob[te] = y[tr].mean()
                    continue
                m = model
                if name == "svm_rbf" and len(tr) > 3000:  # SVC is O(n^2); subsample the training fold
                    sel = np.random.default_rng(0).choice(tr, 3000, replace=False)
                    m.fit(Xs[sel], y[sel])
                else:
                    m.fit(Xs[tr], y[tr])
                if name == "svm_rbf":  # decision value; 0 is the class boundary
                    prob[te] = 1.0 / (1.0 + np.exp(-m.decision_function(Xs[te])))
                else:
                    prob[te] = m.predict_proba(Xs[te])[:, 1]
            ok = ~np.isnan(prob)
            res[name] = {"auc": float(roc_auc_score(y[ok], prob[ok])) if len(np.unique(y[ok])) > 1 else None,
                         "accuracy": float(accuracy_score(y[ok], prob[ok] >= 0.5))}
            print(f"  {target} {name}: auc {res[name]['auc']:.3f} acc {res[name]['accuracy']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        out[target] = res
    return out


def impute_value(times, horizon, k=5):
    x = np.sort(times)
    n = len(x)
    k = max(1, min(k, n - 1))
    spacing = (x[-1] - x[-1 - k]) / k
    return float(max(horizon, x[-1] + spacing)), float(x[-1]), float(spacing)


def run_regression(df, X, mode):
    out = {}
    finished = df["y_wonder"].values == 1
    times = df.loc[finished, "wonder_time"].values
    if finished.sum() < 40:
        return {"skipped": f"only {int(finished.sum())} rows with a finished Wonder"}
    horizon = float(df["horizon"].max())
    imp, worst, spacing = impute_value(np.unique(times), horizon)
    variants = {
        "A_drop_unfinished": (df[finished].reset_index(drop=True), X[finished].reset_index(drop=True), df.loc[finished, "wonder_time"].values),
        "B_impute_unfinished": (df.reset_index(drop=True), X.reset_index(drop=True), np.where(finished, df["wonder_time"].values, imp)),
    }
    for vname, (d, Xm, y) in variants.items():
        res = {"rows": int(len(d)), "imputed_value": imp if vname.startswith("B") else None,
               "worst_observed": worst, "tail_spacing": spacing, "baseline_mae_predict_mean": float(np.mean(np.abs(y - y.mean())))}
        for name, model in regressors(Xm.shape[1]).items():
            t0 = time.time()
            pred = np.full(len(d), np.nan)
            for tr, te in cv_splits(d, mode):
                m = model
                if name == "svr" and len(tr) > 4000:
                    sel = np.random.default_rng(0).choice(tr, 4000, replace=False)
                    m.fit(Xm.values[sel], y[sel])
                else:
                    m.fit(Xm.values[tr], y[tr])
                pred[te] = m.predict(Xm.values[te])
            res[name] = {"mae_s": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred))}
            print(f"  {vname} {name}: MAE {res[name]['mae_s']:.0f}s R2 {res[name]['r2']:.3f} ({time.time() - t0:.0f}s)", flush=True)
            if vname.startswith("B"):
                fin = d["y_wonder"].values == 1
                res[name]["mae_on_finished_s"] = float(mean_absolute_error(y[fin], pred[fin]))
        out[vname] = res
    return out


def main():
    paths = sys.argv[1:] or glob.glob(os.path.join(HERE, "..", "results_v2", "datasets", "*.jsonl"))
    games, df = load(paths)
    print(f"games {len(games)}, rows {len(df)}, wonder rate {np.mean([g['wonder'] >= 0 for g in games]):.3f}")
    report = {"games": len(games), "rows": int(len(df)), "files": [os.path.basename(p) for p in paths], "results": {}}
    for with_class in (False, True):
        X = features(df, with_class)
        for mode in ("by_game", "by_map"):
            key = f"{'with' if with_class else 'no'}_map_class__cv_{mode}"
            print("==", key)
            r = {"classification": run_classification(df, X, mode), "regression": run_regression(df, X, mode)}
            report["results"][key] = r
            print(json.dumps(r, indent=1)[:3000])
    json.dump(report, open(os.path.join(HERE, "value_models_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
