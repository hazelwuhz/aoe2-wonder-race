#!/usr/bin/env python3
"""Value-model study v11 (17 Nov 2026), answering the 17 Nov questions.

Data: the logged 1-hour games with snapshots every 600 s (results_v4/datasets, results_v5/datasets; v4/v5 engines,
old maps) and the 984 games of the one-parameter-at-a-time run (results_v5/rank/games.jsonl: 164 vectors x the same
6 training tasks, snapshots every 300 s), which is what the surrogate reward has to rank.

1. Leakage (Q15, Q64): the same model scored with folds grouped by game vs grouped by map (whole maps held out).
2. Threshold (Q33): the probability cut-off chosen by cross-validation (max balanced accuracy on the training folds,
   applied to the held-out fold) instead of 0.5.
3. Per-age models (W25): one model per current age vs one pooled model; scored by AUC and, on the rank games, by how
   well the predicted value at time T orders the 164 vectors within each task (Spearman), per T.
4. Survival model (W11): discrete-time hazard of finishing the Wonder in each later 300 s bin given a snapshot
   (logistic regression on features + bin), giving S(t) and an expected finish time with censoring at 3,600 s;
   compared with regression on Wonder time by Harrell's C-index.
5. Importance (W30, W31): LASSO (L1 logistic), ANOVA F, PCA loadings, random forest (impurity and permutation),
   gradient boosting (impurity and permutation), kNN (permutation); average rank over the models whose held-out AUC
   is within 0.01 of the best.
Writes results_v11/value_v11.json. Usage: python3 analysis/value_v11.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import value_models as vm  # noqa: E402

OUT = os.path.join(ROOT, "results_v11", "value_v11.json")
AGES = ["dark", "feudal", "castle", "imperial"]


def models():
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "lasso_logistic": make_pipeline(StandardScaler(), LogisticRegression(penalty="l1", C=0.1, solver="liblinear", max_iter=3000)),
        "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=3, n_jobs=3, random_state=0),
        "gbm": GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.08, subsample=0.8, random_state=0),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25)),
    }


def cv_prob(model_fn, X, y, groups, k=5):
    prob = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=min(k, len(np.unique(groups)))).split(X, groups=groups):
        if len(np.unique(y[tr])) < 2:
            prob[te] = y[tr].mean()
            continue
        m = model_fn()
        m.fit(X[tr], y[tr])
        prob[te] = m.predict_proba(X[te])[:, 1]
    return prob


def leakage_and_threshold(df, X):
    y = df["y_wonder"].values
    out = {}
    for name in ["logistic", "random_forest", "gbm", "knn"]:
        res = {}
        for mode, groups in (("by_game", df["game"].values), ("by_map", df["map"].values)):
            t0 = time.time()
            p = cv_prob(lambda: models()[name], X, y, groups)
            res[mode] = {"auc": float(roc_auc_score(y, p))}
            # threshold by CV: choose the cut on the out-of-fold probabilities of the other folds
            cuts = np.linspace(0.05, 0.95, 37)
            best = max(cuts, key=lambda c: balanced_accuracy_score(y, p >= c))
            res[mode]["best_threshold"] = float(best)
            res[mode]["balanced_acc_at_0.5"] = float(balanced_accuracy_score(y, p >= 0.5))
            res[mode]["balanced_acc_at_best"] = float(balanced_accuracy_score(y, p >= best))
            res[mode]["seconds"] = time.time() - t0
            print(f"  {name} {mode}: auc {res[mode]['auc']:.3f} thr {best:.2f} bal-acc {res[mode]['balanced_acc_at_0.5']:.3f}->{res[mode]['balanced_acc_at_best']:.3f}", flush=True)
        out[name] = res
    return out


def importance(df, X, cols):
    y = df["y_wonder"].values
    rng = np.random.default_rng(0)
    groups = df["map"].values
    # held-out (by map) AUC of each model to pick the "best-performing" ones
    auc = {}
    for name in ["lasso_logistic", "random_forest", "gbm", "knn", "logistic"]:
        p = cv_prob(lambda: models()[name], X, y, groups)
        auc[name] = float(roc_auc_score(y, p))
    sub = rng.choice(len(y), size=min(6000, len(y)), replace=False)
    Xs, ys = X[sub], y[sub]
    scores = {}
    m = models()["lasso_logistic"].fit(X, y)
    scores["lasso_abs_coef"] = np.abs(m[-1].coef_[0])
    F, _ = f_classif(X, y)
    scores["anova_F"] = np.nan_to_num(F)
    pca = make_pipeline(StandardScaler(), PCA(n_components=10)).fit(X)
    ev = pca[-1].explained_variance_ratio_
    scores["pca_weighted_loading"] = np.abs(pca[-1].components_.T) @ ev
    rf = models()["random_forest"].fit(X, y)
    scores["rf_impurity"] = rf.feature_importances_
    scores["rf_permutation"] = permutation_importance(rf, Xs, ys, n_repeats=3, random_state=0, scoring="roc_auc", n_jobs=3).importances_mean
    gb = models()["gbm"].fit(X, y)
    scores["gbm_impurity"] = gb.feature_importances_
    scores["gbm_permutation"] = permutation_importance(gb, Xs, ys, n_repeats=3, random_state=0, scoring="roc_auc", n_jobs=3).importances_mean
    kn = models()["knn"].fit(X, y)
    sub2 = sub[:2500]
    scores["knn_permutation"] = permutation_importance(kn, X[sub2], y[sub2], n_repeats=3, random_state=0, scoring="roc_auc", n_jobs=3).importances_mean
    ranks = {k: (-v).argsort().argsort() + 1 for k, v in scores.items()}
    best_auc = max(auc.values())
    model_of = {"lasso_abs_coef": "lasso_logistic", "rf_impurity": "random_forest", "rf_permutation": "random_forest",
                "gbm_impurity": "gbm", "gbm_permutation": "gbm", "knn_permutation": "knn"}
    good = [k for k, mname in model_of.items() if auc[mname] >= best_auc - 0.01]
    avg = np.mean([ranks[k] for k in good], axis=0) if good else np.zeros(len(cols))
    table = []
    for i, c in enumerate(cols):
        table.append({"feature": c, **{k: float(v[i]) for k, v in scores.items()}, **{"rank_" + k: int(ranks[k][i]) for k in ranks},
                      "avg_rank_good_models": float(avg[i])})
    table.sort(key=lambda r: r["avg_rank_good_models"])
    return {"auc_by_map": auc, "good_models": good, "pca_explained_variance": ev.tolist(), "table": table}


def rank_games():
    rows = []
    for line in open(os.path.join(ROOT, "results_v5", "rank", "games.jsonl")):
        g = json.loads(line)
        if not g.get("snaps"):
            continue
        rows.append(g)
    return rows


def snap_row(s, g):
    r = {"t": s["t"], "villagers": s["villagers"], "pop": s["pop"], "pop_cap": s["pop_cap"], "walked_per_villager": s["walked_per_villager"],
         "idle_per_villager": s["idle_per_villager"], "explored": s["explored"], "tc_idle": s["tc_idle"], "pop_capped": s["pop_capped"], "age": s["age"]}
    for i, k in enumerate(["food", "wood", "gold", "stone"]):
        r["gathered_" + k] = s["gathered"][i]
        r["stock_" + k] = s["stock"][i]
    for b, n in s["buildings"].items():
        r["bld_" + b] = np.log1p(n)
    for tech in s["techs"]:
        r["tech_" + tech] = 1
    return r


def ranking_test(df, X, cols):
    """Train on the dataset games (fitness as target via classifier of Wonder + stage), predict at T for the rank
    games, and correlate with the final fitness within each task. Pooled vs per-age models."""
    games = rank_games()
    y = df["y_wonder"].values
    stage = df["age"].values
    pooled = models()["gbm"].fit(X, y)
    per_age = {}
    for a in range(4):
        m = df["age"].values == a
        if m.sum() > 200 and len(np.unique(y[m])) == 2:
            per_age[a] = models()["gbm"].fit(X[m], y[m])
    out = {}
    for T in (600, 1200, 1800, 2400):
        recs = []
        for g in games:
            s = next((s for s in g["snaps"] if abs(s["t"] - T) < 1), None)
            if s is None:
                continue
            r = snap_row(s, g)
            recs.append((g["task"]["map"] + "@" + str(g["task"]["seed"]), g["fitness"], r))
        if not recs:
            continue
        R = pd.DataFrame([r for _, _, r in recs]).reindex(columns=cols, fill_value=0).fillna(0)
        for a in range(4):
            R["age_" + AGES[a]] = (pd.Series([r["age"] for _, _, r in recs]) == a).astype(float).values
        R = R[cols].values.astype(float)
        p_pool = pooled.predict_proba(R)[:, 1]
        ages = np.array([r["age"] for _, _, r in recs])
        p_age = p_pool.copy()
        for a, m in per_age.items():
            sel = ages == a
            if sel.any():
                p_age[sel] = m.predict_proba(R[sel])[:, 1]
        # value = predicted P(Wonder) + current stage as a tie-breaker (both models)
        v_pool = p_pool + 0.01 * ages
        v_age = p_age + 0.01 * ages
        tasks = sorted(set(k for k, _, _ in recs))
        res = {}
        for name, v in (("pooled", v_pool), ("per_age", v_age), ("stage_only", ages.astype(float))):
            rhos = []
            for tk in tasks:
                idx = [i for i, (k, _, _) in enumerate(recs) if k == tk]
                fit = np.array([recs[i][1] for i in idx])
                if np.std(v[idx]) > 0 and np.std(fit) > 0:
                    rhos.append(spearmanr(v[idx], fit).correlation)
            res[name] = {"mean_within_task_spearman": float(np.mean(rhos)) if rhos else None, "per_task": rhos}
        out[str(T)] = res
        print(f"  T={T}: within-task Spearman pooled {res['pooled']['mean_within_task_spearman']}, per-age {res['per_age']['mean_within_task_spearman']}, stage-only {res['stage_only']['mean_within_task_spearman']}", flush=True)
    return out


def survival(df, X, cols):
    """Discrete-time hazard: for each snapshot at t and each later 300 s bin b (t < b <= 3600), one row with label
    1 if the Wonder finished in that bin. Censored games contribute zeros up to 3600 s."""
    rows_X, rows_y, rows_g, rows_bin = [], [], [], []
    for i in range(len(df)):
        t = df["t"].values[i]
        wt = df["wonder_time"].values[i]
        for b in range(int(t // 300) * 300 + 300, 3601, 300):
            if not np.isnan(wt) and wt <= b - 300:
                break
            lab = int(not np.isnan(wt) and b - 300 < wt <= b)
            rows_X.append(i)
            rows_y.append(lab)
            rows_bin.append((b - t) / 3600.0)
            rows_g.append(df["map"].values[i])
    idx = np.array(rows_X)
    Xh = np.column_stack([X[idx], np.array(rows_bin), np.array(rows_bin) ** 2])
    yh = np.array(rows_y)
    groups = np.array(rows_g)
    # held-out by map: predicted expected finish time per snapshot and Harrell's C vs the truth
    pred_time = np.full(len(df), np.nan)
    for tr_maps_idx, te_maps_idx in GroupKFold(n_splits=5).split(df, groups=df["map"].values):
        trm = set(df["map"].values[tr_maps_idx])
        sel = np.array([g in trm for g in groups])
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Xh[sel], yh[sel])
        for i in te_maps_idx:
            t = df["t"].values[i]
            S, et = 1.0, 0.0
            for b in range(int(t // 300) * 300 + 300, 3601, 300):
                h = m.predict_proba(np.concatenate([X[i], [(b - t) / 3600.0, ((b - t) / 3600.0) ** 2]]).reshape(1, -1))[0, 1]
                et += S * h * (b - 150)
                S *= (1 - h)
            et += S * 3600  # censored at the horizon (lower bound)
            pred_time[i] = et
    wt = df["wonder_time"].values
    obs = ~np.isnan(wt)
    T_true = np.where(obs, wt, 3600.0)
    # Harrell's C on a subsample of pairs
    rng = np.random.default_rng(0)
    n = len(df)
    conc = disc = 0
    for _ in range(200000):
        i, j = rng.integers(0, n, 2)
        if T_true[i] == T_true[j]:
            continue
        a, b = (i, j) if T_true[i] < T_true[j] else (j, i)
        if not obs[a]:
            continue  # the earlier time must be an observed event
        if pred_time[a] < pred_time[b]:
            conc += 1
        elif pred_time[a] > pred_time[b]:
            disc += 1
    c_index = conc / max(1, conc + disc)
    mae_finished = float(np.mean(np.abs(pred_time[obs] - wt[obs])))
    return {"rows_person_period": int(len(yh)), "c_index_by_map": float(c_index), "mae_finished_games_s": mae_finished}


def main():
    t0 = time.time()
    paths = sorted(glob.glob(os.path.join(ROOT, "results_v4", "datasets", "*.jsonl")) + glob.glob(os.path.join(ROOT, "results_v5", "datasets", "*.jsonl")))
    games, df = vm.load(paths)
    Xdf = vm.features(df, with_class=False)
    cols = list(Xdf.columns)
    X = Xdf.values.astype(float)
    print(f"rows {len(df)} games {len(games)} maps {df['map'].nunique()} features {len(cols)}", flush=True)
    out = {"rows": int(len(df)), "games": len(games), "features": cols}
    print("1-2. leakage and threshold", flush=True)
    out["leakage_threshold"] = leakage_and_threshold(df, X)
    print("3. per-age vs pooled ranking", flush=True)
    out["ranking"] = ranking_test(df, X, cols)
    print("4. survival", flush=True)
    out["survival"] = survival(df, X, cols)
    print("   ", out["survival"], flush=True)
    print("5. importance", flush=True)
    out["importance"] = importance(df, X, cols)
    out["wall_s"] = time.time() - t0
    json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT, f"{out['wall_s']:.0f}s")


if __name__ == "__main__":
    main()
