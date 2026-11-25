"""Coefficients, standard errors, confidence intervals, diagnostics and feature importances for the
value models (16 Nov 2026).

Data: the same games and snapshot features value_models.py used (results_v4/datasets, one row per
game snapshot every 600 s). A reduced, interpretable feature set is used for the coefficient
tables; continuous features are standardized, so a coefficient is the effect of one standard
deviation. Rows from the same game are not independent, so standard errors are cluster-robust by
game (statsmodels cov_type="cluster").

Classification (logistic regression), one model per target: reach Feudal / Castle / Imperial by the
horizon (rows taken before that age), complete the Wonder (all rows). Reported: coefficient, SE, z,
p, 95% CI, odds ratio; McFadden pseudo-R2, log-likelihood, LLR test, AIC/BIC, in-sample AUC,
5-fold cross-validated AUC (grouped by game), Brier score, Hosmer-Lemeshow decile test, VIF.

Regression (OLS) on Wonder completion time: A) finished games only; B) unfinished games imputed
(value_models.py rule). Reported: coefficients with cluster-robust SE and CI; R2, adjusted R2, F,
AIC/BIC, cross-validated MAE, Breusch-Pagan (heteroskedasticity), Jarque-Bera (residual
normality), Durbin-Watson, condition number, VIF, Cook's distance; residual-vs-fitted and QQ data.

Importance: random forest and gradient boosting on the full feature set, impurity importance and
permutation importance on held-out folds (grouped by game), 5 folds x 5 repeats, mean and 95% CI.

Usage: python3 analysis/value_stats.py [dataset.jsonl ...]  -> results_v5/value_stats.json
"""
from __future__ import annotations

import glob
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import value_models as vm  # noqa: E402

warnings.filterwarnings("ignore")

FEATURES = [
    ("t", "game time (min)", lambda d: d["t"] / 60),
    ("villagers", "villagers", lambda d: d["villagers"]),
    ("idle_per_villager", "idle s per villager", lambda d: d["idle_per_villager"]),
    ("explored", "map explored (fraction)", lambda d: d["explored"]),
    ("pop_capped", "s at pop cap", lambda d: d["pop_capped"]),
    ("gathered_food", "food gathered (k)", lambda d: d["gathered_food"] / 1000),
    ("gathered_wood", "wood gathered (k)", lambda d: d["gathered_wood"] / 1000),
    ("gathered_gold", "gold gathered (k)", lambda d: d["gathered_gold"] / 1000),
    ("gathered_stone", "stone gathered (k)", lambda d: d["gathered_stone"] / 1000),
    ("stock_food", "food in stock (k)", lambda d: d["stock_food"] / 1000),
    ("stock_wood", "wood in stock (k)", lambda d: d["stock_wood"] / 1000),
    ("stock_gold", "gold in stock (k)", lambda d: d["stock_gold"] / 1000),
    ("stock_stone", "stone in stock (k)", lambda d: d["stock_stone"] / 1000),
    ("age_feudal", "in Feudal", lambda d: (d["age"] == 1).astype(float)),
    ("age_castle", "in Castle", lambda d: (d["age"] == 2).astype(float)),
    ("age_imperial", "in Imperial", lambda d: (d["age"] == 3).astype(float)),
    ("bld_house", "houses (log1p)", lambda d: d.get("bld_house", 0)),
    ("bld_farm", "farms (log1p)", lambda d: d.get("bld_farm", 0)),
    ("bld_lumber_camp", "lumber camps (log1p)", lambda d: d.get("bld_lumber_camp", 0)),
    ("bld_mining_camp", "mining camps (log1p)", lambda d: d.get("bld_mining_camp", 0)),
    ("bld_market", "market (log1p)", lambda d: d.get("bld_market", 0)),
    ("bld_blacksmith", "blacksmith (log1p)", lambda d: d.get("bld_blacksmith", 0)),
    ("bld_university", "university (log1p)", lambda d: d.get("bld_university", 0)),
    ("bld_monastery", "monastery (log1p)", lambda d: d.get("bld_monastery", 0)),
    ("tech_wheelbarrow", "Wheelbarrow", lambda d: d.get("tech_wheelbarrow", 0)),
    ("tech_double_bit_axe", "Double-Bit Axe", lambda d: d.get("tech_double_bit_axe", 0)),
]
BINARY = {"age_feudal", "age_castle", "age_imperial", "tech_wheelbarrow", "tech_double_bit_axe"}


def design(df, drop_const=True):
    X = pd.DataFrame({k: np.asarray(f(df), dtype=float) for k, _, f in FEATURES})
    X = X.fillna(0)
    keep = [c for c in X.columns if X[c].std() > 1e-9] if drop_const else list(X.columns)
    X = X[keep]
    means, sds = X.mean(), X.std().replace(0, 1)
    Z = X.copy()
    for c in Z.columns:
        if c not in BINARY:
            Z[c] = (X[c] - means[c]) / sds[c]
    return Z, means, sds


def vif(Z):
    A = sm.add_constant(Z.values, has_constant="add")
    return {c: float(variance_inflation_factor(A, i + 1)) for i, c in enumerate(Z.columns)}


def hosmer_lemeshow(y, p, g=10):
    q = pd.qcut(p, g, labels=False, duplicates="drop")
    hl, dof = 0.0, 0
    for k in np.unique(q):
        m = q == k
        o, e, n = y[m].sum(), p[m].sum(), m.sum()
        if 0 < e < n:
            hl += (o - e) ** 2 / (e * (1 - e / n))
            dof += 1
    dof = max(1, dof - 2)
    return float(hl), int(dof), float(1 - stats.chi2.cdf(hl, dof))


def coef_table(res, names, odds=False):
    ci = res.conf_int(0.05)
    rows = []
    for i, n in enumerate(["const"] + list(names)):
        b, se = float(res.params[i]), float(res.bse[i])
        lo, hi = float(ci[i][0]), float(ci[i][1])
        r = {"term": n, "coef": b, "se": se, "stat": float(res.tvalues[i]), "p": float(res.pvalues[i]), "ci_low": lo, "ci_high": hi}
        if odds:
            r.update({"odds_ratio": float(np.exp(b)), "or_low": float(np.exp(lo)), "or_high": float(np.exp(hi))})
        rows.append(r)
    return rows


def logistic(df, target, mask):
    d = df[mask].reset_index(drop=True)
    y = d[target].values.astype(float)
    Z, means, sds = design(d)
    out = {"rows": int(len(d)), "games": int(d["game"].nunique()), "positive_rate": float(y.mean())}
    if len(np.unique(y)) < 2:
        return {**out, "skipped": "one class only"}
    X = sm.add_constant(Z.values, has_constant="add")
    try:
        res = sm.Logit(y, X).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": d["game"].values})
    except Exception as e:  # perfect separation: report the penalized fit without SEs
        return {**out, "skipped": f"separation: {e}"[:200]}
    p = res.predict(X)
    hl = hosmer_lemeshow(y, p)
    cv = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(X, y, d["game"].values):
        if len(np.unique(y[tr])) < 2:
            continue
        try:
            r2 = sm.Logit(y[tr], X[tr]).fit(disp=0, maxiter=200)
            cv[te] = r2.predict(X[te])
        except Exception:
            pass
    ok = ~np.isnan(cv)
    out.update({
        "coefs": coef_table(res, Z.columns, odds=True),
        "pseudo_r2_mcfadden": float(res.prsquared), "llf": float(res.llf), "llr_p": float(res.llr_pvalue),
        "aic": float(res.aic), "bic": float(res.bic), "auc_in_sample": float(roc_auc_score(y, p)),
        "auc_cv_by_game": float(roc_auc_score(y[ok], cv[ok])) if ok.sum() > 10 and len(np.unique(y[ok])) > 1 else None,
        "brier": float(np.mean((p - y) ** 2)), "hosmer_lemeshow": {"stat": hl[0], "dof": hl[1], "p": hl[2]},
        "vif": vif(Z), "converged": bool(res.mle_retvals.get("converged", True)),
        "scales": {c: {"mean": float(means[c]), "sd": float(sds[c])} for c in Z.columns},
    })
    return out


def ols(df, y, name):
    d = df.reset_index(drop=True)
    Z, means, sds = design(d)
    X = sm.add_constant(Z.values, has_constant="add")
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": d["game"].values})
    plain = sm.OLS(y, X).fit()
    infl = plain.get_influence()
    cooks = infl.cooks_distance[0]
    bp = het_breuschpagan(plain.resid, X)
    jb = jarque_bera(plain.resid)
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, d["game"].values):
        pred[te] = sm.OLS(y[tr], X[tr]).fit().predict(X[te])
    fitted = plain.fittedvalues
    idx = np.random.default_rng(0).choice(len(y), size=min(400, len(y)), replace=False)
    qq_theory = stats.norm.ppf((np.arange(1, len(idx) + 1) - 0.5) / len(idx))
    qq_sample = np.sort((plain.resid[idx] - plain.resid.mean()) / plain.resid.std())
    return {
        "name": name, "rows": int(len(d)), "games": int(d["game"].nunique()),
        "coefs": coef_table(res, Z.columns),
        "r2": float(plain.rsquared), "adj_r2": float(plain.rsquared_adj), "f": float(plain.fvalue), "f_p": float(plain.f_pvalue),
        "aic": float(plain.aic), "bic": float(plain.bic), "mae_in_sample": float(np.mean(np.abs(plain.resid))),
        "mae_cv_by_game": float(mean_absolute_error(y, pred)),
        "breusch_pagan": {"lm": float(bp[0]), "p": float(bp[1])}, "jarque_bera": {"jb": float(jb[0]), "p": float(jb[1]), "skew": float(jb[2]), "kurtosis": float(jb[3])},
        "durbin_watson": float(durbin_watson(plain.resid)), "condition_number": float(plain.condition_number),
        "vif": vif(Z), "cooks_over_4_over_n": int(np.sum(cooks > 4 / len(y))), "cooks_max": float(np.max(cooks)),
        "resid_vs_fitted": [[float(fitted[i]), float(plain.resid[i])] for i in idx],
        "qq": [[float(a), float(b)] for a, b in zip(qq_theory, qq_sample)],
    }


def importance(df, target, kind):
    X = vm.features(df, False)
    y = df[target].values
    groups = df["game"].values
    names = list(X.columns)
    model = (RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=2, random_state=0) if kind == "rf_clf" else
             GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0) if kind == "gbm_clf" else
             RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=2, random_state=0) if kind == "rf_reg" else
             GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=0))
    perm = []
    impurity = np.zeros(len(names))
    for tr, te in GroupKFold(5).split(X, y, groups):
        m = model.fit(X.values[tr], y[tr])
        impurity += m.feature_importances_ / 5
        scoring = "roc_auc" if kind.endswith("clf") else "neg_mean_absolute_error"
        if kind.endswith("clf") and len(np.unique(y[te])) < 2:
            continue
        r = permutation_importance(m, X.values[te], y[te], n_repeats=5, random_state=0, scoring=scoring, n_jobs=1)
        perm.append(r.importances)  # (features, repeats)
    P = np.concatenate(perm, axis=1) if perm else np.zeros((len(names), 1))
    mean, sd, n = P.mean(1), P.std(1, ddof=1), P.shape[1]
    half = 1.96 * sd / np.sqrt(n)
    order = np.argsort(-mean)[:15]
    return [{"feature": names[i], "perm_mean": float(mean[i]), "perm_ci_low": float(mean[i] - half[i]), "perm_ci_high": float(mean[i] + half[i]),
             "impurity": float(impurity[i])} for i in order]


def main():
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, "..", "results_v4", "datasets", "*.jsonl")))
    games, df = vm.load(paths)
    df = df[df["horizon"] == 3600].reset_index(drop=True)
    print(f"games {len(games)}, rows {len(df)}", flush=True)
    out = {"games": int(df["game"].nunique()), "rows": int(len(df)), "files": [os.path.basename(p) for p in paths], "features": [[k, lab] for k, lab, _ in FEATURES],
           "classification": {}, "regression": {}, "importance": {}}
    for target, need in [("y_feudal", 1), ("y_castle", 2), ("y_imperial", 3), ("y_wonder", 4)]:
        mask = (df["age"] < need).values if need <= 3 else np.ones(len(df), bool)
        out["classification"][target] = logistic(df, target, mask)
        r = out["classification"][target]
        print(target, {k: r.get(k) for k in ("rows", "pseudo_r2_mcfadden", "auc_in_sample", "auc_cv_by_game", "skipped")}, flush=True)
    fin = df["y_wonder"].values == 1
    times = df.loc[fin, "wonder_time"].values
    imp, worst, spacing = vm.impute_value(np.unique(times), 3600.0)
    out["regression"]["A_drop_unfinished"] = ols(df[fin], times, "A: unfinished dropped")
    yb = np.where(fin, df["wonder_time"].values, imp)
    out["regression"]["B_impute_unfinished"] = ols(df, yb, f"B: unfinished imputed at {imp:.0f} s")
    out["regression"]["B_impute_unfinished"]["imputed_value"] = imp
    for k in ("A_drop_unfinished", "B_impute_unfinished"):
        r = out["regression"][k]
        print(k, {x: r[x] for x in ("rows", "r2", "adj_r2", "mae_cv_by_game", "durbin_watson", "condition_number")}, flush=True)
    out["importance"]["wonder_rf"] = importance(df, "y_wonder", "rf_clf")
    out["importance"]["wonder_gbm"] = importance(df, "y_wonder", "gbm_clf")
    dB = df.copy()
    dB["y_time"] = yb
    out["importance"]["time_rf"] = importance(dB, "y_time", "rf_reg")
    print("importance done", flush=True)
    json.dump(out, open(os.path.join(HERE, "..", "results_v5", "value_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
