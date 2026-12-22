#!/usr/bin/env python3
"""Parameter-search experiments on the C++ engine (v5, 16 Nov 2026).

Every game is played by `aoe2sim evalvecs` (C++, threaded); this file holds the search logic.

Commands
  rank      One parameter at a time. Each coordinate is moved up and down by delta (a fraction of
            its range, at least one unit for integer coordinates) from the start vector, and the
            moved vector is played on the training tasks. Coordinates are ranked by the larger
            one-sided gain in mean training Wonder time saved, and the slope (f+ - f-) / (2 delta) is kept.
  perturb   Random Gaussian moves (sd 0.04 of each range, the hill-climber's step) on k randomly
            chosen coordinates, k in 1, 4, 16 and the micro (31), macro (72) and all (103) sets.
            Each moved vector is played on the training tasks and on the held-out test tasks, to
            see whether a training gain predicts a test gain and how that depends on k.
  sgd       Few-at-a-time minibatch SGD. The top-ranked coordinates are cut into blocks; a step
            estimates the gradient of one block by central differences on a random minibatch of
            training tasks (the same tasks for + and -) and moves that block along it.
  hill      (1+8) hill climbing on a coordinate set, the earlier method, under the same budget.
  fit       Fits the value model used as a surrogate reward (see --reward) and reports how well
            it ranks different vectors on the same training task (cross-validated by vector).

Rewards (--reward): every training game is scored by its Wonder time saved, (H - t) / H for a
Wonder finished at t within the horizon H and 0 for no Wonder (analysis/wonder_score.py), so the
mean over tasks is 1 - censored mean Wonder time / H. The old fitness score is not used (22 Dec
2026; check out an earlier commit to reproduce runs made with it). 'full' plays every training
game to the horizon. 'surrogate:T' stops each training game at T seconds and replaces its score
with the value model's prediction of the full-horizon Wonder time saved from the snapshot at T
(refit with `fit`; surrogates fitted to the old fitness score are refused). 'vmfit' scores an
unfinished game by the Wonder time an OLS model predicts from its final snapshot. Held-out
evaluation always plays full games.

Budgets are in full-game equivalents (FGE): simulated game seconds / 3600, counted for training
games only (held-out evaluations are free). Simulated time is deterministic and independent of
machine load; CPU seconds are recorded too. A truncated game is cheaper in CPU than its share of
simulated time (the late game has more units), so FGE understates the surrogate's saving.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import wonder_score as ws  # noqa: E402

H_FULL = 3600.0  # the games this driver plays are 1-hour Wonder races

BIN = os.environ.get("AOE_BIN")
if BIN is None:
    raise EnvironmentError(
        "AOE_BIN is not set. Set it to the aoe2sim binary to use, e.g.:\n"
        f"  export AOE_BIN={os.path.join(ROOT, 'build_v11', 'aoe2sim')}")

OUT = os.environ.get("AOE_OUT", os.path.join(ROOT, "results_v5"))


# ----------------------------------------------------------------------------- search space
def _header_path(binary):
    here = os.path.join(os.path.dirname(os.path.abspath(binary)), "search_space.hpp")
    return here if os.path.exists(here) else os.path.join(ROOT, "src", "search_space.hpp")


def _parse_header(src, n=None):
    """Parse lo/hi/isint arrays and coordinate names from search_space.hpp source text."""
    def arr(name):
        m = re.search(name + r"\[NCOORD\] = \{(.*?)\};", src, re.S)
        return [float(eval(t)) for t in re.findall(r"[-+]?\d*\.?\d+(?:/\d+\.?\d*)?", m.group(1))]

    lo, hi, isint_raw = arr("BOX_LO"), arr("BOX_HI"), arr("BOX_INT")
    n = n if n is not None else len(lo)
    names = [None] * n
    for m in re.finditer(r"pol\.([a-z_\[\]0-9]+) = (?:ri|clip_coord|flag|[A-Z_]+\[ri)\((\d+)", src):
        idx = int(m.group(2))
        if idx < n:
            names[idx] = m.group(1)
    return (np.array(lo, dtype=float), np.array(hi, dtype=float),
            np.array(isint_raw) > 0, [nm or f"x{i}" for i, nm in enumerate(names)])


def _load_space(binary):
    """Load policy-vector bounds from binary and coordinate names from the header.

    Calls `binary policy_bounds` for the authoritative N, lo, hi, and integer flags when the
    binary supports that command (builds compiled from src/ after Issue #156).  Falls back to
    parsing search_space.hpp for older binaries that predate the command.

    When both sources are available, raises RuntimeError if the header's NCOORD disagrees with
    the binary's reported n, catching a stale or mis-matched header next to the binary.
    """
    result = subprocess.run([binary, "policy_bounds"], capture_output=True, text=True)
    if result.returncode == 0:
        # Binary supports policy_bounds — use it as authoritative source of bounds
        data = json.loads(result.stdout)
        lo = np.array(data["lo"], dtype=float)
        hi = np.array(data["hi"], dtype=float)
        isint = np.array(data["integer"], dtype=float) > 0
        n = data["n"]
        hpath = _header_path(binary)
        src = open(hpath).read()
        # Cross-check NCOORD only for a build-local header (not the src/ fallback)
        here = os.path.join(os.path.dirname(os.path.abspath(binary)), "search_space.hpp")
        if os.path.exists(here):
            m_n = re.search(r"constexpr\s+int\s+NCOORD\s*=\s*(\d+)", src)
            if m_n and int(m_n.group(1)) != n:
                raise RuntimeError(
                    f"search_space.hpp NCOORD={m_n.group(1)} differs from "
                    f"`{binary} policy_bounds` n={n}. "
                    "Recompile the binary or set AOE_BIN to the correct build.")
        names = [None] * n
        for m in re.finditer(r"pol\.([a-z_\[\]0-9]+) = (?:ri|clip_coord|flag|[A-Z_]+\[ri)\((\d+)", src):
            idx = int(m.group(2))
            if idx < n:
                names[idx] = m.group(1)
        return lo, hi, isint, [nm or f"x{i}" for i, nm in enumerate(names)]
    # Older binary without policy_bounds — fall back to header parse
    src = open(_header_path(binary)).read()
    return _parse_header(src)


def binary_schema(binary=None):
    """Return a dict recording the binary, its SHA-256, N, and a hash of its policy bounds.

    Two builds are compatible iff their bounds are equal; use assert_compatible() to check
    before mixing policy vectors from different builds.  The schema records which source was
    used to derive the bounds: 'policy_bounds' (the binary command, authoritative) or
    'header' (search_space.hpp, legacy fallback for older binaries).
    """
    if binary is None:
        binary = BIN
    result = subprocess.run([binary, "policy_bounds"], capture_output=True, text=True)
    if result.returncode == 0:
        data = json.loads(result.stdout)
        source = "policy_bounds"
        lo_list, hi_list, int_list = data["lo"], data["hi"], data["integer"]
        n = data["n"]
    else:
        src = open(_header_path(binary)).read()
        lo_arr, hi_arr, isint_arr, _ = _parse_header(src)
        source = "header"
        lo_list = lo_arr.tolist()
        hi_list = hi_arr.tolist()
        int_list = isint_arr.astype(int).tolist()
        n = len(lo_list)
    bounds_hash = hashlib.sha256(
        json.dumps({"n": n, "lo": lo_list, "hi": hi_list, "integer": int_list},
                   sort_keys=True).encode()
    ).hexdigest()
    try:
        with open(binary, "rb") as fh:
            bin_hash = hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        bin_hash = None
    return {
        "binary": os.path.abspath(binary),
        "binary_sha256": bin_hash,
        "source": source,
        "n": n,
        "lo": lo_list,
        "hi": hi_list,
        "integer": int_list,
        "bounds_sha256": bounds_hash,
    }


def assert_compatible(schema_a, schema_b, name_a="schema_a", name_b="schema_b"):
    """Raise RuntimeError if two binary schemas have incompatible policy bounds.

    Call this before using policy vectors from one build to initialize or evaluate another.
    Two builds are compatible when they report the same N, lo, hi, and integer flags.
    """
    if schema_a["n"] != schema_b["n"]:
        raise RuntimeError(
            f"policy vector length mismatch: {name_a} n={schema_a['n']}, {name_b} n={schema_b['n']}")
    if schema_a["bounds_sha256"] != schema_b["bounds_sha256"]:
        raise RuntimeError(
            f"policy bounds mismatch between {name_a} and {name_b}:\n"
            f"  {name_a}: bounds_sha256={schema_a['bounds_sha256']!r}, "
            f"binary={schema_a.get('binary')}\n"
            f"  {name_b}: bounds_sha256={schema_b['bounds_sha256']!r}, "
            f"binary={schema_b.get('binary')}")


LO, HI, ISINT, NAMES = _load_space(BIN)
N = len(LO)
MICRO = [6, 7, 19, 20, 35, 36, 37, 38, 39, 40, 41, 42, 44, 54, 55, 56, 81, 82, 83, 84, 85, 86, 87, 88, 89, 92, 93, 94, 95, 96, 97]
MACRO = [i for i in range(N) if i not in MICRO]


def start_vector():
    out = subprocess.run([BIN, "startvec"], capture_output=True, text=True, check=True).stdout.split()
    return np.array([float(v) for v in out])


def to_unit(x):
    return (x - LO) / (HI - LO)


def from_unit(u):
    return LO + np.clip(u, 0, 1) * (HI - LO)


def effective(x):
    """The vector as the policy sees it: integer coordinates rounded (the C++ uses lround)."""
    y = np.clip(x, LO, HI).copy()
    y[ISINT] = np.round(y[ISINT])
    return y


# ----------------------------------------------------------------------------- tasks
def load_tasks():
    path = os.path.join(OUT, "tasks_rand1.json")
    return json.load(open(path))


def spec(tasks):
    return ",".join(f"{t['map']}@{t['seed']}:{t['civ']}" for t in tasks)


# ----------------------------------------------------------------------------- engine calls
class Engine:
    """Plays vectors with evalvecs and keeps every game line (the dataset for the value model)."""

    def __init__(self, run_dir, threads=8, snap_every=300, landing_rule=1):
        self.dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.threads, self.snap_every, self.landing_rule = threads, snap_every, landing_rule
        self.calls = 0
        self.cpu = 0.0          # game CPU-seconds spent so far (all games)
        self.fge = 0.0          # training full-game equivalents spent (simulated seconds / 3600)
        self.log = open(os.path.join(run_dir, "games.jsonl"), "a")

    def play(self, vectors, tasks, seconds=3600, tag=""):
        """Returns games[c][t] (the game dicts) for each vector c and task t."""
        self.calls += 1
        vf = os.path.join(self.dir, f"vec_{self.calls}.txt")
        of = os.path.join(self.dir, f"out_{self.calls}.jsonl")
        with open(vf, "w") as f:
            for v in vectors:
                f.write(" ".join(repr(float(a)) for a in v) + "\n")
        cmd = [BIN, "evalvecs", "--vectors", vf, "--tasks", spec(tasks), "--seconds", str(seconds), "--threads", str(self.threads),
               "--snap-every", str(self.snap_every), "--landing-rule", str(self.landing_rule), "--reach", "fixed", "--out", of]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        games = [[None] * len(tasks) for _ in vectors]
        for line in open(of):
            r = json.loads(line)
            g = r["game"]
            g["horizon"] = r["horizon"]
            games[r["cand"]][r["task"]] = g
            self.cpu += g["wall"]
            if not tag.startswith("eval:"):
                self.fge += g["end_time"] / 3600.0
            rec = {"tag": tag, "cand_vector": [float(a) for a in vectors[r["cand"]]], "task": tasks[r["task"]], **g}
            self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        os.remove(vf)
        os.remove(of)
        return games


def game_value(g):
    """Wonder time saved, as a share of the horizon (0 for no Wonder)."""
    return ws.time_saved(g, float(g.get("horizon", H_FULL)))


def mean_value(row):
    return float(np.mean([game_value(g) for g in row]))


def summarize(row):
    """Wonder Race numbers for a set of full games."""
    s = ws.summary(row, H_FULL)
    s["time_saved"] = mean_value(row)
    s["gathered"] = float(np.mean([sum(g["gathered"]) for g in row]))
    return s


# ----------------------------------------------------------------------------- surrogate reward
class Surrogate:
    """Predicts full-horizon Wonder time saved from the snapshot at time T (features as
    value_models.py, plus the task, since training tasks are fixed). Fitted on earlier games of
    the same tasks."""

    def __init__(self, path):
        import pickle
        d = pickle.load(open(path, "rb"))
        if d.get("target") != "time_saved":
            raise SystemExit(f"{path} was fitted to the old fitness score; refit it with `fit`")
        self.model, self.cols, self.T, self.tasks = d["model"], d["cols"], d["T"], d["tasks"]

    def predict(self, games, tasks):
        X = np.array([features(g["final"], t, self.tasks, self.cols) for g, t in zip(games, tasks)])
        return self.model.predict(X)


def snap_at(game, T):
    for s in game.get("snaps", []):
        if abs(s["t"] - T) < 1e-6:
            return s
    return None


def snap_features(s):
    f = {"villagers": s["villagers"], "pop": s["pop"], "pop_cap": s["pop_cap"], "walked_per_villager": s["walked_per_villager"],
         "idle_per_villager": s["idle_per_villager"], "explored": s["explored"], "tc_idle": s["tc_idle"], "pop_capped": s["pop_capped"],
         "wonder": s.get("wonder", 0)}
    for i, k in enumerate(["food", "wood", "gold", "stone"]):
        f["gathered_" + k] = s["gathered"][i]
        f["stock_" + k] = s["stock"][i]
        f["known_left_" + k] = s.get("known_left", [0, 0, 0, 0])[i]
    for i, k in enumerate(["food", "wood", "gold", "stone", "build", "idle", "other"]):
        f["work_" + k] = s.get("workers", [0] * 7)[i]
    for a in range(4):
        f[f"age_{a}"] = float(s["age"] == a)
    for b, n in s["buildings"].items():
        f["bld_" + b] = math.log1p(n)
    for tech in s["techs"]:
        f["tech_" + tech] = 1.0
    return f


def task_key(t):
    return f"{t['map']}@{t['seed']}:{t['civ']}"


def features(snap, task, task_list, cols):
    f = snap_features(snap)
    for k in task_list:
        f["task_" + k] = float(task_key(task) == k)
    return [float(f.get(c, 0.0)) for c in cols]


def cmd_fit(a):
    """Fit and validate the surrogate on games logged by earlier runs (full-horizon games)."""
    import pickle
    from scipy.stats import spearmanr
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.model_selection import GroupKFold
    tasks = load_tasks()["train"]
    keys = [task_key(t) for t in tasks]
    rows = []
    for p in a.games:
        for line in open(p):
            g = json.loads(line)
            if g.get("horizon", 3600) < 3600 or task_key(g["task"]) not in keys:
                continue
            rows.append(g)
    report = {"games": len(rows), "by_T": {}}
    print(f"games {len(rows)}", flush=True)
    for T in a.T:
        data = [(g, snap_at(g, T)) for g in rows]
        data = [(g, s) for g, s in data if s is not None]
        cols = sorted({c for _, s in data for c in snap_features(s)}) + ["task_" + k for k in keys]
        X = np.array([features(s, g["task"], keys, cols) for g, s in data])
        y = np.array([game_value(g) for g, _ in data])
        vec_id = {}
        groups = np.array([vec_id.setdefault(tuple(np.round(g["cand_vector"], 6)), len(vec_id)) for g, _ in data])
        task_of = np.array([task_key(g["task"]) for g, _ in data])
        res = {"rows": int(len(y)), "distinct_vectors": len(vec_id)}
        for name, make in [("gbr", lambda: GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)),
                           ("random_forest", lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=4, random_state=0))]:
            pred = np.zeros(len(y))
            for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
                m = make().fit(X[tr], y[tr])
                pred[te] = m.predict(X[te])
            # what matters for search: ranking different vectors on the same task
            rhos = []
            for k in keys:
                sel = task_of == k
                if sel.sum() > 5 and np.std(y[sel]) > 1e-9:
                    rhos.append(spearmanr(pred[sel], y[sel]).correlation)
            # and ranking candidates by their mean over the training tasks
            cand_true, cand_pred = {}, {}
            for i, gid in enumerate(groups):
                cand_true.setdefault(gid, []).append(y[i])
                cand_pred.setdefault(gid, []).append(pred[i])
            full = [g for g in cand_true if len(cand_true[g]) == len(keys)]
            rho_c = spearmanr([np.mean(cand_pred[g]) for g in full], [np.mean(cand_true[g]) for g in full]).correlation if len(full) > 5 else None
            res[name] = {"mae": float(np.mean(np.abs(pred - y))), "r2": float(1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2)),
                         "spearman_within_task_mean": float(np.nanmean(rhos)) if rhos else None,
                         "spearman_candidate_mean": None if rho_c is None else float(rho_c), "candidates_scored": len(full)}
            print(f"T={T} {name}: {res[name]}", flush=True)
        report["by_T"][str(T)] = res
        best = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0).fit(X, y)
        pickle.dump({"model": best, "cols": cols, "T": T, "tasks": keys, "target": "time_saved"}, open(os.path.join(a.out_dir, f"surrogate_T{T}.pkl"), "wb"))
    json.dump(report, open(os.path.join(a.out_dir, "surrogate_report.json"), "w"), indent=1)


# ----------------------------------------------------------------------------- rewards
class VMWonderTime:
    """Value-model Wonder time (16 Nov 2026, rescaled 22 Dec 2026): a finished game scores its
    Wonder time saved (H - t)/H; an unfinished game scores (H - T_hat)/H, where T_hat is the Wonder
    time predicted from its final snapshot by the OLS model B of value_stats.py (unfinished games
    imputed), refitted here on the same v4 data. It sees buildings, villagers, techs and gathering.
    Clipped to [0, 1]."""

    def __init__(self):
        import statsmodels.api as sm
        sys.path.insert(0, HERE)
        import value_models as vm
        import value_stats as vs
        paths = sorted(__import__("glob").glob(os.path.join(ROOT, "results_v4", "datasets", "*.jsonl")))
        _, df = vm.load(paths)
        df = df[df["horizon"] == 3600].reset_index(drop=True)
        fin = df["y_wonder"].values == 1
        imp, _, _ = vm.impute_value(np.unique(df.loc[fin, "wonder_time"].values), 3600.0)
        y = np.where(fin, df["wonder_time"].values, imp)
        Z, self.means, self.sds = vs.design(df)
        self.cols = list(Z.columns)
        self.params = sm.OLS(y, sm.add_constant(Z.values, has_constant="add")).fit().params
        self.vs, self.binary = vs, vs.BINARY

    def time_hat(self, snap):
        import pandas as pd
        row = {"t": snap["t"], "villagers": snap["villagers"], "idle_per_villager": snap["idle_per_villager"], "explored": snap["explored"],
               "pop_capped": snap["pop_capped"], "age": snap["age"]}
        for i, k in enumerate(["food", "wood", "gold", "stone"]):
            row["gathered_" + k] = snap["gathered"][i]
            row["stock_" + k] = snap["stock"][i]
        for b, n in snap["buildings"].items():
            row["bld_" + b] = math.log1p(n)
        for tech in snap["techs"]:
            row["tech_" + tech] = 1.0
        d = pd.DataFrame([row])
        x = []
        for k, _, f in self.vs.FEATURES:
            if k not in self.cols:
                continue
            v = float(np.asarray(f(d), dtype=float)[0]) if (k in d.columns or not k.startswith(("bld_", "tech_"))) else 0.0
            x.append(v if k in self.binary else (v - self.means[k]) / self.sds[k])
        return float(self.params[0] + np.dot(self.params[1:], x))

    def __call__(self, g, horizon=3600.0):
        if ws.wonder_done(g, horizon):
            return ws.time_saved(g, horizon)
        return min(1.0, max(0.0, (horizon - self.time_hat(g["final"])) / horizon))


class Reward:
    """Scores candidate vectors on a list of training tasks with the chosen reward."""

    def __init__(self, eng, kind, horizon=3600):
        self.eng, self.kind, self.horizon = eng, kind, horizon
        self.sur = None
        self.vmf = VMWonderTime() if kind == "vmfit" else None
        if kind.startswith("surrogate:"):
            T = int(kind.split(":")[1])
            self.sur = Surrogate(os.path.join(OUT, f"surrogate_T{T}.pkl"))

    def __call__(self, vectors, tasks, tag=""):
        if self.vmf is not None:
            games = self.eng.play(vectors, tasks, self.horizon, tag)
            return np.array([[self.vmf(g, self.horizon) for g in row] for row in games])
        if self.sur is None:
            games = self.eng.play(vectors, tasks, self.horizon, tag)
            return np.array([[game_value(g) for g in row] for row in games])
        games = self.eng.play(vectors, tasks, self.sur.T, tag)
        return np.array([self.sur.predict(row, tasks) for row in games])


# ----------------------------------------------------------------------------- commands
def record_eval(eng, x, tasks_all, label, curve, extra=None):
    """Full games of vector x on train and fast-test tasks; appended to the learning curve."""
    tk = load_tasks()
    games = eng.play([x], tk["train"] + tk["test_fast"], 3600, "eval:" + label)[0]
    tr, te = games[:len(tk["train"])], games[len(tk["train"]):]
    point = {"label": label, "fge": eng.fge, "cpu_s": eng.cpu, "train": summarize(tr), "test": summarize(te), **(extra or {})}
    curve.append(point)
    print(f"[{label}] fge {eng.fge:6.1f} cpu {eng.cpu:7.0f}s train {ws.label(point['train'])} test {ws.label(point['test'])}",
          flush=True)
    return point


def cmd_rank(a):
    tk = load_tasks()
    eng = Engine(os.path.join(OUT, "rank"), a.threads)
    x0 = start_vector()
    u0 = to_unit(x0)
    f0 = eng.play([x0], tk["train"], 3600, "rank:start")[0]
    base = np.array([game_value(g) for g in f0])
    vecs, meta = [], []
    for i in range(N):
        d = max(a.delta, (1.0 / (HI[i] - LO[i])) if ISINT[i] else 0.0)
        for sgn in (+1, -1):
            u = u0.copy()
            u[i] = np.clip(u0[i] + sgn * d, 0, 1)
            x = from_unit(u)
            if np.allclose(effective(x), effective(x0)):
                meta.append((i, sgn, d, False))
                vecs.append(None)
                continue
            meta.append((i, sgn, d, True))
            vecs.append(x)
    todo = [v for v in vecs if v is not None]
    print(f"rank: {len(todo)} moved vectors x {len(tk['train'])} tasks", flush=True)
    t0 = time.time()
    fits = []
    for s in range(0, len(todo), a.chunk):
        games = eng.play(todo[s:s + a.chunk], tk["train"], 3600, "rank")
        fits += [np.array([game_value(g) for g in row]) for row in games]
        print(f"  {s + len(games)}/{len(todo)} done, {time.time() - t0:.0f}s", flush=True)
    it = iter(fits)
    per = {}
    for (i, sgn, d, moved), v in zip(meta, vecs):
        f = next(it) if moved else base
        per.setdefault(i, {"name": NAMES[i], "delta": d, "start": float(x0[i]), "micro": i in MICRO})
        per[i]["up" if sgn > 0 else "down"] = {"moved": moved, "mean": float(f.mean()), "per_task": f.tolist(),
                                               "changed_tasks": int(np.sum(np.abs(f - base) > 1e-9))}
    rows = []
    for i, p in per.items():
        up, dn = p["up"]["mean"], p["down"]["mean"]
        p["gain"] = max(up, dn) - float(base.mean())
        p["best_dir"] = +1 if up >= dn else -1
        p["slope"] = (up - dn) / (2 * p["delta"])
        p["sensitivity"] = max(abs(up - base.mean()), abs(dn - base.mean()))
        rows.append((i, p))
    rows.sort(key=lambda r: -r[1]["gain"])
    out = {"base_mean": float(base.mean()), "base_per_task": base.tolist(), "tasks": tk["train"], "delta": a.delta,
           "cpu_s": eng.cpu, "fge": eng.fge, "order": [i for i, _ in rows], "coords": {str(i): p for i, p in rows}}
    json.dump(out, open(os.path.join(OUT, "rank.json"), "w"), indent=1)
    print("top 15 by one-sided gain:")
    for i, p in rows[:15]:
        print(f"  {i:3d} {p['name']:28s} gain {p['gain']:+.4f} dir {p['best_dir']:+d} sens {p['sensitivity']:.4f}")


def pick_block(rank, k_top, block):
    order = [i for i in rank["order"] if rank["coords"][str(i)]["sensitivity"] > 1e-9][:k_top]
    return [order[s:s + block] for s in range(0, len(order), block)]


def cmd_sgd(a):
    tk = load_tasks()
    rank = json.load(open(os.path.join(OUT, "rank.json")))
    name = f"sgd_{a.reward.replace(':', '')}_b{a.block}_k{a.k_top}"
    eng = Engine(os.path.join(OUT, name), a.threads)
    reward = Reward(eng, a.reward)
    rng = np.random.default_rng(a.seed)
    x = start_vector()
    u = to_unit(x)
    blocks = pick_block(rank, a.k_top, a.block)
    curve = []
    record_eval(eng, x, None, "start", curve)
    # Start from the one-at-a-time result: each block coordinate begins at its better side
    # only if --warm (off by default, so the comparison with hill is fair).
    step, epoch = a.lr, 0
    train = tk["train"]
    while eng.fge < a.budget:
        epoch += 1
        for bi, blk in enumerate(blocks):
            mb = [train[j] for j in rng.choice(len(train), size=min(a.minibatch, len(train)), replace=False)]
            vecs = []
            hs = []
            for i in blk:
                h = max(a.h, (1.0 / (HI[i] - LO[i])) if ISINT[i] else 0.0)
                hs.append(h)
                for sgn in (+1, -1):
                    uu = u.copy()
                    uu[i] = np.clip(u[i] + sgn * h, 0, 1)
                    vecs.append(from_unit(uu))
            R = reward(vecs, mb, f"{name}:e{epoch}b{bi}")
            fm = R.mean(axis=1)
            g = np.array([(fm[2 * j] - fm[2 * j + 1]) / (2 * hs[j]) for j in range(len(blk))])
            norm = np.linalg.norm(g)
            if norm > 1e-12:
                for j, i in enumerate(blk):
                    u[i] = np.clip(u[i] + step * g[j] / norm, 0, 1)
            if eng.fge >= a.budget:
                break
        step *= a.decay
        record_eval(eng, from_unit(u), None, f"epoch {epoch}", curve, {"blocks": blocks})
    json.dump({"method": "sgd", "reward": a.reward, "blocks": blocks, "curve": curve, "final_vector": from_unit(u).tolist(),
               "budget_fge": a.budget, "fge": eng.fge, "cpu_s": eng.cpu, "lr": a.lr, "h": a.h, "minibatch": a.minibatch}, open(os.path.join(OUT, name + ".json"), "w"), indent=1)


FIX = [103, 104, 105, 106, 107]  # v6 stall-fix coordinates (wonder_reserve ... farm_when_no_food)


def coord_list(which):
    if which == "micro":
        return MICRO
    if which == "fix":
        return [i for i in FIX if i < N]
    if which == "micro_fix":
        return MICRO + [i for i in FIX if i < N]
    if which == "micro_fix7":  # + v7 node choice, pool, tau, drop distance, fish radius, caps, landing (108-118)
        return MICRO + [i for i in FIX if i < N] + [i for i in range(108, 119) if i < N]
    if which == "macro":
        return MACRO
    if which == "all":
        return list(range(N))
    if which.startswith("top"):
        rank = json.load(open(os.path.join(OUT, "rank.json")))
        k = int(which[3:])
        return [i for i in rank["order"] if rank["coords"][str(i)]["sensitivity"] > 1e-9][:k]
    return [int(t) for t in which.split(",")]


def cmd_hill(a):
    tk = load_tasks()
    coords = coord_list(a.coords)
    name = f"hill_{a.coords}_{a.reward.replace(':', '')}"
    eng = Engine(os.path.join(OUT, name), a.threads)
    reward = Reward(eng, a.reward)
    rng = np.random.default_rng(a.seed)
    x0 = start_vector()
    inc = to_unit(x0)
    curve = []
    record_eval(eng, x0, None, "start", curve)
    inc_f = reward([x0], tk["train"], name + ":start").mean()
    gen = 0
    while eng.fge < a.budget:
        gen += 1
        cands = []
        for _ in range(8):
            u = inc.copy()
            u[coords] = np.clip(u[coords] + rng.normal(0, a.step, len(coords)), 0, 1)
            cands.append(u)
        R = reward([from_unit(u) for u in cands], tk["train"], f"{name}:g{gen}").mean(axis=1)
        j = int(np.argmax(R))
        if R[j] > inc_f:
            inc, inc_f = cands[j], float(R[j])
        if gen % a.eval_every == 0 or eng.fge >= a.budget:
            record_eval(eng, from_unit(inc), None, f"gen {gen}", curve, {"incumbent_reward": inc_f})
    json.dump({"method": "hill", "coords": a.coords, "reward": a.reward, "curve": curve, "final_vector": from_unit(inc).tolist(),
               "budget_fge": a.budget, "fge": eng.fge, "cpu_s": eng.cpu, "generations": gen}, open(os.path.join(OUT, name + ".json"), "w"), indent=1)


def random_unit(rng, coords):
    """A uniform random point in the box on the given coordinates (the flat prior over each
    range; for a group of shares that must sum to 1 this is the flat Dirichlet)."""
    u = to_unit(start_vector())
    u[coords] = rng.random(len(coords))
    return u


def cmd_ea(a):
    """Three evolutionary algorithms (16 Nov 2026):
      select  selection only: tournament selection and uniform crossover, no mutation; the
              population changes only by recombining the parameter values that survive
      mutate  mutation only: (mu + lambda) evolution strategy, Gaussian moves of each gene with
              probability pmut, no crossover
      both    tournament selection, uniform crossover with probability pcross, then mutation
    All three are elitist: the next population is the best `pop` of parents and children.
    Initial population: the start vector plus pop-1 others spread around it (sd init_sd), or
    uniform random points (--init random)."""
    tk = load_tasks()
    coords = coord_list(a.coords)
    name = a.name or f"ea_{a.variant}_{a.coords}_p{a.pop}_s{a.sigma:g}_i{a.init_sd:g}_{a.init}"
    eng = Engine(os.path.join(OUT, name), a.threads)
    reward = Reward(eng, a.reward)
    rng = np.random.default_rng(a.seed)
    u0 = to_unit(start_vector())
    pop = []
    for i in range(a.pop):
        if a.init == "random":
            u = random_unit(rng, coords)
        elif i == 0:
            u = u0.copy()
        else:
            u = u0.copy()
            u[coords] = np.clip(u0[coords] + rng.normal(0, a.init_sd, len(coords)), 0, 1)
        pop.append(u)
    fit = list(reward([from_unit(u) for u in pop], tk["train"], name + ":init").mean(axis=1))
    curve = []
    best_i = int(np.argmax(fit))
    record_eval(eng, from_unit(pop[best_i]), None, "gen 0", curve, {"best_train_reward": float(fit[best_i])})
    gen = 0

    def tournament():
        i, j = rng.integers(len(pop)), rng.integers(len(pop))
        return pop[i] if fit[i] >= fit[j] else pop[j]

    while eng.fge < a.budget:
        gen += 1
        kids = []
        for _ in range(a.pop):
            p1 = tournament()
            child = p1.copy()
            if a.variant in ("select", "both") and (a.variant == "select" or rng.random() < a.pcross):
                p2 = tournament()
                mask = rng.random(len(coords)) < 0.5
                child[np.array(coords)[mask]] = p2[np.array(coords)[mask]]
            if a.variant in ("mutate", "both"):
                m = rng.random(len(coords)) < a.pmut
                if not m.any():
                    m[rng.integers(len(coords))] = True
                cc = np.array(coords)[m]
                child[cc] = np.clip(child[cc] + rng.normal(0, a.sigma, len(cc)), 0, 1)
            kids.append(child)
        kf = list(reward([from_unit(u) for u in kids], tk["train"], f"{name}:g{gen}").mean(axis=1))
        allp, allf = pop + kids, fit + kf
        order = np.argsort(allf)[::-1][:a.pop]
        pop, fit = [allp[i] for i in order], [allf[i] for i in order]
        if gen % a.eval_every == 0 or eng.fge >= a.budget:
            record_eval(eng, from_unit(pop[0]), None, f"gen {gen}", curve, {"best_train_reward": float(fit[0])})
    div = float(np.mean([np.abs(p[coords] - pop[0][coords]).mean() for p in pop]))
    json.dump({"method": "ea", "variant": a.variant, "coords": a.coords, "reward": a.reward, "pop": a.pop, "sigma": a.sigma, "pmut": a.pmut,
               "pcross": a.pcross, "init": a.init, "init_sd": a.init_sd, "curve": curve, "final_vector": from_unit(pop[0]).tolist(),
               "best_train_reward": float(fit[0]), "final_diversity": div, "budget_fge": a.budget, "fge": eng.fge, "cpu_s": eng.cpu, "generations": gen},
              open(os.path.join(OUT, name + ".json"), "w"), indent=1)


def cmd_perturb(a):
    tk = load_tasks()
    eng = Engine(os.path.join(OUT, "perturb"), a.threads)
    rng = np.random.default_rng(a.seed)
    x0 = start_vector()
    u0 = to_unit(x0)
    tasks = tk["train"] + tk["test_fast"]
    ntr = len(tk["train"])
    base = eng.play([x0], tasks, 3600, "perturb:start")[0]
    btr, bte = mean_value(base[:ntr]), mean_value(base[ntr:])
    sets = {"k1": 1, "k4": 4, "k16": 16, "micro": MICRO, "macro": MACRO, "all": list(range(N))}
    out = {"base_train": btr, "base_test": bte, "step": a.step, "sets": {}}
    for name, s in sets.items():
        vecs, chosen = [], []
        for _ in range(a.n):
            idx = list(rng.choice(N, size=s, replace=False)) if isinstance(s, int) else list(s)
            u = u0.copy()
            u[idx] = np.clip(u[idx] + rng.normal(0, a.step, len(idx)), 0, 1)
            vecs.append(from_unit(u))
            chosen.append([int(i) for i in idx])
        games = eng.play(vecs, tasks, 3600, "perturb:" + name)
        rows = []
        for c, row in enumerate(games):
            same = np.allclose(effective(vecs[c]), effective(x0))
            rows.append({"coords": chosen[c], "noop": bool(same), "d_train": mean_value(row[:ntr]) - btr, "d_test": mean_value(row[ntr:]) - bte,
                         "train": [game_value(g) for g in row[:ntr]], "test": [game_value(g) for g in row[ntr:]]})
        dtr = np.array([r["d_train"] for r in rows])
        dte = np.array([r["d_test"] for r in rows])
        corr = float(np.corrcoef(dtr, dte)[0, 1]) if np.std(dtr) > 1e-12 and np.std(dte) > 1e-12 else None
        up = dtr > 1e-9
        out["sets"][name] = {"n": len(rows), "rows": rows, "mean_d_train": float(dtr.mean()), "mean_d_test": float(dte.mean()),
                             "sd_d_train": float(dtr.std()), "sd_d_test": float(dte.std()), "corr_train_test": corr,
                             "p_train_up": float(up.mean()), "p_test_up_given_train_up": float((dte[up] > 1e-9).mean()) if up.any() else None,
                             "mean_d_test_given_train_up": float(dte[up].mean()) if up.any() else None,
                             "noop_share": float(np.mean([r["noop"] for r in rows]))}
        print(f"{name:6s} mean dTrain {dtr.mean():+.3f} (sd {dtr.std():.3f}) mean dTest {dte.mean():+.3f} (sd {dte.std():.3f}) "
              f"corr {corr} P(train up) {up.mean():.2f}", flush=True)
        json.dump(out, open(os.path.join(OUT, "perturb.json"), "w"), indent=1)
    out["cpu_s"] = eng.cpu
    json.dump(out, open(os.path.join(OUT, "perturb.json"), "w"), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rank")
    r.add_argument("--delta", type=float, default=0.1)
    r.add_argument("--chunk", type=int, default=24)
    r.add_argument("--threads", type=int, default=8)
    q = sub.add_parser("perturb")
    q.add_argument("--n", type=int, default=16)
    q.add_argument("--step", type=float, default=0.04)
    q.add_argument("--seed", type=int, default=11)
    q.add_argument("--threads", type=int, default=8)
    s = sub.add_parser("sgd")
    s.add_argument("--reward", default="full")
    s.add_argument("--block", type=int, default=4)
    s.add_argument("--k-top", dest="k_top", type=int, default=16)
    s.add_argument("--minibatch", type=int, default=3)
    s.add_argument("--h", type=float, default=0.08)
    s.add_argument("--lr", type=float, default=0.08)
    s.add_argument("--decay", type=float, default=0.85)
    s.add_argument("--budget", type=float, default=384, help="training full-game equivalents")
    s.add_argument("--seed", type=int, default=5)
    s.add_argument("--threads", type=int, default=8)
    h = sub.add_parser("hill")
    h.add_argument("--coords", default="micro")
    h.add_argument("--reward", default="full")
    h.add_argument("--step", type=float, default=0.04)
    h.add_argument("--budget", type=float, default=384, help="training full-game equivalents")
    h.add_argument("--eval-every", dest="eval_every", type=int, default=2)
    h.add_argument("--seed", type=int, default=5)
    h.add_argument("--threads", type=int, default=8)
    e = sub.add_parser("ea")
    e.add_argument("--variant", choices=["select", "mutate", "both"], required=True)
    e.add_argument("--coords", default="micro_fix")
    e.add_argument("--reward", default="full")
    e.add_argument("--pop", type=int, default=8)
    e.add_argument("--sigma", type=float, default=0.05)
    e.add_argument("--pmut", type=float, default=0.3)
    e.add_argument("--pcross", type=float, default=0.7)
    e.add_argument("--init", choices=["start", "random"], default="start")
    e.add_argument("--init-sd", dest="init_sd", type=float, default=0.1)
    e.add_argument("--budget", type=float, default=384)
    e.add_argument("--eval-every", dest="eval_every", type=int, default=3)
    e.add_argument("--seed", type=int, default=5)
    e.add_argument("--name", default="")
    e.add_argument("--threads", type=int, default=4)
    f = sub.add_parser("fit")
    f.add_argument("games", nargs="+")
    f.add_argument("--T", type=int, nargs="+", default=[900, 1200, 1800, 2400])
    f.add_argument("--out-dir", dest="out_dir", default=OUT)
    a = p.parse_args()
    {"rank": cmd_rank, "sgd": cmd_sgd, "hill": cmd_hill, "perturb": cmd_perturb, "fit": cmd_fit, "ea": cmd_ea}[a.cmd](a)


if __name__ == "__main__":
    main()
