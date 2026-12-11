#!/usr/bin/env python3
"""Classical RL on the macro-action MDP (v6, 16 Nov 2026), through libaoe2live's aoe_macro_* API.

Environment: the C++ MacroEnv used by macroeval (Wonder race, 3,600 s, one decision every 20 s,
67 macro actions in the v6 catalog of 16 Nov (the catalog pinned in WONDER_RACE_MDP.md since
2026-11-28 has 59; the extra 8 were research_double_bit_axe, research_wheelbarrow and six build_*
orders), 27 features: bias, stocks, villagers, housing, age, time, workers per resource,
farms, camps, Loom, queue state, idle villagers, priority). Reward: (H - t)/H at each age-up and
at Wonder completion (sparse; at most 4 events per game). Training cycles over the 6 training
games of split rand:1 (random civs); evaluation is the greedy policy on the 12 fast test games.

Algorithms (all start at the prior: Q-values start equal and ties go to the prior's action, and
the actor has a bias of 2 toward it, except the Dirichlet variant):
  prior        the checklist itself (baseline)
  random       uniform over legal actions (baseline)
  q_tab        tabular Q-learning on an aggregated state: age x villager bucket x next-age
               affordable x time bucket x any idle (4 x 7 x 2 x 6 x 2 = 672 states)
  sarsa_lin    SARSA(lambda) with linear function approximation (one weight vector per action on
               the 27 features), accumulating eligibility traces, lambda 0.8
  q_lin        semi-gradient Q-learning with the same linear features
  mc_lin       every-visit Monte Carlo control with the same linear features
  fqi_trees    fitted Q-iteration with extra-trees on a fixed batch (behavior: prior with
               probability 0.7, else a random legal action)
  lspi         least-squares policy iteration on the same batch (features x action one-hot)
  ac           linear softmax actor-critic (REINFORCE with a linear critic baseline)
  ac_shaped    the same with potential-based shaping, r + Phi(s') - Phi(s), Phi = the sum of
               logistic-model probabilities of reaching Feudal/Castle/Imperial and finishing the
               Wonder, fitted on the batch (Ng, Harada & Russell 1999: optimal policies unchanged)
  ac_dirichlet actor-critic from a random initial policy: action preferences log p, p ~ Dir(1)
  ac_gae       generalized advantage estimation (Schulman et al. 2016): actor uses GAE advantages
               Â_t = sum_{k>=0} (gamma*lambda)^k * delta_{t+k}, delta_t = r_t + gamma*V(s')-V(s);
               critic minimises MSE against discounted reward-to-go; lambda=0 recovers one-step
               TD AC, lambda=1 recovers REINFORCE with value baseline; default lambda=0.95.
               --critic selects the value baseline for all ac* variants:
                 linear    learned w·phi updated online (default)
                 potential sum of 4 fitted logistic P(milestone|phi) — no online update
                 surrogate fitted surrogate-reward regressor evaluated at phi — no online update
                 zero      no baseline (pure REINFORCE, highest variance)

Episodes run 8 at a time in worker processes with the current parameters; updates are then
applied along each trajectory. Records the greedy policy's test results after half and all of
the training episodes, wall time, and (actor-critic) per-episode gradient estimates for a
signal-to-noise estimate of how many episodes one reliable gradient step needs.
Usage: python3 analysis/rl_suite.py ALGO [--episodes 128] [--workers 8] [--lr ..]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LIB = os.environ.get("AOE_LIB", os.path.join(ROOT, "build_v6", "libaoe2live.dylib"))
OUT = os.environ.get("AOE_OUT", os.path.join(ROOT, "results_v6"))
H = 3600.0

_lib = None


def lib():
    global _lib
    if _lib is None:
        L = ctypes.CDLL(LIB)
        L.aoe_macro_create.restype = ctypes.c_void_p
        L.aoe_macro_create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_double, ctypes.c_int,
                                       ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        L.aoe_macro_destroy.argtypes = [ctypes.c_void_p]
        L.aoe_macro_n_actions.restype = ctypes.c_int
        L.aoe_macro_features.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        L.aoe_macro_legal.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.aoe_macro_prior.argtypes = [ctypes.c_void_p]
        L.aoe_macro_step.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.aoe_macro_step.restype = ctypes.c_double
        L.aoe_macro_done.argtypes = [ctypes.c_void_p]
        L.aoe_macro_result.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        L.aoe_live_last_error.restype = ctypes.c_char_p
        _lib = L
    return _lib


class Env:
    def __init__(self, task):
        L = lib()
        self.h = L.aoe_macro_create(int(task["seed"]), task["map"].encode(), task["civ"].encode(), H, 1, None, 0)
        if not self.h:
            raise RuntimeError(L.aoe_live_last_error().decode())
        self.fb = (ctypes.c_double * 64)()
        self.lb = (ctypes.c_int * 128)()

    def features(self):
        n = lib().aoe_macro_features(self.h, self.fb, 64)
        return np.array(self.fb[:n])

    def legal(self):
        n = lib().aoe_macro_legal(self.h, self.lb, 128)
        return list(self.lb[:n])

    def prior(self):
        return int(lib().aoe_macro_prior(self.h))

    def step(self, a):
        return float(lib().aoe_macro_step(self.h, int(a)))

    def done(self):
        return bool(lib().aoe_macro_done(self.h))

    def result(self):
        b = (ctypes.c_double * 16)()
        lib().aoe_macro_result(self.h, b, 16)
        v = list(b)
        return {"end_time": v[0], "wonder": v[1] if v[1] >= 0 else None, "age": int(v[2]), "wonder_progress": v[3], "stock": v[4:8],
                "gathered": v[8:12], "villagers": int(v[12]), "feudal": v[13], "castle": v[14], "imperial": v[15]}

    def close(self):
        lib().aoe_macro_destroy(self.h)


def fitness(r):
    """The benchmark's graded fitness from an episode result (same formula as score_and_log)."""
    if r["wonder"] is not None:
        return 1.0 + (H - r["wonder"]) / H
    st, s = r["age"], r["stock"]
    have = lambda i, need: min(s[i], need)
    if st == 0:
        frac = have(0, 500) / 500
    elif st == 1:
        frac = (have(0, 800) + have(2, 200)) / 1000
    elif st == 2:
        frac = (have(0, 1000) + have(2, 800)) / 1800
    else:
        frac = 0.5 * (have(1, 1000) + have(2, 1000) + have(3, 1000)) / 3000 + 0.5 * r["wonder_progress"]
    return 0.999 * (st + frac) / 4


# ----------------------------------------------------------------------------------- policies
A = None  # number of actions, set in main


def agg_state(phi):
    """Aggregated tabular state from the 27 macro features."""
    age = int(np.argmax(phi[7:11]))
    vil = min(6, int(phi[5] * 60 // 10))
    tbin = min(5, int(phi[11] * 6))
    stock = phi[1:5] * 500
    need = [(500, 0), (800, 200), (1000, 800), (0, 0)][age]
    afford = int(stock[0] >= need[0] and stock[2] >= need[1])
    idle = int(phi[25] > 0)
    return (((age * 7 + vil) * 2 + afford) * 6 + tbin) * 2 + idle


def choose(kind, params, phi, legal, prior, rng, eps):
    """Action from a policy description. kind: prior | random | greedy_q | softmax."""
    if kind == "random" or (eps > 0 and rng.random() < eps):
        return int(rng.choice(legal))
    if kind == "prior":
        return prior
    if kind == "q_tab":
        q = params["Q"][agg_state(phi)]
        best = max(q[a] for a in legal)
        return prior if q[prior] >= best - 1e-12 and prior in legal else max(legal, key=lambda a: q[a])
    if kind == "q_lin":
        W = params["W"]
        q = {a: float(W[a] @ phi) for a in legal}
        best = max(q.values())
        return prior if prior in q and q[prior] >= best - 1e-12 else max(q, key=q.get)
    if kind == "q_trees":
        model = params["model"]
        n_actions = params.get("n_actions", A)  # A is None in spawned workers; must be in params
        X = np.array([np.concatenate([phi, np.eye(n_actions)[a]]) for a in legal])
        q = model.predict(X)
        best = q.max()
        i_prior = legal.index(prior) if prior in legal else -1
        return prior if i_prior >= 0 and q[i_prior] >= best - 1e-9 else legal[int(np.argmax(q))]
    if kind == "softmax":
        W, beta = params["W"], params["beta"]
        z = np.array([W[a] @ phi + (beta if a == prior else 0.0) for a in legal])
        if params.get("greedy"):
            return legal[int(np.argmax(z))]
        p = np.exp(z - z.max())
        p /= p.sum()
        return legal[int(rng.choice(len(legal), p=p))]
    raise ValueError(kind)


def run_episode(args):
    """Worker: one episode. Returns the trajectory (phi, legal, prior, action, reward) and the result.

    reward_mode (last element of args, optional):
      'cpp'      – C++ per-step rewards only (default, current behaviour)
      'fitness'  – zero at all steps; terminal fitness(res) on the last step
      'combined' – C++ per-step rewards + terminal fitness(res) on the last step
    This addresses #15: the C++ reward fires only at milestone events (age-up /
    Wonder), giving zero gradient for all resource and production decisions between
    milestones.  'combined' keeps per-step credit assignment while adding a dense
    terminal signal aligned with the evaluation metric.
    """
    if len(args) == 7:
        task, kind, params, eps, seed, record, reward_mode = args
    else:
        task, kind, params, eps, seed, record = args
        reward_mode = "cpp"
    rng = np.random.default_rng(seed)
    env = Env(task)
    traj = []
    t0 = time.time()
    try:
        while not env.done():
            phi = env.features()
            legal = env.legal()
            prior = env.prior()
            a = choose(kind, params, phi, legal, prior, rng, eps)
            r = env.step(a)
            if record:
                step_r = 0.0 if reward_mode == "fitness" else r
                traj.append((phi, legal, prior, a, step_r))
        res = env.result()
    finally:
        env.close()
    res["fitness"] = fitness(res)
    res["wall"] = time.time() - t0
    res["task"] = task
    if record and traj and reward_mode in ("fitness", "combined"):
        phi, legal, prior, a, r = traj[-1]
        traj[-1] = (phi, legal, prior, a, r + res["fitness"])
    return traj, res


# ----------------------------------------------------------------------------------- helpers
def tasks():
    # 17 Nov 2026: AOE_TASKS / AOE_TEST_KEY select the split (v11: results_v11/split_v11.json, key "test", all 30 games).
    t = json.load(open(os.environ.get("AOE_TASKS", os.path.join(ROOT, "results_v5", "tasks_rand1.json"))))
    return t["train"], t[os.environ.get("AOE_TEST_KEY", "test_fast")]


def evaluate(pool, kind, params):
    _, test = tasks()
    p = dict(params) if params else {}
    if kind == "softmax":
        p["greedy"] = True
    out = pool.map(run_episode, [(t, kind, p, 0.0, 1000 + i, False) for i, t in enumerate(test)])
    res = [r for _, r in out]
    w = [r["wonder"] for r in res if r["wonder"] is not None]
    return {"fitness": float(np.mean([r["fitness"] for r in res])), "wonder_rate": len(w) / len(res), "wonder_time": float(np.mean(w)) if w else None,
            "castle_rate": float(np.mean([r["age"] >= 2 for r in res])), "imperial_rate": float(np.mean([r["age"] >= 3 for r in res])),
            "games": [{"map": r["task"]["map"], "seed": r["task"]["seed"], "civ": r["task"]["civ"], "fitness": r["fitness"], "wonder": r["wonder"], "age": r["age"]} for r in res]}


def rounds(pool, n_eps, workers, make_args, update, log, name, ckpts, eval_fn):
    """Batched online training loop: `workers` episodes per round, then update along each."""
    train, _ = tasks()
    done, t0, k = 0, time.time(), 0
    curve = []
    while done < n_eps:
        nb = min(workers, n_eps - done)
        args = [make_args(train[(done + i) % len(train)], done + i) for i in range(nb)]
        out = pool.map(run_episode, args)
        rets = [sum(x[4] for x in traj) for traj, _ in out]
        for traj, res in out:
            update(traj, res)
        done += nb
        k += 1
        curve.append({"episodes": done, "mean_return": float(np.mean(rets)), "mean_fitness": float(np.mean([r["fitness"] for _, r in out]))})
        print(f"{name} round {k} episodes {done} return {np.mean(rets):.3f} fitness {np.mean([r['fitness'] for _, r in out]):.3f} ({time.time() - t0:.0f}s)", flush=True)
        if done in ckpts:
            ev = eval_fn()
            ev.update({"episodes": done, "train_wall_s": time.time() - t0})
            log.append(ev)
            print(f"  eval at {done}: test fitness {ev['fitness']:.3f} wonders {ev['wonder_rate']:.2f}", flush=True)
    return curve


# ----------------------------------------------------------------------------------- algorithms
def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("algo")
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--batch", default=os.path.join(OUT, "rl_batch.pkl"))
    ap.add_argument("--beta0", type=float, default=None, help="actor: starting bonus for the prior's action (default 2, 0 for random inits)")
    ap.add_argument("--init", default=None, help="actor: random initial action preferences: dirichlet | gaussian | lognormal | exponential | poisson")
    ap.add_argument("--tag", default="", help="suffix for the output file")
    ap.add_argument("--lr-decay", dest="lr_decay", type=float, default=1.0, help="actor: learning rate x this after every --lr-decay-every episodes (17 Nov 2026)")
    ap.add_argument("--lr-decay-every", dest="lr_decay_every", type=int, default=8, help="episodes per decay step (18 Nov 2026; 1 = every game)")
    ap.add_argument("--eval-every", dest="eval_every", type=int, default=0, help="also evaluate the greedy policy every K episodes (learning curve)")
    ap.add_argument("--gamma", type=float, default=0.99, help="ac_gae: discount factor (default 0.99)")
    ap.add_argument("--gae-lambda", dest="gae_lambda", type=float, default=0.95, help="ac_gae: GAE lambda (0=TD, 1=MC; default 0.95)")
    ap.add_argument("--critic", default="linear", choices=["linear", "potential", "surrogate", "zero"],
                    help="ac/ac_gae: critic type — linear=w·phi (default), potential=sum logistic milestone probs, "
                         "surrogate=fitted surrogate-reward model, zero=no baseline (pure REINFORCE)")
    ap.add_argument("--reward-mode", dest="reward_mode", default="cpp",
                    choices=["cpp", "fitness", "combined"],
                    help="training reward: cpp=C++ per-step milestones only (default), "
                         "fitness=terminal fitness(res) only, combined=cpp+fitness terminal (#15 fix)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    A = lib().aoe_macro_n_actions()
    F = 27
    rng = np.random.default_rng(a.seed)
    ckpts = {a.episodes // 2, a.episodes}
    if a.eval_every > 0:  # 18 Nov 2026: learning curve (rounds() evaluates when the episode count hits a checkpoint exactly)
        ckpts |= set(range(a.eval_every, a.episodes + 1, a.eval_every))
    log, curve, extra = [], [], {}
    t_start = time.time()
    with Pool(a.workers, initializer=lib) as pool:
        if a.algo in ("prior", "random"):
            log.append({**evaluate(pool, a.algo, {}), "episodes": 0, "train_wall_s": 0})
        elif a.algo == "batch":
            # Behavior data for fqi_trees, lspi and the shaping potential: prior w.p. 0.7, else random.
            train, _ = tasks()
            args = [(train[i % len(train)], "prior", {}, 0.3, 500 + i, True, a.reward_mode) for i in range(a.episodes)]
            out = pool.map(run_episode, args)
            pickle.dump(out, open(a.batch, "wb"))
            extra["episodes"] = len(out)
            extra["mean_fitness"] = float(np.mean([r["fitness"] for _, r in out]))
        elif a.algo == "fit_potential":
            # Phi(s) for shaping: logistic models of "this episode reaches Feudal / Castle / Imperial /
            # finishes the Wonder" from the 27 macro features, fitted on the behavior batch.
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import roc_auc_score
            data = pickle.load(open(a.batch, "rb"))
            Xs, Ys = [], []
            for traj, res in data:
                lab = [res["feudal"] >= 0, res["castle"] >= 0, res["imperial"] >= 0, res["wonder"] is not None]
                for phi, legal, prior, act, r in traj:
                    Xs.append(phi)
                    Ys.append(lab)
            X, Y = np.array(Xs), np.array(Ys, dtype=int)
            models, aucs = [], []
            for k in range(4):
                y = Y[:, k]
                if len(np.unique(y)) < 2:
                    continue
                m = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
                models.append(m)
                aucs.append(float(roc_auc_score(y, m.predict_proba(X)[:, 1])))
            pickle.dump(models, open(os.path.join(OUT, "potential.pkl"), "wb"))
            extra.update({"targets_fitted": len(models), "auc_in_sample": aucs, "rows": int(len(X))})
        elif a.algo == "q_tab":
            Q = np.zeros((4 * 7 * 2 * 6 * 2, A))
            alpha = a.lr or 0.2

            def update(traj, res):
                for t, (phi, legal, prior, act, r) in enumerate(traj):
                    s = agg_state(phi)
                    if t + 1 < len(traj):
                        phi2, legal2 = traj[t + 1][0], traj[t + 1][1]
                        target = r + max(Q[agg_state(phi2)][b] for b in legal2)
                    else:
                        target = r
                    Q[s, act] += alpha * (target - Q[s, act])
            curve = rounds(pool, a.episodes, a.workers, lambda task, i: (task, "q_tab", {"Q": Q}, a.eps, i, True, a.reward_mode), update, log, "q_tab", ckpts,
                           lambda: evaluate(pool, "q_tab", {"Q": Q}))
            extra["states_visited"] = int((np.abs(Q).sum(1) > 0).sum())
        elif a.algo in ("sarsa_lin", "q_lin", "mc_lin"):
            W = np.zeros((A, F))
            alpha = a.lr or 0.02
            lam = 0.8

            def update(traj, res):
                if a.algo == "mc_lin":
                    G = 0.0
                    for phi, legal, prior, act, r in reversed(traj):
                        G += r
                        W[act] += alpha * (G - W[act] @ phi) * phi
                    return
                z = np.zeros_like(W)
                for t, (phi, legal, prior, act, r) in enumerate(traj):
                    q = W[act] @ phi
                    if t + 1 < len(traj):
                        phi2, legal2, prior2, act2 = traj[t + 1][0], traj[t + 1][1], traj[t + 1][2], traj[t + 1][3]
                        nxt = W[act2] @ phi2 if a.algo == "sarsa_lin" else max(W[b] @ phi2 for b in legal2)
                    else:
                        nxt = 0.0
                    delta = r + nxt - q
                    if a.algo == "sarsa_lin":
                        z *= lam
                        z[act] += phi
                        W[:] += alpha * delta * z
                    else:
                        W[act] += alpha * delta * phi
            curve = rounds(pool, a.episodes, a.workers, lambda task, i: (task, "q_lin", {"W": W.copy()}, a.eps, i, True, a.reward_mode), update, log, a.algo, ckpts,
                           lambda: evaluate(pool, "q_lin", {"W": W.copy()}))
        elif a.algo in ("fqi_trees", "lspi"):
            data = pickle.load(open(a.batch, "rb"))
            trans = []
            for traj, res in data:
                for t, (phi, legal, prior, act, r) in enumerate(traj):
                    nxt = (traj[t + 1][0], traj[t + 1][1]) if t + 1 < len(traj) else None
                    trans.append((phi, act, r, nxt))
            onehot = np.eye(A)
            X = np.array([np.concatenate([phi, onehot[act]]) for phi, act, r, nxt in trans])
            R = np.array([r for _, _, r, _ in trans])
            t0 = time.time()
            if a.algo == "fqi_trees":
                from sklearn.ensemble import ExtraTreesRegressor
                model = None
                for it in range(12):
                    if model is None:
                        y = R
                    else:
                        nx = [nxt for _, _, _, nxt in trans]
                        y = R.copy()
                        # 24 Nov: one predict call for all next states (same values; a call per transition took over an hour per iteration)
                        have = [(i, n) for i, n in enumerate(nx) if n is not None]
                        rows = np.array([np.concatenate([n[0], onehot[b]]) for _, n in have for b in n[1]])
                        q = model.predict(rows)
                        starts = np.cumsum([0] + [len(n[1]) for _, n in have])[:-1]
                        y[[i for i, _ in have]] += np.maximum.reduceat(q, starts)
                    model = ExtraTreesRegressor(n_estimators=60, min_samples_leaf=5, n_jobs=a.workers, random_state=it).fit(X, y)
                    print(f"fqi iteration {it} fitted ({time.time() - t0:.0f}s)", flush=True)
                params = {"model": model, "n_actions": A}
                kind = "q_trees"
            else:
                # LSPI with the same block features; policy improvement is greedy with prior tie-break
                # Features are one block per action, so A = sum f1 (f1 - f2)^T only touches the
                # (act, act) and (act, next) blocks: accumulate 27 x 27 outer products per transition.
                d = A * F
                Wl = np.zeros((A, F))
                for it in range(8):
                    A4 = np.zeros((A, F, A, F))
                    bvec = np.zeros((A, F))
                    for phi, act, r, nxt in trans:
                        A4[act, :, act, :] += np.outer(phi, phi)
                        bvec[act] += phi * r
                        if nxt is not None:
                            phi2, legal2 = nxt
                            # greedy next action, ties to the first legal action as in choose()
                            b = max(legal2, key=lambda x: Wl[x] @ phi2)
                            A4[act, :, b, :] -= np.outer(phi, phi2)
                    Amat = A4.reshape(d, d) + np.eye(d) * 1e-3
                    Wl = np.linalg.solve(Amat, bvec.reshape(d)).reshape(A, F)
                    print(f"lspi iteration {it} ({time.time() - t0:.0f}s)", flush=True)
                params = {"W": Wl}
                kind = "q_lin"
            ev = evaluate(pool, kind, params)
            ev.update({"episodes": len(data), "train_wall_s": time.time() - t0, "batch_transitions": len(trans)})
            log.append(ev)
        elif a.algo in ("ac", "ac_shaped", "ac_dirichlet", "ac_gae"):
            W = np.zeros((A, F))
            w = np.zeros(F)
            beta = 2.0
            init = a.init or ("dirichlet" if a.algo == "ac_dirichlet" else None)
            if init:
                # Random initial policy: preferences for each action on the bias feature, from a prior.
                # Probability-type draws (Dirichlet, exponential, Poisson, log-normal weights) are
                # normalized and logged; Gaussian draws are logits directly.
                if init == "dirichlet":
                    p = rng.dirichlet(np.ones(A))
                elif init == "exponential":
                    p = rng.exponential(1.0, A)
                elif init == "poisson":
                    p = rng.poisson(3.0, A) + 0.5
                elif init == "lognormal":
                    p = rng.lognormal(0.0, 1.0, A)
                elif init == "gaussian":
                    p = None
                    W[:, 0] = rng.normal(0.0, 1.0, A)
                else:
                    raise SystemExit("unknown init " + init)
                if p is not None:
                    W[:, 0] = np.log(p / p.sum())
                beta = 0.0
            if a.beta0 is not None:
                beta = a.beta0
            extra["init"] = init or "zero"
            extra["beta0"] = beta
            lr = a.lr or 0.03
            pot = None
            if a.algo == "ac_shaped":
                pot = pickle.load(open(os.path.join(OUT, "potential.pkl"), "rb"))

            # Load critic model for --critic potential/surrogate
            critic_models = None
            critic_kind = a.critic
            if critic_kind == "potential":
                critic_models = pickle.load(open(os.path.join(OUT, "potential.pkl"), "rb"))
            elif critic_kind == "surrogate":
                # surrogate is a list of (feature, model) tuples or a single sklearn model
                srpath = os.path.join(OUT, "surrogate.pkl")
                if os.path.exists(srpath):
                    critic_models = pickle.load(open(srpath, "rb"))
                else:
                    print(f"WARNING: surrogate.pkl not found at {srpath}, falling back to linear critic")
                    critic_kind = "linear"
            extra["critic"] = critic_kind

            def phi_pot(phi):
                return float(sum(m.predict_proba(phi.reshape(1, -1))[0, 1] for m in pot))

            def V_critic(phi):
                """Fixed or learned value estimate V(s) used as baseline."""
                if critic_kind == "linear":
                    return float(w @ phi)
                elif critic_kind == "potential":
                    # sum of 4 logistic P(milestone | phi): ranges roughly 0..4; scale to [0..1]
                    return float(sum(m.predict_proba(phi.reshape(1, -1))[0, 1] for m in critic_models)) / 4.0
                elif critic_kind == "surrogate":
                    if hasattr(critic_models, 'predict'):
                        return float(critic_models.predict(phi.reshape(1, -1))[0])
                    return float(critic_models[0].predict(phi.reshape(1, -1))[0])
                else:  # zero — no baseline
                    return 0.0

            grads = []

            n_upd = 0
            # ac_gae hyperparameters (unused for other ac variants)
            gae_gamma = a.gamma
            gae_lambda = a.gae_lambda

            def update(traj, res):
                nonlocal beta, n_upd
                n_upd += 1
                lr_t = lr * a.lr_decay ** (n_upd // max(1, a.lr_decay_every))
                rews = [x[4] for x in traj]
                if pot is not None:
                    ps = [phi_pot(x[0]) for x in traj] + [0.0]
                    rews = [r + ps[t + 1] - ps[t] for t, r in enumerate(rews)]
                T = len(traj)
                gW, gw, gb = np.zeros_like(W), np.zeros_like(w), 0.0

                if a.algo == "ac_gae":
                    # --- Generalized Advantage Estimation (Schulman et al. 2016) ---
                    # 1. Compute V(s) for all states using the selected critic.
                    phis = [x[0] for x in traj]
                    V = np.array([V_critic(phi) for phi in phis])
                    # 2. TD residuals: delta_t = r_t + gamma*V(s_{t+1}) - V(s_t)
                    #    For the terminal step, V(s_{T}) = 0 (episode ended).
                    delta = np.zeros(T)
                    for t in range(T):
                        v_next = V[t + 1] if t + 1 < T else 0.0
                        delta[t] = rews[t] + gae_gamma * v_next - V[t]
                    # 3. GAE advantages: backward accumulation
                    #    A_t = delta_t + (gamma*lambda)*delta_{t+1} + (gamma*lambda)^2*delta_{t+2} + ...
                    adv = np.zeros(T)
                    running = 0.0
                    for t in range(T - 1, -1, -1):
                        running = delta[t] + gae_gamma * gae_lambda * running
                        adv[t] = running
                    # 4. Critic target: discounted reward-to-go (unbiased MC return)
                    Gret = np.zeros(T)
                    run = 0.0
                    for t in range(T - 1, -1, -1):
                        run = rews[t] + gae_gamma * run
                        Gret[t] = run
                    # 5. Actor gradient using GAE advantages; critic gradient from TD error
                    for t, (phi, legal, prior, act, r) in enumerate(traj):
                        z = np.array([W[b] @ phi + (beta if b == prior else 0.0) for b in legal])
                        pi = np.exp(z - z.max())
                        pi /= pi.sum()
                        for j, b in enumerate(legal):
                            d = ((b == act) - pi[j]) * adv[t]
                            gW[b] += d * phi
                            if b == prior:
                                gb += d
                        # critic: gradient of 0.5*(V(s)-G)^2 w.r.t. w (only for trainable linear critic)
                        if critic_kind == "linear":
                            gw += (V[t] - Gret[t]) * phi
                else:
                    # --- Original REINFORCE with value baseline (gamma=0.99 discount) ---
                    G, run = np.zeros(T), 0.0
                    for t in range(T - 1, -1, -1):
                        run = rews[t] + 0.99 * run
                        G[t] = run
                    for t, (phi, legal, prior, act, r) in enumerate(traj):
                        adv_t = G[t] - V_critic(phi)
                        z = np.array([W[b] @ phi + (beta if b == prior else 0.0) for b in legal])
                        pi = np.exp(z - z.max())
                        pi /= pi.sum()
                        for j, b in enumerate(legal):
                            d = ((b == act) - pi[j]) * adv_t
                            gW[b] += d * phi
                            if b == prior:
                                gb += d
                        if critic_kind == "linear":
                            gw += adv_t * phi

                n = max(1, T)
                grads.append((gW / n).ravel())
                W[:] += lr_t * gW / n
                w[:] += 0.05 * gw / n
                beta += 0.03 * gb / n
            curve = rounds(pool, a.episodes, a.workers, lambda task, i: (task, "softmax", {"W": W.copy(), "beta": beta}, 0.0, i, True, a.reward_mode), update, log, a.algo, ckpts,
                           lambda: evaluate(pool, "softmax", {"W": W.copy(), "beta": beta}))
            G = np.array(grads)
            gbar = G.mean(0)
            var = G.var(0, ddof=1).sum()
            extra.update({"beta_end": float(beta), "w_norm": float(np.linalg.norm(W)),
                          "grad_mean_sq_norm": float(gbar @ gbar), "grad_var_trace": float(var),
                          "episodes_for_snr1": float(var / max(gbar @ gbar, 1e-18))})
            if a.algo == "ac_gae":
                extra.update({"gamma": gae_gamma, "gae_lambda": gae_lambda})
        else:
            raise SystemExit("unknown algo " + a.algo)
    out = {"algo": a.algo, "episodes": a.episodes, "wall_s": time.time() - t_start, "evals": log, "train_curve": curve, **extra}
    out["lr"] = a.lr
    out["lr_decay"], out["lr_decay_every"] = a.lr_decay, a.lr_decay_every
    name = f"rl_{a.algo}{('_' + a.tag) if a.tag else ''}"
    json.dump(out, open(os.path.join(OUT, name + ".json"), "w"), indent=1, default=float)
    print("wrote", os.path.join(OUT, name + ".json"))


if __name__ == "__main__":
    main()
