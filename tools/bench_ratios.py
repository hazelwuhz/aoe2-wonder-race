"""Same search loops as aoe2sim hill/cem/ac/mcts.

Both sides use ActionEco's boom_30 prior (`prior_action`), the 27 features from
`MacroEnv.features`, and every name in `data/macro_actions.json`.

Hill climbing evaluates the starting sheet and eight neighbors (±2 on lumber,
mill, barracks, and farm). Cross-entropy evaluates 8 Gaussian samples.
Actor-critic is four episodes and one masked linear update. MCTS is
`aoe2_revised.mcts.MCTS`: 4 simulations, lookahead 240 s, depth 3, decision
every 30 s, expansion seed 0.

Cross-entropy uses random.Random.gauss (CPython's cached Box-Muller) and
round-half-even. The actor samples with the inverse CDF of random.Random.random.
MCTS shuffles with random.Random, the same Fisher-Yates as C++ PyRandom.
"""

from __future__ import annotations

import random
import time

import numpy as np

from aoe2_revised.macro_actions import MACRO_ACTIONS, MacroEnv
from aoe2_revised.mcts import MCTS

BASE = (6, 10, 16, 22)
NAMES = ("lumber_at", "mill_at", "barracks_at", "farm_at_villager_count")


def play(seed, seconds, sheet):
    env = MacroEnv(seed, horizon=max(1800.0, seconds), interval=20.0, tick=0.5, legacy_gather_reach=True)
    for name, value in zip(NAMES, sheet):
        setattr(env.pol, name, int(value))
    env.run_prior(seconds)
    return sum(v.owner == 1 for v in env.sim.villagers.values())


def hill(seed, seconds):
    base = list(BASE)
    best = play(seed, seconds, base)
    for dim in range(4):
        for delta in (-2, 2):
            sheet = list(base)
            sheet[dim] = max(0, sheet[dim] + delta)
            best = max(best, play(seed, seconds, sheet))
    return best


def cem(seed, seconds):
    rng = random.Random(seed)
    scores = []
    for _ in range(8):
        sheet = [max(0, int(round(b + rng.gauss(0.0, 2.0)))) for b in BASE]
        scores.append(play(seed, seconds, sheet))
    scores.sort(reverse=True)
    return scores[0]


def _inverse_cdf(rng, probs, legal):
    u = rng.random()
    acc = 0.0
    act = legal[0]
    for a in legal:
        acc += float(probs[a])
        if u <= acc:
            return a
    return act


def ac(seed, seconds):
    rng = random.Random(seed + 1)
    env0 = MacroEnv(seed, horizon=max(1800.0, seconds), interval=30.0, tick=0.5, legacy_gather_reach=True, play_to_wonder=False)
    A, F = len(MACRO_ACTIONS), int(env0.features().shape[0])
    if F != 27:
        raise RuntimeError(f"expected 27 features, got {F}")
    W = np.zeros((A, F))
    beta = 0.0
    w = np.zeros(F)
    gW = np.zeros_like(W)
    gb = 0.0
    gw = np.zeros(F)
    nsteps = 0
    actions = []
    for _ep in range(4):
        env = MacroEnv(seed, horizon=max(1800.0, seconds), interval=30.0, tick=0.5, legacy_gather_reach=True, play_to_wonder=False)
        traj = []
        while not env.done and env.sim.time + 1e-9 < seconds:
            phi = env.features()
            mask = env.legal_mask()
            prior = env.prior_action_index()
            logits = np.full(A, -1e9)
            logits[mask] = W[mask] @ phi
            logits[prior] += beta
            logits = np.where(mask, logits, -1e9)
            z = logits - logits.max()
            p = np.exp(z)
            p[~mask] = 0.0
            p /= p.sum()
            legal = [i for i in range(A) if mask[i]]
            act = _inverse_cdf(rng, p, legal)
            actions.append(act)
            reward, _ = env.step(act)
            traj.append((phi, mask.copy(), act, prior, reward))
        G = np.zeros(len(traj))
        run = 0.0
        for t in range(len(traj) - 1, -1, -1):
            run = traj[t][4] + run
            G[t] = run
        for t, (phi, mask, act, prior, _reward) in enumerate(traj):
            logits = W @ phi
            logits[prior] += beta
            logits = np.where(mask, logits, -1e9)
            z = logits - logits.max()
            prob = np.exp(z)
            prob[~mask] = 0.0
            prob /= prob.sum()
            v = float(w @ phi)
            adv = G[t] - v
            d = np.zeros(A)
            d[mask] = -prob[mask] * adv
            d[act] += adv
            gW += np.outer(d, phi)
            gb += d[prior]
            gw += (G[t] - v) * phi
            nsteps += 1
    if nsteps:
        W += 0.03 * gW / nsteps
        beta += 0.03 * gb / nsteps
        w += 0.05 * gw / nsteps
    return nsteps, actions


def draws(seed, seconds):
    rng = random.Random(seed)
    print("cem")
    for _ in range(8):
        sheet = [max(0, int(round(b + rng.gauss(0.0, 2.0)))) for b in BASE]
        print(" ".join(str(v) for v in sheet))
    env = MacroEnv(seed, horizon=max(1800.0, seconds), interval=30.0, tick=0.5, legacy_gather_reach=True, play_to_wonder=False)
    node = MCTS(n_sims=4, c=0.3, lookahead=240.0, max_depth=3, seed=0)._make_node(env)
    print("untried", " ".join(str(i) for i in node.untried))
    _steps, actions = ac(seed, seconds)
    print("ac", " ".join(str(a) for a in actions))


def mcts(seed, seconds):
    env = MacroEnv(seed, horizon=max(1800.0, seconds), interval=30.0, tick=0.5, legacy_gather_reach=True, play_to_wonder=False)
    agent = MCTS(n_sims=4, c=0.3, lookahead=240.0, max_depth=3, seed=0)
    while not env.done and env.sim.time + 1e-9 < seconds:
        env.step(agent.choose(env))
    return env


def _event_sha(env) -> str:
    import hashlib
    lines = []
    for e in env.sim.events:
        lines.append(f"{e.kind}\t{int(round(e.time * 1e6))}\t{e.actor}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def main():
    import sys
    which = sys.argv[1]
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
    seed = 7000
    score = None
    finished = None
    t0 = time.perf_counter()
    if which == "hill":
        score = hill(seed, seconds)
    elif which == "cem":
        score = cem(seed, seconds)
    elif which == "ac":
        score = ac(seed, seconds)[0]
    elif which == "mcts":
        finished = mcts(seed, seconds)
    elif which == "draws":
        draws(seed, seconds)
        return
    else:
        raise SystemExit("hill|cem|ac|mcts|draws")
    print(f"wall_s {time.perf_counter() - t0:.6f}")
    if finished is not None:
        print("score", _event_sha(finished))
    else:
        print("score", score)


if __name__ == "__main__":
    main()
