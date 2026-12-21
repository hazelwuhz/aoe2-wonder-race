#!/usr/bin/env python3
"""Elimination tournament with equal game budgets (issue #136).

The round-1 runs behind TOURNAMENT_24_SUMMARY.json and TOURNAMENT_32_SUMMARY.json
capped each algorithm at about 2,400 CPU-seconds (``anchor_cpu_s``). Fast algorithms
used that time for up to four hyperparameter trials and slow ones for one, so the
comparison was not equal. That runner (``tournament_24_algos.py``) is not committed.
This one replaces the CPU cap with a game budget:

* Every algorithm gets the same number of hyperparameter trials (``--trials K``). By
  default K is the size of the hyperparameter grid (4), so every setting is tried; a
  smaller K needs ``--allow-partial-grid``.
* Every trial is long enough for at least ``--min-iterations M`` iterations of every
  algorithm (default 3): M generations of a parameter search, or M passes over the
  training maps for reinforcement learning and AC-MCTS. If ``--games-per-trial`` is not
  given, G is the smallest budget that every algorithm can spend exactly and that meets
  this floor; a G below the floor is refused. The floor never changes the equality:
  everyone still gets the same G, and the floor only decides how big G must be.
* Every trial gets the same number of full-length games on the round's training maps
  (``--games-per-trial G``). That count includes the games used to score the trial's
  final policy for choosing between trials. Games are never shortened: the horizon is
  7,200 game seconds unless a test asks for less.
* CPU time is measured per trial and logged, but it is not a cap.
* The engine counts every game it starts (``--ledger-out``), by phase, and refuses
  any training game beyond ``G`` (``--ledger-train-cap``). After each trial the harness
  checks the engine's count against the plan and stops on any difference.

How each family spends G games (T = number of training tasks):

* Parameter search (``transfer``): the start vector and 8 candidates per generation,
  each played on all T tasks: G = T * (1 + 8k), k generations. The trial is scored on
  the best vector's games on the T tasks. The search compares candidates by Wonders
  and Wonder time too (``transfer --objective wonders``).
* Reinforcement and imitation learning (``rl_train``): G - T training episodes, then
  the greedy final policy on the T tasks (``--select-key``) for the trial's score.
* Actor-critic MCTS (``macroeval --method acmcts``): G - T actor training episodes,
  then the planner on the T tasks for the trial's score.
* Planners without training (``macroeval`` mcts, sampled_successors): they are
  deterministic for a given task, so instead of replaying the same games they spend
  G on a search over their own settings (``PLANNER_SPACES``): each configuration is
  played once on the T tasks, so a trial tries G / T configurations, and the K trials
  never repeat one. A space too small to fill the budget is reported as
  "budget not usable".

Trials and algorithms are compared on game metrics, not on a fitness score: more
Wonders finished within the horizon, then a faster median Wonder time with unfinished
games counted at the horizon, then a faster mean on the same terms; only when those
tie, the furthest and earliest age-ups. Trials are chosen on the training maps
(ties: the lower trial index). Evaluation games never choose a trial; they rank the
algorithms, and the top half, rounded up, advance.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import resource
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
FULL_HORIZON_S = 7200
MAP_CACHE_GZ = ROOT / "results_v11" / "scenario_cache" / "named_map_cache_real.json.gz"
CANDIDATES_PER_GENERATION = 8  # run_multimap in src/main.cpp

Task = tuple[str, int, str]  # (map key, map seed, civilization)

# Tournament name -> (family, engine name). Names follow TOURNAMENT_32_SUMMARY.json.
ALGORITHMS: dict[str, tuple[str, str]] = {
    "ps_cem": ("vector", "cem"),
    "ps_hill": ("vector", "hill"),
    "ps_spsa": ("vector", "spsa"),
    "ps_diag_nes": ("vector", "es"),
    "rl_q_tab": ("rl", "q_tab"),
    "rl_dyna_q": ("rl", "dyna_q"),
    "rl_sarsa_lin": ("rl", "sarsa_lin"),
    "rl_q_lin": ("rl", "q_lin"),
    "rl_mc_lin": ("rl", "mc_lin"),
    "rl_per_q": ("rl", "prioritized_replay_lin"),
    "rl_fqi_trees": ("rl", "fqi_trees"),
    "rl_lspi": ("rl", "lspi"),
    "rl_reinforce": ("rl", "reinforce"),
    "rl_ac_gae": ("rl", "ac_gae"),
    "il_bc": ("rl", "behavioral_cloning"),
    "il_dagger": ("rl", "dagger"),
    "plan_acmcts": ("acmcts", "acmcts"),
    "plan_mcts": ("planner", "mcts"),
    "plan_sampled_successors": ("planner", "sampled_successors"),
}

# Tournament algorithms this runner cannot run from the engine on main, and why.
NOT_COVERED: dict[str, str] = {
    "ps_genetic": "Python loop over evalvecs in the uncommitted tournament script; no C++ version",
    "ps_hooke_jeeves": "Python loop over evalvecs in the uncommitted tournament script; no C++ version",
    "ps_block_sgd": "Python loop over evalvecs in the uncommitted tournament script; no C++ version",
    "ps_hill_thompson": "Python loop over evalvecs; the C++ 'hill' is a different (1+8) search",
    "ps_cma_es": "analysis/cma_es.py (Python driver over evalvecs); not wired to the game ledger",
    "ps_iso_es": "analysis/cma_es.py (Python driver over evalvecs); not wired to the game ledger",
    "rl_trpo": "only on branch wip/transfer-1v1-duel-and-handoff",
    "rl_ppo": "only on branch wip/transfer-1v1-duel-and-handoff",
    "rl_natural_pg": "only on branch wip/transfer-1v1-duel-and-handoff",
    "rl_replay_q": "only on branch wip/transfer-1v1-duel-and-handoff",
    "plan_pomcp": "only on branch wip/transfer-1v1-duel-and-handoff (duel command)",
    "plan_despot": "only on branch wip/transfer-1v1-duel-and-handoff (duel command)",
    "plan_mcts_dpw": "only on branch wip/transfer-1v1-duel-and-handoff (duel command)",
    "plan_mcts_pw": "only on branch wip/transfer-1v1-duel-and-handoff (duel command)",
}

# Hyperparameter settings, one per trial in this order. Trial 0 is the engine default.
_VECTOR_GRID = [{"step": 0.08}, {"step": 0.05}, {"step": 0.12}, {"step": 0.16}]
_TAB_GRID = [{"lr": 0.2, "eps": 0.1}, {"lr": 0.1, "eps": 0.05}, {"lr": 0.4, "eps": 0.2}, {"lr": 0.05, "eps": 0.3}]
_LIN_GRID = [{"lr": 0.02, "eps": 0.1}, {"lr": 0.01, "eps": 0.05}, {"lr": 0.05, "eps": 0.2}, {"lr": 0.1, "eps": 0.3}]
_BATCH_GRID = [{"eps": 0.3}, {"eps": 0.1}, {"eps": 0.2}, {"eps": 0.5}]
_PG_GRID = [{"lr": 0.03}, {"lr": 0.01}, {"lr": 0.1}, {"lr": 0.3}]
HP_GRIDS: dict[str, list[dict[str, Any]]] = {
    **{a: _VECTOR_GRID for a, (fam, _) in ALGORITHMS.items() if fam == "vector"},
    "rl_q_tab": _TAB_GRID,
    "rl_dyna_q": _TAB_GRID,
    "rl_sarsa_lin": _LIN_GRID,
    "rl_q_lin": _LIN_GRID,
    "rl_mc_lin": _LIN_GRID,
    "rl_per_q": _LIN_GRID,
    "rl_fqi_trees": _BATCH_GRID,
    "rl_lspi": _BATCH_GRID,
    "rl_reinforce": _PG_GRID,
    "rl_ac_gae": [{"lr": 0.03, "gae_lambda": 0.95}, {"lr": 0.01, "gae_lambda": 0.9},
                  {"lr": 0.1, "gae_lambda": 0.97}, {"lr": 0.3, "gae_lambda": 0.8}],
    "il_bc": _PG_GRID,
    "il_dagger": _PG_GRID,
    "plan_acmcts": [{"sims": 4, "ac_lr": 0.03}, {"sims": 8, "ac_lr": 0.01},
                    {"sims": 2, "ac_lr": 0.1}, {"sims": 16, "ac_lr": 0.03}],
}

VECTOR_RNG = 7100  # same search seed in every trial, so trials differ only in hyperparameters

# No fitness score in training either: the parameter searches compare candidates by
# Wonders finished, then censored median and mean Wonder time (transfer --objective
# wonders), and the learners get only the engine's per-decision reward, without the
# fitness term of rl_train's old "combined" mode. Both are the engine defaults now; the
# runner passes them anyway so a build with other defaults cannot change the experiment.
SEARCH_OBJECTIVE = "wonders"
RL_REWARD_MODE = "cpp"

# Planners without training spend their budget on a search over their own settings: each
# configuration is played once on every training map (T games), so a trial of G games
# tries G / T configurations. MCTS settings follow the MCTS rows of issues #23 and #60
# (simulations, exploration constant c, lookahead, tree depth, decision interval).
# Simulations start at 16 because the root has 15 to 45 legal actions and each
# simulation expands one untried action, so fewer never reach the UCB choice. The engine default comes first in trial 0.
PLANNER_DEFAULTS: dict[str, dict[str, Any]] = {
    "plan_mcts": {"sims": 4, "mcts_c": 0.3, "lookahead": 240, "depth": 3, "interval": 20},
    "plan_sampled_successors": {"successor_samples": 1, "sample_depth": 2, "interval": 20},
}
PLANNER_SPACES: dict[str, dict[str, list[Any]]] = {
    "plan_mcts": {"sims": [16, 32, 64], "mcts_c": [0.1, 0.3, 1.0], "lookahead": [60, 120, 240, 360],
                  "depth": [2, 3, 4], "interval": [20, 30]},
    "plan_sampled_successors": {"successor_samples": [1, 2, 3, 4], "sample_depth": [1, 2, 3], "interval": [20, 30]},
}


class BudgetError(RuntimeError):
    """The plan cannot give every algorithm the same budget, or the engine's count differs."""


@dataclass(frozen=True)
class TrialPlan:
    algo: str
    family: str
    engine_name: str
    games_per_trial: int
    train_tasks: int
    native: dict[str, int]        # engine arguments that set the number of games
    expected_train: int           # games the engine must count in phase train
    expected_select: int          # games the engine must count in phase select
    budget_usable: bool           # False only for planners without training
    iterations: int = 0           # generations (vector) or passes over the train maps (rl, acmcts)

    @property
    def budgeted_games(self) -> int:
        return self.expected_train + self.expected_select


def plan_trial(algo: str, games_per_trial: int, n_train: int) -> TrialPlan:
    """Engine arguments that make one trial of ``algo`` play exactly ``games_per_trial`` games."""
    if algo not in ALGORITHMS:
        why = NOT_COVERED.get(algo, "unknown algorithm")
        raise BudgetError(f"{algo} is not supported: {why}")
    family, engine = ALGORITHMS[algo]
    g, t = games_per_trial, n_train
    if t < 1 or g < 1:
        raise BudgetError("games per trial and training tasks must be positive")
    if family == "vector":
        passes, rest = divmod(g, t)
        generations, extra = divmod(passes - 1, CANDIDATES_PER_GENERATION)
        if rest or extra or generations < 1:
            raise BudgetError(f"{algo}: {g} games is not T*(1+8k) for T={t} training tasks; "
                              f"valid values start {valid_budgets(t)[:4]}")
        cands = generations * CANDIDATES_PER_GENERATION
        return TrialPlan(algo, family, engine, g, t, {"budget_candidates": cands}, g, 0, True, generations)
    if family in ("rl", "acmcts"):
        if g <= t:
            raise BudgetError(f"{algo}: {g} games leaves no training episodes after {t} selection games")
        return TrialPlan(algo, family, engine, g, t, {"episodes": g - t}, g - t, t, True, (g - t) // t)
    if family == "planner":
        per = g // t
        return TrialPlan(algo, family, engine, g, t, {"configs_per_trial": per}, 0, per * t, g == per * t)
    raise BudgetError(f"unknown family {family}")


def valid_budgets(n_train: int, limit: int = 8) -> list[int]:
    """Games per trial that every family can spend exactly: T * (1 + 8k)."""
    return [n_train * (1 + CANDIDATES_PER_GENERATION * k) for k in range(1, limit + 1)]


DEFAULT_MIN_ITERATIONS = 3
DEFAULT_TRIALS = 4


def iteration_floor(algo: str, n_train: int, min_iterations: int) -> int:
    """Fewest games per trial that give ``algo`` ``min_iterations`` iterations.

    One iteration is one generation of 8 candidates on every training map (parameter
    searches) or one pass of training episodes over the training maps (reinforcement
    learning, imitation learning, AC-MCTS). Planners without training have no
    iterations, so their floor is 0.
    """
    family = ALGORITHMS[algo][0] if algo in ALGORITHMS else None
    if family == "vector":
        return n_train * (1 + CANDIDATES_PER_GENERATION * min_iterations)
    if family in ("rl", "acmcts"):
        return n_train * (1 + min_iterations)
    return 0


def smallest_budget(algos: list[str], n_train: int, min_iterations: int, limit: int = 100_000) -> int:
    """Smallest G that every algorithm can spend exactly and that meets every iteration floor."""
    if min_iterations < 1:
        raise BudgetError("the minimum number of iterations must be at least 1")
    floor = max([n_train * 2] + [iteration_floor(a, n_train, min_iterations) for a in algos])
    for g in range(floor, limit + 1):
        try:
            plans = [plan_trial(a, g, n_train) for a in algos]
        except BudgetError:
            continue
        if all(p.iterations >= min_iterations for p in plans if p.family != "planner"):
            return g
    raise BudgetError(f"no budget up to {limit} games meets the floor of {min_iterations} iterations")


def check_iteration_floor(plans: list[TrialPlan], min_iterations: int) -> None:
    short = [f"{p.algo} ({p.iterations})" for p in plans if p.family != "planner" and p.iterations < min_iterations]
    if short:
        need = smallest_budget([p.algo for p in plans], plans[0].train_tasks, min_iterations)
        raise BudgetError(f"{plans[0].games_per_trial} games per trial gives fewer than {min_iterations} "
                          f"iterations to {', '.join(short)}; the floor needs at least {need} "
                          f"(leave out --games-per-trial to use the smallest valid budget)")


def full_grid_trials(algos: list[str]) -> int:
    """Trials needed to try every hyperparameter setting of every algorithm.

    Equal trials can cover every grid only when the grids have the same length, so
    grids of different lengths are refused rather than silently cut or overrun.
    """
    sizes = {a: len(HP_GRIDS[a]) for a in algos if a in HP_GRIDS}
    if not sizes:
        return DEFAULT_TRIALS
    if len(set(sizes.values())) > 1:
        raise BudgetError("hyperparameter grids differ in length "
                          f"({', '.join(f'{a} {n}' for a, n in sorted(sizes.items()))}); give every "
                          "algorithm the same number of settings so equal trials try them all")
    return max(sizes.values())


def planner_configs(algo: str) -> list[dict[str, Any]]:
    """Every configuration of a planner's space, engine default first, the rest in a fixed
    shuffled order so that any prefix covers the space evenly."""
    import itertools
    import random
    space = PLANNER_SPACES[algo]
    default = dict(PLANNER_DEFAULTS[algo])
    rest = [dict(zip(space, values)) for values in itertools.product(*space.values())]
    rest = [c for c in rest if c != default]
    random.Random(VECTOR_RNG).shuffle(rest)
    return [default] + rest


def planner_trials(algo: str, trials: int, configs_per_trial: int) -> list[dict[str, Any]]:
    """Split the planner's configurations over the trials without repeats. A trial gets
    configs_per_trial of them, or fewer when the space is too small to fill every trial."""
    configs = planner_configs(algo)
    per = min(configs_per_trial, math.ceil(len(configs) / trials))
    return [{"configs": configs[k * per:(k + 1) * per]} for k in range(trials)]


def hyperparameters(algo: str, trials: int, configs_per_trial: int | None = None) -> list[dict[str, Any]]:
    if algo in PLANNER_SPACES:
        return planner_trials(algo, trials, configs_per_trial or 1)
    grid = HP_GRIDS[algo]
    if trials > len(grid):
        raise BudgetError(f"{algo} has {len(grid)} hyperparameter settings; {trials} trials requested")
    return [dict(h) for h in grid[:trials]]


def task_spec(tasks: list[Task]) -> str:
    return ",".join(f"{m}@{s}:{c}" for m, s, c in tasks)


# --------------------------------------------------------------------------- results

@dataclass
class EvalGame:
    """One game's outcome in game terms (times in game seconds; None when not reached)."""
    map: str
    seed: int
    civ: str
    wonder_s: float | None
    age: int            # furthest age reached: 0 Dark, 1 Feudal, 2 Castle, 3 Imperial
    failed: bool
    feudal_s: float | None = None
    castle_s: float | None = None
    imperial_s: float | None = None


_AGES = {"dark": 0, "feudal": 1, "castle": 2, "imperial": 3}


def _age(value: Any) -> int:
    if isinstance(value, str):
        return _AGES.get(value.lower(), 0)
    return int(value or 0)


def _t(value: Any) -> float | None:
    return None if value is None or (isinstance(value, (int, float)) and value < 0) else float(value)


def game_from_engine(g: dict[str, Any]) -> EvalGame:
    """Normalise a game record from transfer/evalvecs/macroeval or rl_train."""
    failed = bool(g.get("failed", False)) or g.get("status", "played") != "played"
    return EvalGame(g.get("map", "?"), int(g.get("seed", 0)), g.get("civ", "?"), _t(g.get("wonder")),
                    _age(g.get("age")), failed,
                    _t(g.get("feudal_at", g.get("feudal"))), _t(g.get("castle_at", g.get("castle"))),
                    _t(g.get("imperial_at", g.get("imperial"))))


def game_metrics(games: list[EvalGame], horizon: float) -> dict[str, Any]:
    """Wonder Race eco-mode metrics: Wonders finished within the horizon and their times.

    Unfinished games count at the horizon in the censored median and mean. Age times are
    reported with how many games reached that age.
    """
    ok = [g for g in games if not g.failed]
    finished = [g.wonder_s for g in ok if g.wonder_s is not None and g.wonder_s <= horizon]
    censored = [g.wonder_s if (not g.failed and g.wonder_s is not None and g.wonder_s <= horizon) else horizon
                for g in games]

    def age_stats(attr: str) -> tuple[int, float | None, float]:
        times = [getattr(g, attr) for g in ok if getattr(g, attr) is not None]
        cens = [getattr(g, attr) if (not g.failed and getattr(g, attr) is not None) else horizon for g in games]
        return len(times), (round(statistics.median(times), 1) if times else None), (statistics.mean(cens) if cens else horizon)

    out: dict[str, Any] = {
        "n": len(games),
        "failed": len(games) - len(ok),
        "wonders": len(finished),
        "wonder_rate": round(len(finished) / len(games), 4) if games else None,
        "wonder_median_s": round(statistics.median(finished), 1) if finished else None,
        "wonder_mean_s": round(statistics.mean(finished), 1) if finished else None,
        "censored_median_s": round(statistics.median(censored), 1) if censored else None,
        "censored_mean_s": round(statistics.mean(censored), 1) if censored else None,
        "mean_age": round(statistics.mean([g.age for g in ok]), 3) if ok else 0.0,
    }
    for attr, name in (("feudal_s", "feudal"), ("castle_s", "castle"), ("imperial_s", "imperial")):
        n, med, cens = age_stats(attr)
        out[f"{name}_reached"] = n
        out[f"{name}_median_s"] = med
        out[f"{name}_censored_mean_s"] = round(cens, 1)
    return out


def metric_key(m: dict[str, Any]) -> tuple:
    """Smaller is better: more Wonders, then faster censored median and mean Wonder time;
    only when Wonder counts and times tie, further and earlier age-ups."""
    inf = math.inf
    return (-m["wonders"],
            m["censored_median_s"] if m["censored_median_s"] is not None else inf,
            m["censored_mean_s"] if m["censored_mean_s"] is not None else inf,
            -m["mean_age"],
            m["imperial_censored_mean_s"], m["castle_censored_mean_s"], m["feudal_censored_mean_s"])


@dataclass
class TrialResult:
    algo: str
    trial: int
    hp: dict[str, Any]
    plan: TrialPlan
    selection: dict[str, Any]          # game_metrics of the selection games on the training maps
    selection_games: list[EvalGame]
    ledger: dict[str, Any]
    cpu_s: float
    wall_s: float
    eval_games: list[EvalGame] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)
    best_hp: dict[str, Any] | None = None  # planners: the configuration chosen inside the trial

    @property
    def chosen_hp(self) -> dict[str, Any]:
        return self.best_hp if self.best_hp is not None else self.hp

    def row(self) -> dict[str, Any]:
        lg = self.ledger["games"]
        return {
            "algo": self.algo, "trial": self.trial, "hp": self.hp,
            "family": self.plan.family, "engine_name": self.plan.engine_name,
            "games_per_trial_budget": self.plan.games_per_trial,
            "train_tasks": self.plan.train_tasks,
            "train_games": lg["train"], "select_games": lg["select"],
            "budgeted_games_played": lg["train"] + lg["select"],
            "eval_games": lg["eval"], "replay_games": lg["replay"],
            "budget_usable": self.plan.budget_usable,
            "iterations": self.plan.iterations,
            "horizon_s": self.ledger["horizon_s"],
            "selection": self.selection,
            "chosen_hp": self.chosen_hp,
            "cpu_s": round(self.cpu_s, 2), "wall_s": round(self.wall_s, 2),
            "artifacts": self.artifacts,
        }


def check_ledger(ledger: dict[str, Any], plan: TrialPlan, horizon: float, eval_games: int | None = None) -> None:
    """Raise BudgetError unless the engine played exactly the planned games at full length."""
    games = ledger["games"]
    problems = []
    if ledger.get("refused", 0):
        problems.append(f"engine refused {ledger['refused']} games over the cap")
    if games["train"] != plan.expected_train:
        problems.append(f"train games {games['train']} != planned {plan.expected_train}")
    if games["select"] != plan.expected_select:
        problems.append(f"select games {games['select']} != planned {plan.expected_select}")
    if eval_games is not None and games["eval"] != eval_games:
        problems.append(f"eval games {games['eval']} != planned {eval_games}")
    if games.get("other", 0):
        problems.append(f"{games['other']} games without a phase")
    for phase, span in ledger["horizon_s"].items():
        if span and (span["min"] != horizon or span["max"] != horizon):
            problems.append(f"{phase} horizon {span} != {horizon} s")
    if problems:
        raise BudgetError(f"{plan.algo}: " + "; ".join(problems))


def merge_ledgers(*ledgers: dict[str, Any]) -> dict[str, Any]:
    games = {k: 0 for k in ("train", "select", "eval", "replay", "other")}
    spans: dict[str, Any] = {k: None for k in games}
    refused = 0
    for lg in ledgers:
        refused += lg.get("refused", 0)
        for k in games:
            games[k] += lg["games"][k]
            s = lg["horizon_s"][k]
            if s:
                cur = spans[k]
                spans[k] = dict(s) if cur is None else {"min": min(cur["min"], s["min"]), "max": max(cur["max"], s["max"])}
    return {"version": "game-ledger-1", "games": games, "horizon_s": spans, "refused": refused}


def select_trial(scores: list[tuple[int, dict[str, Any]]]) -> int:
    """Index of the trial whose selection games on the training maps did best by
    metric_key (Wonders, then Wonder time); ties go to the lower index.

    Takes only (trial index, training-map metrics) so evaluation results cannot leak in.
    """
    if not scores:
        raise ValueError("no trials")
    return min(scores, key=lambda s: (metric_key(s[1]), s[0]))[0]


def summarize_eval(games: list[EvalGame], horizon: float) -> dict[str, Any]:
    return {**game_metrics(games, horizon), "per_game": [g.__dict__ for g in games]}


def rank_algorithms(summaries: dict[str, dict[str, Any]]) -> list[str]:
    return sorted(summaries, key=lambda a: (metric_key(summaries[a]), a))


def survivors(ranking: list[str]) -> list[str]:
    return ranking[: math.ceil(len(ranking) / 2)]


def equal_budget_check(rows: list[dict[str, Any]], trials: int, games_per_trial: int,
                       min_iterations: int | None = None) -> dict[str, Any]:
    """Per-algorithm totals for one round and whether every budget was the same."""
    per: dict[str, dict[str, Any]] = {}
    for r in rows:
        p = per.setdefault(r["algo"], {"trials": 0, "budgeted_games": 0, "train_games": 0, "select_games": 0,
                                       "eval_games": 0, "replay_games": 0, "cpu_s": 0.0,
                                       "budget_usable": r["budget_usable"], "settings": [],
                                       "iterations_min": None, "family": r.get("family")})
        p["trials"] += 1
        for setting in (r.get("hp") or {}).get("configs", [r.get("hp")]):
            if setting not in p["settings"]:
                p["settings"].append(setting)
        if r["budget_usable"] and "iterations" in r and r.get("family") != "planner":
            it = r["iterations"]
            p["iterations_min"] = it if p["iterations_min"] is None else min(p["iterations_min"], it)
        p["budgeted_games"] += r["budgeted_games_played"]
        for k in ("train_games", "select_games", "eval_games", "replay_games"):
            p[k] += r[k]
        p["cpu_s"] = round(p["cpu_s"] + r["cpu_s"], 2)
    budget = trials * games_per_trial
    trainable = {a: p for a, p in per.items() if p["budget_usable"]}
    def wanted(a: str) -> int:
        if a in PLANNER_SPACES:  # as many configurations as the budget pays for, at most the whole space
            return min(len(planner_configs(a)), trials * max(1, games_per_trial // rows_train_tasks(a)))
        return len(HP_GRIDS.get(a, []))

    def rows_train_tasks(a: str) -> int:
        r = next(r for r in rows if r["algo"] == a)
        return int(r.get("train_tasks") or 1)

    explored = {a: len(p["settings"]) >= wanted(a) for a, p in per.items()}
    floor_met = None
    if min_iterations is not None:
        floor_met = all(p["iterations_min"] is not None and p["iterations_min"] >= min_iterations
                        for p in trainable.values() if p["family"] != "planner")
    return {
        "trials_per_algorithm": trials,
        "games_per_trial": games_per_trial,
        "budget_games_per_algorithm": budget,
        "equal_trials": all(p["trials"] == trials for p in per.values()),
        "equal_games_trainable": all(p["budgeted_games"] == budget for p in trainable.values()),
        "budget_not_usable": sorted(a for a, p in per.items() if not p["budget_usable"]),
        "all_settings_explored": all(explored.values()),
        "settings_not_explored": sorted(a for a, ok in explored.items() if not ok),
        "min_iterations": min_iterations,
        "iteration_floor_met": floor_met,
        "per_algorithm": per,
    }


# --------------------------------------------------------------------------- engine calls

@dataclass
class Engine:
    binary: Path
    work: Path
    threads: int
    horizon: int
    env: dict[str, str]
    runner: Callable[..., Any] = subprocess.run

    def run(self, args: list[str], tag: str, ledger_phase: str | None = None,
            cap: int | None = None) -> tuple[dict[str, Any], float, float]:
        """Run the engine; return (ledger, child CPU seconds, wall seconds)."""
        ledger_path = self.work / f"{tag}.ledger.json"
        log_path = self.work / f"{tag}.log"
        cmd = [str(self.binary), *args, "--ledger-out", str(ledger_path)]
        if cap is not None:
            cmd += ["--ledger-train-cap", str(cap)]
        if ledger_phase is not None:
            cmd += ["--ledger-phase", ledger_phase]
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.time()
        with log_path.open("w") as log:
            proc = self.runner(cmd, env=self.env, stdout=log, stderr=subprocess.STDOUT)
        wall = time.time() - t0
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
        if proc.returncode != 0:
            raise RuntimeError(f"engine failed ({proc.returncode}): {' '.join(cmd)}; see {log_path}")
        return json.loads(ledger_path.read_text()), cpu, wall


def _vector_games(rows: list[dict[str, Any]]) -> list[EvalGame]:
    return [game_from_engine(g) for g in rows]


_rl_games = _vector_games


def trial_selection(plan: TrialPlan, hp: dict[str, Any], artifacts: dict[str, str], horizon: float
                    ) -> tuple[dict[str, Any] | None, list[EvalGame]]:
    """(chosen planner configuration or None, selection games) read back from a trial's files."""
    if plan.family == "vector":
        return None, _vector_games(json.loads(Path(artifacts["transfer"]).read_text())["train"]["best"])
    if plan.family == "rl":
        return None, _rl_games(json.loads(Path(artifacts["rl"]).read_text())["selection"]["games"])
    if plan.family == "acmcts":
        d = json.loads(Path(artifacts["select"]).read_text())
        return None, _vector_games(d["algos"][plan.engine_name]["games"])
    best: tuple | None = None
    for i, cfg in enumerate(hp["configs"]):
        d = json.loads(Path(artifacts[f"select_{i}"]).read_text())
        games = _vector_games(d["algos"][plan.engine_name]["games"])
        key = (metric_key(game_metrics(games, horizon)), i)
        if best is None or key < best[0]:
            best = (key, cfg, games)
    assert best is not None
    return best[1], best[2]


def _result(plan: TrialPlan, trial: int, hp: dict[str, Any], ledger: dict[str, Any], cpu: float, wall: float,
            artifacts: dict[str, str], horizon: float, eval_games: list[EvalGame] | None = None) -> TrialResult:
    best_hp, games = trial_selection(plan, hp, artifacts, horizon)
    return TrialResult(plan.algo, trial, hp, plan, game_metrics(games, horizon), games, ledger, cpu, wall,
                       eval_games=eval_games or [], artifacts=artifacts, best_hp=best_hp)


def planner_plan(plan: TrialPlan, hp: dict[str, Any]) -> TrialPlan:
    """The planner plan for one trial: its configurations times the training maps."""
    import dataclasses
    n = len(hp["configs"]) * plan.train_tasks
    return dataclasses.replace(plan, expected_select=n, budget_usable=n == plan.games_per_trial,
                               iterations=len(hp["configs"]))


def run_trial(engine: Engine, plan: TrialPlan, hp: dict[str, Any], trial: int,
              train: list[Task], evals: list[Task]) -> TrialResult:
    """Train (or tune) one hyperparameter setting on ``train`` with the planned budget."""
    tag = f"{plan.algo}_t{trial}"
    common = ["--reach", "fixed"]
    if plan.family == "vector":
        out = engine.work / f"{tag}.transfer.json"
        args = ["transfer", "--method", plan.engine_name, "--coords", "all", "--train", task_spec(train),
                "--budget", str(plan.native["budget_candidates"]), "--step", str(hp["step"]),
                "--rng", str(VECTOR_RNG), "--seconds", str(engine.horizon), "--threads", str(engine.threads),
                "--objective", SEARCH_OBJECTIVE,
                "--out", str(out), *common]
        ledger, cpu, wall = engine.run(args, tag, cap=plan.budgeted_games)
        check_ledger(ledger, plan, engine.horizon, eval_games=0)
        d = json.loads(out.read_text())
        vec = engine.work / f"{tag}.vec"
        vec.write_text(" ".join(f"{float(x):.10g}" for x in d["best_vector"]) + "\n")
        return _result(plan, trial, hp, ledger, cpu, wall, {"vector": str(vec), "transfer": str(out)}, engine.horizon)
    if plan.family == "rl":
        tasks = engine.work / f"{tag}.tasks.json"
        tasks.write_text(json.dumps({
            "train": [{"map": m, "seed": s, "civ": c} for m, s, c in train],
            "eval": [{"map": m, "seed": s, "civ": c} for m, s, c in evals],
        }))
        out = engine.work / f"{tag}.rl.json"
        args = ["rl_train", "--algo", plan.engine_name, "--tasks", str(tasks), "--test-key", "eval",
                "--select-key", "train", "--final-eval-only", "--episodes", str(plan.native["episodes"]),
                "--workers", str(engine.threads), "--horizon", str(engine.horizon),
                "--reward-mode", RL_REWARD_MODE, "--out", str(out)]
        if "lr" in hp:
            args += ["--lr", str(hp["lr"])]
        if "eps" in hp:
            args += ["--eps", str(hp["eps"])]
        if "gae_lambda" in hp:
            args += ["--gae-lambda", str(hp["gae_lambda"])]
        ledger, cpu, wall = engine.run(args, tag, cap=plan.budgeted_games)
        # rl_train cannot reload every checkpoint later, so each trial plays the evaluation
        # tasks once in the same run; those games never choose the trial.
        check_ledger(ledger, plan, engine.horizon, eval_games=len(evals))
        d = json.loads(out.read_text())
        final = d.get("evaluation") or d["evals"][-1]
        return _result(plan, trial, hp, ledger, cpu, wall, {"rl": str(out)}, engine.horizon,
                       eval_games=_rl_games(final["games"]))
    if plan.family == "acmcts":
        out = engine.work / f"{tag}.select.json"
        ac = engine.work / f"{tag}.actor.json"
        args = ["macroeval", "--method", plan.engine_name, "--train", task_spec(train), "--tasks", task_spec(train),
                "--seconds", str(engine.horizon), "--threads", str(engine.threads), "--out", str(out), *common,
                *_planner_args(plan, hp), "--episodes", str(plan.native["episodes"]), "--ac-out", str(ac)]
        ledger, cpu, wall = engine.run(args, tag, ledger_phase="select", cap=plan.budgeted_games)
        check_ledger(ledger, plan, engine.horizon, eval_games=0)
        return _result(plan, trial, hp, ledger, cpu, wall, {"select": str(out), "actor": str(ac)}, engine.horizon)
    if plan.family == "planner":
        tplan = planner_plan(plan, hp)
        ledgers, cpu, wall, artifacts = [], 0.0, 0.0, {}
        for i, cfg in enumerate(hp["configs"]):
            out = engine.work / f"{tag}_c{i}.select.json"
            args = ["macroeval", "--method", plan.engine_name, "--train", task_spec(train), "--tasks", task_spec(train),
                    "--seconds", str(engine.horizon), "--threads", str(engine.threads), "--out", str(out), *common,
                    *_planner_args(plan, cfg)]
            lg, c, w = engine.run(args, f"{tag}_c{i}", ledger_phase="select", cap=plan.train_tasks)
            ledgers.append(lg)
            cpu, wall = cpu + c, wall + w
            artifacts[f"select_{i}"] = str(out)
        ledger = merge_ledgers(*ledgers)
        (engine.work / f"{tag}.ledger.json").write_text(json.dumps(ledger))
        check_ledger(ledger, tplan, engine.horizon, eval_games=0)
        return _result(tplan, trial, hp, ledger, cpu, wall, artifacts, engine.horizon)
    raise BudgetError(f"unknown family {plan.family}")


def resume_trial(engine: Engine, plan: TrialPlan, row: dict[str, Any], evals: list[Task]) -> TrialResult:
    """Rebuild a finished trial from its trials.jsonl row and its saved files.

    The engine's ledger file is checked against the plan again, so a resumed trial is
    held to the same game count as a fresh one.
    """
    tag = f"{plan.algo}_t{row['trial']}"
    if plan.family == "planner":
        plan = planner_plan(plan, row["hp"])
    ledger = json.loads((engine.work / f"{tag}.ledger.json").read_text())
    check_ledger(ledger, plan, engine.horizon, eval_games=len(evals) if plan.family == "rl" else 0)
    artifacts = dict(row.get("artifacts") or {})
    for key, path in artifacts.items():
        if not Path(path).exists():
            moved = engine.work / Path(path).name  # the run folder was copied elsewhere
            if not moved.exists():
                raise BudgetError(f"cannot resume {tag}: {path} is missing")
            artifacts[key] = str(moved)
    eval_games: list[EvalGame] = []
    if plan.family == "rl":
        d = json.loads(Path(artifacts["rl"]).read_text())
        eval_games = _rl_games((d.get("evaluation") or d["evals"][-1])["games"])
    return _result(plan, int(row["trial"]), dict(row["hp"]), ledger, float(row["cpu_s"]), float(row["wall_s"]),
                   artifacts, engine.horizon, eval_games=eval_games)


def load_finished_trials(path: Path, games_per_trial: int) -> dict[tuple[int, str, int], dict[str, Any]]:
    """Rows of a trials.jsonl written with the same games per trial, keyed by (round, algo, trial)."""
    done: dict[tuple[int, str, int], dict[str, Any]] = {}
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("games_per_trial_budget") == games_per_trial:
            done[(int(r["round"]), r["algo"], int(r["trial"]))] = r
    return done


def _planner_args(plan: TrialPlan, hp: dict[str, Any]) -> list[str]:
    args = []
    if "sims" in hp:
        args += ["--sims", str(hp["sims"])]
    if "ac_lr" in hp:
        args += ["--ac-lr", str(hp["ac_lr"])]
    if "successor_samples" in hp:
        args += ["--successor-samples", str(hp["successor_samples"])]
    if "sample_depth" in hp:
        args += ["--sample-depth", str(hp["sample_depth"])]
    if "mcts_c" in hp:
        args += ["--mcts-c", str(hp["mcts_c"])]
    if "lookahead" in hp:
        args += ["--lookahead", str(hp["lookahead"])]
    if "depth" in hp:
        args += ["--depth", str(hp["depth"])]
    if "interval" in hp:
        args += ["--interval", str(hp["interval"])]
    return args


def evaluate_selected(engine: Engine, result: TrialResult, train: list[Task], evals: list[Task]) -> tuple[list[EvalGame], dict[str, Any], float]:
    """Play the chosen trial's policy once on each evaluation task (rl trials already did)."""
    plan = result.plan
    tag = f"{plan.algo}_t{result.trial}_eval"
    if plan.family == "rl":
        return result.eval_games, {"games": {"eval": 0}}, 0.0
    if plan.family == "vector":
        out = engine.work / f"{tag}.jsonl"
        args = ["evalvecs", "--vectors", result.artifacts["vector"], "--tasks", task_spec(evals),
                "--seconds", str(engine.horizon), "--threads", str(engine.threads), "--out", str(out), "--reach", "fixed"]
        ledger, cpu, _ = engine.run(args, tag, ledger_phase="eval")
        games = _vector_games([json.loads(line)["game"] for line in out.read_text().splitlines() if line.strip()])
    else:
        out = engine.work / f"{tag}.json"
        args = ["macroeval", "--method", plan.engine_name, "--train", task_spec(train), "--tasks", task_spec(evals),
                "--seconds", str(engine.horizon), "--threads", str(engine.threads), "--out", str(out), "--reach", "fixed"]
        args += _planner_args(plan, result.chosen_hp)
        if plan.family == "acmcts":
            args += ["--ac-in", result.artifacts["actor"]]
        ledger, cpu, _ = engine.run(args, tag, ledger_phase="eval")
        games = _vector_games(json.loads(out.read_text())["algos"][plan.engine_name]["games"])
    g = ledger["games"]
    if g["eval"] != len(evals) or g["train"] or g["select"] or g.get("other", 0) or ledger.get("refused", 0):
        raise BudgetError(f"{plan.algo}: evaluation ledger {g} != {len(evals)} eval games")
    return games, ledger, cpu


# --------------------------------------------------------------------------- tournament

def load_rounds(split_path: Path, n_train: int | None, n_eval: int | None) -> list[dict[str, list[Task]]]:
    d = json.loads(split_path.read_text())
    rounds = []
    for r in d["rounds"]:
        tr = [(m, int(s), c) for m, s, c in (r.get("train") or r.get("train_tasks"))]
        ev = [(m, int(s), c) for m, s, c in (r.get("eval") or r.get("eval_tasks"))]
        rounds.append({"train": tr[:n_train] if n_train else tr, "eval": ev[:n_eval] if n_eval else ev})
    return rounds


def run_tournament(engine: Engine, algos: list[str], rounds: list[dict[str, list[Task]]], trials: int,
                   games_per_trial: int | None, out_dir: Path, max_rounds: int | None = None,
                   log: Callable[[str], None] = print, min_iterations: int = DEFAULT_MIN_ITERATIONS,
                   resume: bool = False) -> dict[str, Any]:
    """Run the rounds. ``games_per_trial`` None means the smallest budget that meets the
    iteration floor, worked out for the algorithms of round 1 and kept for every round."""
    remaining = list(algos)
    if games_per_trial is None:
        games_per_trial = smallest_budget(algos, len(rounds[0]["train"]), min_iterations)
    summary: dict[str, Any] = {"version": "equal-budget-tournament-2", "horizon_s": engine.horizon,
                               "trials": trials, "games_per_trial": games_per_trial,
                               "min_iterations": min_iterations, "rounds": []}
    trials_path = out_dir / "trials.jsonl"
    finished = load_finished_trials(trials_path, games_per_trial) if resume else {}
    for ri, rd in enumerate(rounds[: max_rounds or len(rounds)], start=1):
        if len(remaining) < 2 and ri > 1:
            break
        train, evals = rd["train"], rd["eval"]
        plans = {a: plan_trial(a, games_per_trial, len(train)) for a in remaining}  # fails before any game
        check_iteration_floor(list(plans.values()), min_iterations)
        rows, evals_by_algo, chosen = [], {}, {}
        for a in remaining:
            results = []
            for ti, hp in enumerate(hyperparameters(a, trials, plans[a].native.get("configs_per_trial"))):
                old = finished.get((ri, a, ti))
                if old is not None and old.get("hp") == hp:
                    res = resume_trial(engine, plans[a], old, evals)
                    results.append(res)
                    rows.append({"round": ri, **res.row()})
                    log(f"round {ri} {a} trial {ti} {hp}: resumed from {trials_path.name}")
                    continue
                res = run_trial(engine, plans[a], hp, ti, train, evals)
                results.append(res)
                row = {"round": ri, **res.row()}
                rows.append(row)
                with trials_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                sel = res.selection
                log(f"round {ri} {a} trial {ti} {res.chosen_hp}: budgeted games {row['budgeted_games_played']} "
                    f"(train {row['train_games']}, select {row['select_games']}), training-map Wonders "
                    f"{sel['wonders']}/{sel['n']}, censored median {sel['censored_median_s']} s, cpu {res.cpu_s:.1f} s")
            pick = select_trial([(r.trial, r.selection) for r in results])
            games, ev_ledger, ev_cpu = evaluate_selected(engine, results[pick], train, evals)
            chosen[a] = {"trial": pick, "hp": results[pick].chosen_hp, "eval_cpu_s": round(ev_cpu, 2),
                         "eval_ledger_games": ev_ledger["games"]}
            evals_by_algo[a] = summarize_eval(games, engine.horizon)
        ranking = rank_algorithms(evals_by_algo)
        keep = survivors(ranking)
        summary["rounds"].append({
            "round": ri, "n_in": len(remaining), "n_out": len(keep),
            "train_tasks": [list(t) for t in train], "eval_tasks": [list(t) for t in evals],
            "budget": equal_budget_check(rows, trials, games_per_trial, min_iterations),
            "chosen_trial": chosen,
            "ranking": [{"algo": a, **{k: v for k, v in evals_by_algo[a].items() if k != "per_game"}} for a in ranking],
            "eval_games": {a: evals_by_algo[a]["per_game"] for a in ranking},
            "survivors": keep,
        })
        remaining = keep
    summary["winner"] = remaining[0] if len(remaining) == 1 else None
    return summary


def engine_env(cache_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    if "AOE_REAL_MAP_CACHE" not in env:
        cache = cache_dir / "named_map_cache_real.json"
        if not cache.exists():
            with gzip.open(MAP_CACHE_GZ, "rb") as src, cache.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        env["AOE_REAL_MAP_CACHE"] = str(cache)
    return env


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engine", type=Path, required=True, help="aoe2sim built from this branch")
    ap.add_argument("--split", type=Path, required=True, help="JSON with rounds[].train/eval lists of [map, seed, civ]")
    ap.add_argument("--algos", required=True, help="comma-separated tournament names")
    ap.add_argument("--trials", type=int, default=None,
                    help="hyperparameter trials per algorithm (default: every setting of the grid)")
    ap.add_argument("--allow-partial-grid", action="store_true",
                    help="allow fewer trials than hyperparameter settings (tests only)")
    ap.add_argument("--min-iterations", type=int, default=DEFAULT_MIN_ITERATIONS,
                    help="floor on generations or passes over the training maps per trial (default 3)")
    ap.add_argument("--games-per-trial", type=int, default=None,
                    help="games per trial (default: the smallest valid budget that meets the floor)")
    ap.add_argument("--rounds", type=int, default=None, help="stop after this many rounds")
    ap.add_argument("--train-tasks", type=int, default=None, help="use the first N training tasks of each round")
    ap.add_argument("--eval-tasks", type=int, default=None, help="use the first N evaluation tasks of each round")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=FULL_HORIZON_S)
    ap.add_argument("--allow-short-horizon-for-testing", action="store_true")
    ap.add_argument("--plan-only", action="store_true", help="print the per-trial game plan and exit")
    ap.add_argument("--resume", action="store_true",
                    help="reuse finished trials from OUT_DIR/trials.jsonl (same games per trial) after a stop")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.horizon != FULL_HORIZON_S and not args.allow_short_horizon_for_testing:
        ap.error(f"games must be full length ({FULL_HORIZON_S} s); shorter horizons are for tests only")
    algos = [a.strip() for a in args.algos.split(",") if a.strip()]
    rounds = load_rounds(args.split, args.train_tasks, args.eval_tasks)
    n_train = len(rounds[0]["train"])
    try:
        for a in algos:
            if a not in ALGORITHMS:
                plan_trial(a, 1, n_train)  # raises with the reason it is not covered
        if args.min_iterations < 1:
            raise BudgetError("--min-iterations must be at least 1")
        full = full_grid_trials(algos)
        if args.trials is None:
            args.trials = full
        elif args.trials < full and not args.allow_partial_grid:
            raise BudgetError(f"{args.trials} trials leaves hyperparameter settings untried (the grid has "
                              f"{full}); use --trials {full} or --allow-partial-grid")
        if args.games_per_trial is None:
            args.games_per_trial = smallest_budget(algos, n_train, args.min_iterations)
        plans = [plan_trial(a, args.games_per_trial, n_train) for a in algos]
        check_iteration_floor(plans, args.min_iterations)
        for p in plans:
            hyperparameters(p.algo, args.trials, p.native.get("configs_per_trial"))
    except BudgetError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.plan_only:
        print(json.dumps({"trials": args.trials, "games_per_trial": args.games_per_trial,
                          "min_iterations": args.min_iterations, "train_tasks": n_train,
                          "budget_games_per_algorithm": args.trials * args.games_per_trial}))
        for p in plans:
            print(json.dumps({"algo": p.algo, "family": p.family, "engine": p.engine_name, "native": p.native,
                              "train_games": p.expected_train, "select_games": p.expected_select,
                              "iterations": p.iterations, "budget_usable": p.budget_usable}))
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    work = args.out_dir / "work"
    work.mkdir(exist_ok=True)
    engine = Engine(args.engine.resolve(), work, args.threads, args.horizon, engine_env(work))
    summary = run_tournament(engine, algos, rounds, args.trials, args.games_per_trial, args.out_dir, args.rounds,
                             min_iterations=args.min_iterations, resume=args.resume)
    summary["engine"] = str(args.engine)
    summary["engine_sha256"] = hashlib.sha256(args.engine.read_bytes()).hexdigest()
    summary["map_cache"] = engine.env["AOE_REAL_MAP_CACHE"]
    summary["full_length_games"] = args.horizon == FULL_HORIZON_S
    summary["split"] = str(args.split)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"winner": summary["winner"],
                      "budget": [r["budget"] for r in summary["rounds"]]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
