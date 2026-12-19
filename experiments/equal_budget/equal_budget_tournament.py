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
  each played on all T tasks: G = T * (1 + 8k), k generations. The trial's score is
  the mean fitness of the best vector on the T tasks, measured during the search.
* Reinforcement and imitation learning (``rl_train``): G - T training episodes, then
  the greedy final policy on the T tasks (``--select-key``) for the trial's score.
* Actor-critic MCTS (``macroeval --method acmcts``): G - T actor training episodes,
  then the planner on the T tasks for the trial's score.
* Planners without training (``macroeval`` mcts, sampled_successors): one game per
  training task, T in all. These planners are deterministic for a given task, so
  more games on the same tasks would repeat the same games. The summary reports this
  as "budget not usable" instead of hiding it.

Fitness of one game with horizon H (src/main.cpp): 1 + (H - t)/H when the Wonder
finishes at t, otherwise 0.999 * (age progress)/4. The trial with the highest mean
training fitness is kept (ties: the lower trial index). Evaluation games never
choose a trial.

Ranking (as in the committed tournament summaries): Wonders finished within the
horizon on the evaluation games, more is better, then the median Wonder time with
unfinished games counted at the horizon, then the mean evaluation fitness (progress
toward the Wonder, which separates algorithms that finish none), then the algorithm
name. The top half,
rounded up, advance.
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
    "plan_mcts": [{"sims": 4}, {"sims": 8}, {"sims": 2}, {"sims": 16}],
    "plan_sampled_successors": [{"successor_samples": 1, "sample_depth": 2}, {"successor_samples": 2, "sample_depth": 1},
                                {"successor_samples": 1, "sample_depth": 1}, {"successor_samples": 3, "sample_depth": 1}],
}

VECTOR_RNG = 7100  # same search seed in every trial, so trials differ only in hyperparameters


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
        return TrialPlan(algo, family, engine, g, t, {}, 0, t, False)
    raise BudgetError(f"unknown family {family}")


def valid_budgets(n_train: int, limit: int = 8) -> list[int]:
    """Games per trial that every family can spend exactly: T * (1 + 8k)."""
    return [n_train * (1 + CANDIDATES_PER_GENERATION * k) for k in range(1, limit + 1)]


DEFAULT_MIN_ITERATIONS = 3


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
        if all(p.iterations >= min_iterations for p in plans if p.budget_usable):
            return g
    raise BudgetError(f"no budget up to {limit} games meets the floor of {min_iterations} iterations")


def check_iteration_floor(plans: list[TrialPlan], min_iterations: int) -> None:
    short = [f"{p.algo} ({p.iterations})" for p in plans if p.budget_usable and p.iterations < min_iterations]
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
    if len(set(sizes.values())) > 1:
        raise BudgetError("hyperparameter grids differ in length "
                          f"({', '.join(f'{a} {n}' for a, n in sorted(sizes.items()))}); give every "
                          "algorithm the same number of settings so equal trials try them all")
    return max(sizes.values())


def hyperparameters(algo: str, trials: int) -> list[dict[str, Any]]:
    grid = HP_GRIDS[algo]
    if trials > len(grid):
        raise BudgetError(f"{algo} has {len(grid)} hyperparameter settings; {trials} trials requested")
    return [dict(h) for h in grid[:trials]]


def task_spec(tasks: list[Task]) -> str:
    return ",".join(f"{m}@{s}:{c}" for m, s, c in tasks)


# --------------------------------------------------------------------------- results

@dataclass
class EvalGame:
    map: str
    seed: int
    civ: str
    wonder_s: float | None
    fitness: float
    age: Any
    failed: bool


@dataclass
class TrialResult:
    algo: str
    trial: int
    hp: dict[str, Any]
    plan: TrialPlan
    selection_fitness: float
    selection_games: int
    ledger: dict[str, Any]
    cpu_s: float
    wall_s: float
    eval_games: list[EvalGame] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)

    def row(self) -> dict[str, Any]:
        lg = self.ledger["games"]
        return {
            "algo": self.algo, "trial": self.trial, "hp": self.hp,
            "family": self.plan.family, "engine_name": self.plan.engine_name,
            "games_per_trial_budget": self.plan.games_per_trial,
            "train_games": lg["train"], "select_games": lg["select"],
            "budgeted_games_played": lg["train"] + lg["select"],
            "eval_games": lg["eval"], "replay_games": lg["replay"],
            "budget_usable": self.plan.budget_usable,
            "iterations": self.plan.iterations,
            "horizon_s": self.ledger["horizon_s"],
            "selection_fitness_mean": self.selection_fitness,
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


def select_trial(scores: list[tuple[int, float]]) -> int:
    """Index of the trial with the highest training-map fitness; ties go to the lower index.

    Takes only (trial index, selection fitness) so evaluation results cannot leak in.
    """
    if not scores:
        raise ValueError("no trials")
    return min(scores, key=lambda s: (-s[1], s[0]))[0]


def summarize_eval(games: list[EvalGame], horizon: float) -> dict[str, Any]:
    finished = [g.wonder_s for g in games if not g.failed and g.wonder_s is not None and g.wonder_s <= horizon]
    censored = [g.wonder_s if (not g.failed and g.wonder_s is not None and g.wonder_s <= horizon) else horizon
                for g in games]
    return {
        "n": len(games),
        "failed": sum(g.failed for g in games),
        "wonders": len(finished),
        "wonder_rate": round(len(finished) / len(games), 4) if games else None,
        "wonder_median_s": round(statistics.median(finished), 1) if finished else None,
        "censored_median_s": round(statistics.median(censored), 1) if censored else None,
        "fitness_mean": round(sum(g.fitness for g in games if not g.failed) / len(games), 4) if games else None,
        "per_game": [g.__dict__ for g in games],
    }


def rank_algorithms(summaries: dict[str, dict[str, Any]]) -> list[str]:
    def key(a: str):
        s = summaries[a]
        med = s["censored_median_s"] if s["censored_median_s"] is not None else math.inf
        return (-s["wonders"], med, -(s["fitness_mean"] or 0.0), a)
    return sorted(summaries, key=key)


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
                                       "iterations_min": None})
        p["trials"] += 1
        if r.get("hp") not in p["settings"]:
            p["settings"].append(r.get("hp"))
        if r["budget_usable"] and "iterations" in r:
            it = r["iterations"]
            p["iterations_min"] = it if p["iterations_min"] is None else min(p["iterations_min"], it)
        p["budgeted_games"] += r["budgeted_games_played"]
        for k in ("train_games", "select_games", "eval_games", "replay_games"):
            p[k] += r[k]
        p["cpu_s"] = round(p["cpu_s"] + r["cpu_s"], 2)
    budget = trials * games_per_trial
    trainable = {a: p for a, p in per.items() if p["budget_usable"]}
    explored = {a: len(p["settings"]) >= len(HP_GRIDS.get(a, [])) for a, p in per.items()}
    floor_met = None
    if min_iterations is not None:
        floor_met = all(p["iterations_min"] is not None and p["iterations_min"] >= min_iterations
                        for p in trainable.values())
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
    return [EvalGame(g["map"], int(g["seed"]), g["civ"], g.get("wonder"), float(g["fitness"]),
                     g.get("age"), g.get("status") != "played") for g in rows]


def _rl_games(rows: list[dict[str, Any]]) -> list[EvalGame]:
    return [EvalGame(g["map"], int(g["seed"]), g["civ"], g.get("wonder"), float(g["fitness"]),
                     g.get("age"), bool(g.get("failed", False))) for g in rows]


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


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
                "--out", str(out), *common]
        ledger, cpu, wall = engine.run(args, tag, cap=plan.budgeted_games)
        check_ledger(ledger, plan, engine.horizon, eval_games=0)
        d = json.loads(out.read_text())
        best = d["train"]["best"]
        vec = engine.work / f"{tag}.vec"
        vec.write_text(" ".join(f"{float(x):.10g}" for x in d["best_vector"]) + "\n")
        return TrialResult(plan.algo, trial, hp, plan, _mean([g["fitness"] for g in best]), len(best),
                           ledger, cpu, wall, artifacts={"vector": str(vec), "transfer": str(out)})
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
                "--reward-mode", "combined", "--out", str(out)]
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
        sel = d["selection"]
        final = d.get("evaluation") or d["evals"][-1]
        return TrialResult(plan.algo, trial, hp, plan, float(sel["fitness"]), len(sel["games"]), ledger, cpu, wall,
                           eval_games=_rl_games(final["games"]), artifacts={"rl": str(out)})
    if plan.family in ("acmcts", "planner"):
        out = engine.work / f"{tag}.select.json"
        args = ["macroeval", "--method", plan.engine_name, "--train", task_spec(train), "--tasks", task_spec(train),
                "--seconds", str(engine.horizon), "--threads", str(engine.threads), "--out", str(out), *common]
        args += _planner_args(plan, hp)
        artifacts = {"select": str(out)}
        if plan.family == "acmcts":
            ac = engine.work / f"{tag}.actor.json"
            args += ["--episodes", str(plan.native["episodes"]), "--ac-out", str(ac)]
            artifacts["actor"] = str(ac)
        ledger, cpu, wall = engine.run(args, tag, ledger_phase="select", cap=plan.budgeted_games)
        check_ledger(ledger, plan, engine.horizon, eval_games=0)
        games = json.loads(out.read_text())["algos"][plan.engine_name]["games"]
        return TrialResult(plan.algo, trial, hp, plan, _mean([g["fitness"] for g in games]), len(games),
                           ledger, cpu, wall, artifacts=artifacts)
    raise BudgetError(f"unknown family {plan.family}")


def resume_trial(engine: Engine, plan: TrialPlan, row: dict[str, Any], evals: list[Task]) -> TrialResult:
    """Rebuild a finished trial from its trials.jsonl row and its saved files.

    The engine's ledger file is checked against the plan again, so a resumed trial is
    held to the same game count as a fresh one.
    """
    tag = f"{plan.algo}_t{row['trial']}"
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
    return TrialResult(plan.algo, int(row["trial"]), dict(row["hp"]), plan, float(row["selection_fitness_mean"]),
                       int(row["select_games"]) if plan.family != "vector" else 0, ledger,
                       float(row["cpu_s"]), float(row["wall_s"]), eval_games=eval_games, artifacts=artifacts)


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
        args += _planner_args(plan, result.hp)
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
            for ti, hp in enumerate(hyperparameters(a, trials)):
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
                log(f"round {ri} {a} trial {ti} {hp}: budgeted games {row['budgeted_games_played']} "
                    f"(train {row['train_games']}, select {row['select_games']}), "
                    f"selection fitness {res.selection_fitness:.4f}, cpu {res.cpu_s:.1f} s")
            pick = select_trial([(r.trial, r.selection_fitness) for r in results])
            games, ev_ledger, ev_cpu = evaluate_selected(engine, results[pick], train, evals)
            chosen[a] = {"trial": pick, "hp": results[pick].hp, "eval_cpu_s": round(ev_cpu, 2),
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
        for a in algos:
            hyperparameters(a, args.trials)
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
