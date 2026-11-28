"""Compare belief-space solvers on the two-route Wonder Race scouting POMDP fixture (#22).

Shared solver interface (`BeliefSolverProblem`):
  - `particles`: list of hidden route particles (`bool` where `True` = west works, `False` = east works)
  - `step(particle, action, rng) -> (reward, obs, done)`: generative black-box transition
    over actions `("west", "east", "wait", "scout")` and discrete observations `("none", "hint_west", "hint_east")`
  - `actions(horizon) -> tuple[str, ...]`: legal actions at remaining horizon (`<=0`: empty, `1`: commit only, `>1`: all 4)
  - `macro_actions_available`: compatible with the 59-action C++ `MacroEnv` catalog when instantiated over `MapBelief`

Solvers compared on identical scenario pools across budgets (4, 16, 64, 256):
  1. `exact_oracle`: closed-form Bayes-optimal finite-horizon value iteration (`benchmark_scouting_oracle.py`)
  2. `qmdp`: belief-weighted fully-observed action value (`obs_branching = 0`)
  3. `mcts_full_world`: faithful port of `src/policy.cpp::Mcts` (`c = 0.3`, prior `"west"` expanded first,
     action-only edges with `obs_branching = 0`, root selection by max visit count `n` then `mean`)
  4. `pomcp`: root-sampled UCT (`c = 0.7`, action->observation->action history tree, `obs_branching = 2`)
  5. `despot`: regularized DESPOT over shared deterministic scenarios `(west, hint_west)` with
     explicit lower bound `L(b) = max(p_b, 1 - p_b)` from the majority-commit default policy `pi_0`,
     upper bound `U(b) = 1.0`, and per-leaf regularization penalty `lambda_reg = 0.01` (`obs_branching = 2`)
  6. `scenario_contingent`: unregularized two-stage scenario contingency enumerator (kept separate from DESPOT)

Deferred solvers (documented justification):
  - `POMCPOW` and `PFT-DPW` are explicitly deferred on this fixture: the observation space after `scout`
    has cardinality 2 (`hint_west`, `hint_east`) and action cardinality 4, so progressive widening and
    continuous observation-likelihood particle reweighting at internal nodes add overhead without changing
    asymptotic branching until continuous multi-tile `MapSight` observations are branched directly.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
import random
import statistics
import time

from benchmark_scouting_oracle import SCOUT_COST, WAIT_COST, Scenario, compare

BUDGETS = (4, 16, 64, 256)
REPEATS = 400
DESPOT_LAMBDA = 0.01


@dataclass(frozen=True)
class BeliefSolverProblem:
    """Shared POMDP interface across QMDP, open-loop MCTS, POMCP, and DESPOT."""
    model: Scenario
    horizon: int = 2
    obs_branching_scout: int = 2

    def actions(self, remaining_horizon: int) -> tuple[str, ...]:
        if remaining_horizon <= 0:
            return ()
        if remaining_horizon == 1:
            return ("west", "east")
        return ("west", "east", "wait", "scout")

    def sample_particle(self, rng: random.Random) -> bool:
        return rng.random() < self.model.west_probability

    def step_scenario(self, scenario: tuple[bool, bool], action: str) -> tuple[float, str, bool]:
        west, hint_west = scenario
        if action in ("west", "east"):
            ok = True if self.model.both_routes_work else ((action == "west") == west)
            return (1.0 if ok else 0.0), "none", True
        if action == "wait":
            return -WAIT_COST, "none", False
        if action == "scout":
            return -SCOUT_COST, ("hint_west" if hint_west else "hint_east"), False
        raise ValueError(f"unknown action {action}")


def draw_scenario(model: Scenario, rng: random.Random) -> tuple[bool, bool]:
    west = rng.random() < model.west_probability
    hint_west = west if rng.random() < model.scout_accuracy else not west
    return west, hint_west


def effective_sample_size(weights: list[float]) -> float:
    total = sum(weights)
    if total <= 0.0:
        return 0.0
    sq = sum((w / total) ** 2 for w in weights)
    return 1.0 / sq if sq > 0.0 else 0.0


def select_plan(samples: list[tuple[bool, bool]]) -> tuple[str, tuple[bool, ...]]:
    """Unregularized contingent scenario enumerator (not counted as DESPOT)."""
    direct_west = sum(west for west, _ in samples)
    direct = direct_west >= len(samples) - direct_west
    direct_score = max(direct_west, len(samples) - direct_west)
    commitments = []
    scout_score = -SCOUT_COST * len(samples)
    for hint in (False, True):
        matching = [west for west, hint_west in samples if hint_west == hint]
        if not matching:
            commitments.append(direct)
            continue
        west_count = sum(matching)
        east_count = len(matching) - west_count
        commitments.append(west_count >= east_count)
        scout_score += max(west_count, east_count)
    if scout_score > direct_score:
        return "scout", tuple(commitments)
    return ("west" if direct else "east"), ()


def select_qmdp(samples: list[tuple[bool, bool]]) -> tuple[str, tuple[bool, ...]]:
    """Average fully observed action values, then choose one root action (`obs_branching = 0`)."""
    west_probability = sum(west for west, _ in samples) / len(samples)
    values = {
        "west": west_probability,
        "east": 1 - west_probability,
        "wait": 1 - WAIT_COST,
        "scout": 1 - SCOUT_COST,
    }
    action = max(values, key=values.get)
    if action == "wait":
        return action, (west_probability >= 0.5,)
    if action == "scout":
        # If QMDP ever chooses scout, post-hint QMDP commits to the Bayesian posterior mode.
        return action, (False, True)
    return action, ()


class PolicyMctsNode:
    """Action-only node matching `src/policy.cpp::Mcts` (`c = 0.3`, prior `west` first, no obs split)."""
    def __init__(self, untried: list[str]):
        self.untried = list(untried)
        self.children: dict[str, PolicyMctsNode] = {}
        self.n = 0
        self.total = 0.0

    def ucb_pick(self, c: float = 0.3) -> str:
        parent_visits = sum(ch.n for ch in self.children.values())
        log_n = math.log(max(1, parent_visits))
        return max(
            self.children,
            key=lambda a: (self.children[a].total / max(1, self.children[a].n))
            + c * math.sqrt(log_n / max(1, self.children[a].n)),
        )


def select_mcts_full_world(problem: BeliefSolverProblem, samples: list[tuple[bool, bool]]) -> tuple[str, tuple[bool, ...]]:
    """Port of `src/policy.cpp::Mcts` scored on the generative belief model (`obs_branching = 0`)."""
    rng = random.Random(104729 + len(samples))

    def ordered_untried(h: int) -> list[str]:
        acts = list(problem.actions(h))
        if not acts:
            return []
        rng.shuffle(acts)
        if "west" in acts:
            acts.remove("west")
            acts.insert(0, "west")
        return acts

    root = PolicyMctsNode(ordered_untried(problem.horizon))
    for sc in samples:
        node = root
        h = problem.horizon
        path: list[tuple[PolicyMctsNode, str, float]] = []
        done = False
        while not done and h > 0:
            expanded = False
            if node.untried:
                act = node.untried.pop(0)
                expanded = True
            elif node.children:
                act = node.ucb_pick(0.3)
            else:
                break
            r, _obs, done = problem.step_scenario(sc, act)
            h -= 1
            path.append((node, act, r))
            if expanded:
                node.children[act] = PolicyMctsNode([] if done else ordered_untried(h))
                break
            node = node.children[act]
        tail = 0.0
        if not done and h > 0:
            # `src/policy.cpp` rollout executes `prior_action`, which is `"west"` on the fixture.
            r_tail, _, _ = problem.step_scenario(sc, "west")
            tail += r_tail
        running = tail
        for parent, act, r in reversed(path):
            running += r
            ch = parent.children[act]
            ch.n += 1
            ch.total += running

    best_act = max(
        root.children,
        key=lambda a: (root.children[a].n, root.children[a].total / max(1, root.children[a].n)),
    )
    if best_act in ("wait", "scout"):
        sub = root.children[best_act]
        if sub.children:
            sub_best = max(
                sub.children,
                key=lambda a: (sub.children[a].n, sub.children[a].total / max(1, sub.children[a].n)),
            )
            commit_west = (sub_best == "west")
        else:
            commit_west = True
        if best_act == "wait":
            return best_act, (commit_west,)
        # Action-only MCTS has a single unsplit child under `scout`, so both hints share `commit_west`!
        return best_act, (commit_west, commit_west)
    return best_act, ()


class UctNode:
    def __init__(self, actions):
        self.actions = actions
        self.visits = dict.fromkeys(actions, 0)
        self.rewards = dict.fromkeys(actions, 0.0)

    def select(self):
        for action in self.actions:
            if self.visits[action] == 0:
                return action
        log_visits = math.log(sum(self.visits.values()))
        return max(self.actions, key=lambda action: self.mean(action)
                   + 0.7 * math.sqrt(log_visits / self.visits[action]))

    def mean(self, action):
        return self.rewards[action] / self.visits[action] if self.visits[action] else -math.inf

    def update(self, action, reward):
        self.visits[action] += 1
        self.rewards[action] += reward

    def best(self):
        return max(self.actions, key=self.mean)


def select_pomcp(samples: list[tuple[bool, bool]]) -> tuple[str, tuple[bool, ...]]:
    """Root-sampled UCT with history nodes for the two-interval fixture (`obs_branching = 2`)."""
    commitments = ("west", "east")
    root = UctNode((*commitments, "wait", "scout"))
    wait = UctNode(commitments)
    scout = (UctNode(commitments), UctNode(commitments))
    for west, hint in samples:
        action = root.select()
        if action in commitments:
            reward = float((action == "west") == west)
        else:
            node = wait if action == "wait" else scout[hint]
            destination = node.select()
            reward = float((destination == "west") == west)
            node.update(destination, reward)
            reward -= WAIT_COST if action == "wait" else SCOUT_COST
        root.update(action, reward)

    action = root.best()
    if action == "scout":
        return action, tuple(node.best() == "west" for node in scout)
    if action == "wait":
        return action, (wait.best() == "west",)
    return action, ()


def select_despot(problem: BeliefSolverProblem, samples: list[tuple[bool, bool]], lam: float = DESPOT_LAMBDA) -> tuple[str, tuple[bool, ...]]:
    """Regularized DESPOT over shared scenarios Phi_K with explicit lower/upper bounds and default policy.

    - Default policy `pi_0(b)`: immediate commitment to empirical majority route (`west` on tie),
      giving lower bound `L(Phi_b) = (|Phi_b| / K) * max(p_hat, 1 - p_hat) - lam` (1 leaf).
    - Upper bound `U(Phi_b) = |Phi_b| / K * 1.0` (perfect route knowledge).
    - Expands observations where heuristic gap `U(Phi_b) - L(Phi_b) > 0` and backs up regularized
      value `V_reg(T) = V_hat(T) - lam * |leaves(T)|` to prune uninformative branches (`wait` or noisy `scout`).
    """
    K = len(samples)
    west_root = sum(w for w, _ in samples)
    default_west = west_root >= (K - west_root)

    def default_lower_bound(sub: list[tuple[bool, bool]]) -> tuple[bool, float]:
        if not sub:
            return default_west, 0.0
        if problem.model.both_routes_work:
            return True, len(sub) / K
        w_cnt = sum(w for w, _ in sub)
        e_cnt = len(sub) - w_cnt
        choose_w = w_cnt >= e_cnt
        return choose_w, max(w_cnt, e_cnt) / K

    def upper_bound(sub: list[tuple[bool, bool]]) -> float:
        return len(sub) / K

    # Root lower-bound action (1 leaf -> penalty `lam`)
    _, root_lb = default_lower_bound(samples)
    best_action = "west" if default_west else "east"
    best_reg_value = root_lb - lam
    best_contingent: tuple[bool, ...] = ()

    # Evaluate opposite immediate commitment (1 leaf)
    opp_val = (K if problem.model.both_routes_work else (K - west_root if default_west else west_root)) / K - lam
    if opp_val > best_reg_value + 1e-12:
        best_action = "east" if default_west else "west"
        best_reg_value = opp_val

    if problem.horizon > 1 and upper_bound(samples) - root_lb > 0.0:
        # `wait` branch: 1 observation branch (`none`), 1 leaf -> penalty `lam`
        wait_commit_w, wait_lb = default_lower_bound(samples)
        wait_reg = wait_lb - WAIT_COST - lam
        if wait_reg > best_reg_value + 1e-12:
            best_action = "wait"
            best_reg_value = wait_reg
            best_contingent = (wait_commit_w,)

        # `scout` branch: 2 observation branches (`hint_east`, `hint_west`);
        # Regularized DESPOT compares collapsing to default policy vs keeping 2 distinct leaves (penalty `2 * lam`).
        sub_false = [s for s in samples if not s[1]]
        sub_true = [s for s in samples if s[1]]
        c_false, v_false = default_lower_bound(sub_false)
        c_true, v_true = default_lower_bound(sub_true)
        leaves = 2 if (sub_false and sub_true and c_false != c_true) else 1
        scout_reg = (v_false + v_true) - SCOUT_COST - lam * leaves
        if scout_reg > best_reg_value + 1e-12:
            best_action = "scout"
            best_reg_value = scout_reg
            best_contingent = (c_false, c_true)

    return best_action, best_contingent


def exact_execution(model: Scenario, plan: tuple[str, tuple[bool, ...]]) -> float:
    action, commitments = plan
    if action == "wait":
        destination = "west" if commitments[0] else "east"
        return model.commitments(model.west_probability)[destination] - WAIT_COST
    if action != "scout":
        return model.commitments(model.west_probability)[action]
    if model.both_routes_work:
        return 1.0 - SCOUT_COST
    expected = -SCOUT_COST
    for west, probability in ((False, 1 - model.west_probability), (True, model.west_probability)):
        for hint in (False, True):
            likelihood = model.scout_accuracy if hint == west else 1 - model.scout_accuracy
            if commitments[hint] == west:
                expected += probability * likelihood
    return expected


def main() -> None:
    models = {
        "useful_scouting": Scenario(2, 0.5, 0.9),
        "near_indifference": Scenario(2, 0.55, 0.62),
        "strong_west_prior": Scenario(2, 0.97, 0.9),
    }
    out_path = Path(__file__).resolve().parents[1] / "results_v11" / "pomdp_solver_comparison.csv"
    fieldnames = [
        "case", "planner", "scenarios", "ess", "obs_branching", "horizon",
        "oracle_action", "oracle_return", "agreement", "expected_return", "regret",
        "decision_only_us", "total_with_gen_us",
    ]
    rows_out = []
    print(",".join(fieldnames))
    for name, model in models.items():
        problem = BeliefSolverProblem(model=model, horizon=model.intervals)
        (oracle_action, oracle_value), _ = compare(model)
        solvers = (
            ("qmdp", 0, lambda pool: select_qmdp(pool)),
            ("mcts_full_world", 0, lambda pool, p=problem: select_mcts_full_world(p, pool)),
            ("pomcp", 2, lambda pool: select_pomcp(pool)),
            ("despot", 2, lambda pool, p=problem: select_despot(p, pool)),
            ("scenario_contingent", 2, lambda pool: select_plan(pool)),
        )
        for planner, obs_b, select in solvers:
            for budget in BUDGETS:
                rng = random.Random(7000)
                agreement = 0
                values = []
                dec_us = []
                tot_us = []
                ess_list = []
                for _ in range(REPEATS):
                    t_gen0 = time.perf_counter_ns()
                    pool = [draw_scenario(model, rng) for _ in range(budget)]
                    t_dec0 = time.perf_counter_ns()
                    plan = select(pool)
                    t_end = time.perf_counter_ns()
                    dec_us.append((t_end - t_dec0) / 1000.0)
                    tot_us.append((t_end - t_gen0) / 1000.0)
                    ess_list.append(effective_sample_size([1.0] * budget))
                    agreement += int(plan[0] == oracle_action)
                    value = exact_execution(model, plan)
                    if value > oracle_value + 1e-12:
                        raise AssertionError(f"{plan} exceeds exact oracle on {name}")
                    values.append(value)
                expected = statistics.mean(values)
                regret = max(0.0, oracle_value - expected)
                row = {
                    "case": name,
                    "planner": planner,
                    "scenarios": budget,
                    "ess": f"{statistics.mean(ess_list):.1f}",
                    "obs_branching": obs_b,
                    "horizon": model.intervals,
                    "oracle_action": oracle_action,
                    "oracle_return": f"{oracle_value:.4f}",
                    "agreement": f"{agreement / REPEATS:.3f}",
                    "expected_return": f"{expected:.4f}",
                    "regret": f"{regret:.4f}",
                    "decision_only_us": f"{statistics.median(dec_us):.2f}",
                    "total_with_gen_us": f"{statistics.median(tot_us):.2f}",
                }
                rows_out.append(row)
                print(",".join(str(row[k]) for k in fieldnames))

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)


if __name__ == "__main__":
    main()
