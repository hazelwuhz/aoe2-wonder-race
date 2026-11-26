"""Compare sampled scenario planning with the exact two-interval scouting oracle.

The timer measures policy selection with the scenario bank already available.
It excludes scenario generation and exact post-selection utility evaluation.
"""

import math
import random
import statistics
import time

from benchmark_scouting_oracle import SCOUT_COST, WAIT_COST, Scenario, compare
BUDGETS = (4, 16, 64, 256)
REPEATS = 400


def draw_scenario(model, rng):
    west = rng.random() < model.west_probability
    hint_west = west if rng.random() < model.scout_accuracy else not west
    return west, hint_west


def select_plan(samples):
    """Choose direct commitment or scouting with one commitment per hint."""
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


def select_qmdp(samples):
    """Average fully observed action values, then choose one root action."""
    west_probability = sum(west for west, _ in samples) / len(samples)
    values = {"west": west_probability, "east": 1 - west_probability,
              "wait": 1 - WAIT_COST, "scout": 1 - SCOUT_COST}
    action = max(values, key=values.get)
    if action == "wait":
        # No observation arrives. The same sampled belief selects the next commitment.
        return action, (west_probability >= 0.5,)
    return action, ()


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


def select_pomcp(samples):
    """Root-sampled UCT with history nodes for the two-interval fixture."""
    commitments = ("west", "east")
    root = UctNode((*commitments, "wait", "scout"))
    wait = UctNode(commitments)
    scout = (UctNode(commitments), UctNode(commitments))
    for west, hint in samples:
        # Both choices use visit statistics only. Hidden state supplies reward.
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


def exact_execution(model, plan):
    action, commitments = plan
    if action == "wait":
        destination = "west" if commitments[0] else "east"
        return model.commitments(model.west_probability)[destination] - WAIT_COST
    if action != "scout":
        return model.commitments(model.west_probability)[action]
    expected = -SCOUT_COST
    for west, probability in ((False, 1 - model.west_probability), (True, model.west_probability)):
        for hint in (False, True):
            likelihood = model.scout_accuracy if hint == west else 1 - model.scout_accuracy
            if commitments[hint] == west:
                expected += probability * likelihood
    return expected


def main():
    models = {
        "useful_scouting": Scenario(2, 0.5, 0.9),
        "near_indifference": Scenario(2, 0.55, 0.62),
        "strong_west_prior": Scenario(2, 0.97, 0.9),
    }
    print("case,planner,scenarios,oracle_action,agreement,expected_return,regret,decision_us")
    for name, model in models.items():
        (oracle_action, oracle_value), _ = compare(model)
        rng = random.Random(7000)
        pools = [[draw_scenario(model, rng) for _ in range(max(BUDGETS))] for _ in range(REPEATS)]
        planners = (("scenario", select_plan), ("qmdp", select_qmdp), ("pomcp", select_pomcp))
        for planner, select in planners:
            for budget in BUDGETS:
                agreement, values, latencies = 0, [], []
                for pool in pools:
                    start = time.perf_counter_ns()
                    plan = select(pool[:budget])
                    latencies.append((time.perf_counter_ns() - start) / 1000)
                    agreement += plan[0] == oracle_action
                    value = exact_execution(model, plan)
                    if value > oracle_value + 1e-12:
                        raise AssertionError(f"{plan} exceeds exact oracle on {name}")
                    values.append(value)
                expected = statistics.mean(values)
                regret = max(0.0, oracle_value - expected)
                print(f"{name},{planner},{budget},{oracle_action},{agreement / REPEATS:.3f},"
                      f"{expected:.4f},{regret:.4f},{statistics.median(latencies):.2f}")



if __name__ == "__main__":
    main()
