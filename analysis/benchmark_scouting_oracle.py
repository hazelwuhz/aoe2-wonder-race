"""Exact belief search and QMDP on a small Wonder Race scouting decision.

One hidden bit says which of two commitments can finish the Wonder. Each
action takes one interval. Scouting reveals a noisy region hint; waiting
reveals nothing. Utility is completion minus the costs of waiting or scouting.
"""

from dataclasses import dataclass
from functools import lru_cache

SCOUT_COST = 0.05
WAIT_COST = 0.01


@dataclass(frozen=True)
class Scenario:
    intervals: int
    west_probability: float
    scout_accuracy: float
    both_routes_work: bool = False

    def commitments(self, west_probability):
        if self.both_routes_work:
            return {"west": 1.0, "east": 1.0}
        return {"west": west_probability, "east": 1 - west_probability}

    def hints(self, west_probability):
        accuracy = self.scout_accuracy
        for west_likelihood, east_likelihood in ((accuracy, 1 - accuracy), (1 - accuracy, accuracy)):
            joint_west = west_probability * west_likelihood
            probability = joint_west + (1 - west_probability) * east_likelihood
            if probability > 0:
                yield probability, joint_west / probability


def compare(scenario):
    costs = {"wait": WAIT_COST, "scout": SCOUT_COST}

    def action_values(intervals, belief, fully_observed_after_action=False):
        values = scenario.commitments(belief)
        if intervals > 1:
            for action, cost in costs.items():
                if fully_observed_after_action:
                    # The revealed state always has a successful route left.
                    continuation = 1.0
                elif action == "wait":
                    continuation = exact(intervals - 1, belief)[1]
                else:
                    continuation = sum(probability * exact(intervals - 1, posterior)[1]
                                       for probability, posterior in scenario.hints(belief))
                values[action] = continuation - cost
        return values

    @lru_cache(maxsize=None)
    def exact(intervals, belief):
        values = action_values(intervals, belief)
        action = max(values, key=values.get)
        return action, values[action]

    @lru_cache(maxsize=None)
    def qmdp_policy(intervals, belief):
        values = action_values(intervals, belief, fully_observed_after_action=True)
        action = max(values, key=values.get)
        if action == "wait":
            realized = qmdp_policy(intervals - 1, belief)[1] - costs["wait"]
        elif action == "scout":
            realized = sum(probability * qmdp_policy(intervals - 1, posterior)[1]
                           for probability, posterior in scenario.hints(belief)) - costs["scout"]
        else:
            realized = values[action]
        return action, realized

    options = scenario.intervals, scenario.west_probability
    return exact(*options), qmdp_policy(*options)


def main():
    cases = {
        "Useful scouting": Scenario(2, 0.5, 0.9),
        "Must commit immediately": Scenario(1, 0.5, 0.9),
        "Both routes work": Scenario(2, 0.5, 0.9, both_routes_work=True),
        "Strong map prior": Scenario(2, 0.97, 0.9),
    }
    print("case,exact_first_action,exact_return,qmdp_first_action,qmdp_realized_return")
    for name, scenario in cases.items():
        (exact_action, exact_return), (qmdp_action, qmdp_return) = compare(scenario)
        print(f"{name},{exact_action},{exact_return:.2f},{qmdp_action},{qmdp_return:.2f}")


if __name__ == "__main__":
    main()
