"""Measure safe deadline pruning on a fixed-crew Wonder construction problem.

All routes have an already-funded site, a fixed available crew and a travel
delay. A route's construction starts when its crew arrives. The simulator's
construction-rate formula is used, with one-second ticks in this model.
"""

import random
import statistics
import time
from dataclasses import dataclass

BUILD_TIME = 3500
DEADLINE = 240


@dataclass(frozen=True)
class Route:
    builders: int
    travel_ticks: int

    def build_ticks(self, builders):
        rate_denominator = 3 * BUILD_TIME
        rate_numerator = builders + 2
        return (rate_denominator + rate_numerator - 1) // rate_numerator

    def rollout(self):
        work = 0
        for tick in range(1, DEADLINE + 1):
            if tick > self.travel_ticks:
                work += self.builders + 2
                if work >= 3 * BUILD_TIME:
                    return 1 + DEADLINE - tick, tick
        return 0, DEADLINE


def search(routes, earliest_finish):
    best, best_route, rollout_ticks, pruned = -1, None, 0, 0
    for index, route in enumerate(routes):
        if earliest_finish is not None:
            earliest = earliest_finish(route)
            upper = max(0, 1 + DEADLINE - earliest)
            if upper <= best:  # Ties preserve the first action.
                pruned += 1
                continue
        score, ticks = route.rollout()
        if score > best:
            best, best_route = score, index
        rollout_ticks += ticks
    return (best, best_route), rollout_ticks, pruned


def main():
    rng = random.Random(7000)
    cases = [
        [Route(rng.randint(10, 70), rng.randint(0, 160)) for _ in range(48)]
        for _ in range(600)
    ]
    methods = {
        "Exhaustive": None,
        "Constant ceiling": lambda route: 1,
        "Maximum crew at site": lambda route: route.build_ticks(70),
        "Own crew at site": lambda route: route.build_ticks(route.builders),
    }
    reference = [search(routes, None)[0] for routes in cases]
    print("method,exact_agreement,rollout_ticks,pruned,median_us")
    for name, bound in methods.items():
        ticks = pruned = agreements = 0
        latencies = []
        for routes, expected in zip(cases, reference):
            start = time.perf_counter_ns()
            score, effort, skipped = search(routes, bound)
            latencies.append((time.perf_counter_ns() - start) / 1000)
            agreements += score == expected
            ticks += effort
            pruned += skipped
        print(f"{name},{agreements}/{len(cases)},{ticks},{pruned},{statistics.median(latencies):.0f}")
        if agreements != len(cases):
            raise AssertionError(f"{name} changed the exhaustive result")


if __name__ == "__main__":
    main()
