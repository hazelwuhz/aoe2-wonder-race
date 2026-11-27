"""Pilot with equal game counts for selecting policies from a frozen pool."""
import argparse
import csv
import io
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

POOL = Path(__file__).resolve().parents[1] / "results_v11/vectors"
CANDIDATES = ("start", "hill_topk_b4", "hill_weighted_b4", "all_fixes")
TRAIN_SEEDS = range(110201, 110205)
TEST_SEEDS = range(110301, 110305)
DEADLINE = 4800


def evaluate(runner, job):
    candidate, seed, seat, opponent = job
    names = [candidate] if seat == 0 else [candidate, opponent]
    if seat == 2:
        names.reverse()
    command = [str(runner), str(seed), str(DEADLINE), *(str(POOL / (name + ".vec")) for name in names)]
    [game] = csv.DictReader(io.StringIO(subprocess.check_output(command, text=True)))
    own = max(1, seat)
    finish = float(game[f"player{own}_wonder"])
    outcome = int(game["winner"])
    utility = int(outcome == own) - int(outcome > 0 and outcome != own)
    return candidate, seed, seat, opponent, finish, utility


def select(records, solo):
    values = {}
    for candidate in CANDIDATES:
        games = [r for r in records if r[0] == candidate and (r[2] == 0) == solo]
        if solo:
            values[candidate] = sum(1 + (DEADLINE - r[4]) / DEADLINE for r in games if r[4] >= 0) / len(games)
        else:
            values[candidate] = statistics.mean(r[5] for r in games)
    best = max(values.values())
    return [candidate for candidate in CANDIDATES if values[candidate] == best], values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path, help="Path to the policy_match executable")
    parser.add_argument("output", type=Path, help="Destination for raw match CSV")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    runner = args.runner.resolve()
    if not runner.is_file():
        parser.error(f"runner does not exist: {runner}")

    with ThreadPoolExecutor(args.workers) as pool:
        train_jobs = [
            (candidate, seed, seat, "all_fixes")
            for candidate in CANDIDATES
            for index, seed in enumerate(TRAIN_SEEDS)
            for seat in (0, 1 + index % 2)
        ]
        train = list(pool.map(lambda job: evaluate(runner, job), train_jobs))
        solo, solo_scores = select(train, True)
        race, race_scores = select(train, False)
        print("selected solo", solo, solo_scores, flush=True)
        print("selected race", race, race_scores, flush=True)
        selected = list(dict.fromkeys(solo + race))
        test_jobs = [
            (candidate, seed, seat, opponent)
            for candidate in selected
            for seed in TEST_SEEDS
            for seat, opponent in [(0, ""), (1, "start"), (2, "start"), (1, "hill_topk_b4"), (2, "hill_topk_b4")]
        ]
        test = list(pool.map(lambda job: evaluate(runner, job), test_jobs))
        with args.output.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["split", "candidate", "seed", "seat", "opponent", "finish", "outcome"])
            writer.writerows(("train", *r) for r in train)
            writer.writerows(("test", *r) for r in test)
        for candidate in selected:
            games = [r for r in test if r[0] == candidate]
            solo_games = [r for r in games if r[2] == 0]
            finishes = [r[4] for r in solo_games if r[4] >= 0]
            race_games = [r for r in games if r[2] > 0]
            print(candidate, len(finishes), len(solo_games), statistics.median(finishes) if finishes else None,
                  *(sum(r[5] == outcome for r in race_games) for outcome in (1, 0, -1)), flush=True)


if __name__ == "__main__":
    main()
