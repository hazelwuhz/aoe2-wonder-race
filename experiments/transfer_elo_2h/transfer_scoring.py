#!/usr/bin/env python3
"""Score solo <-> 1v1 transfer games on identical entrant sets.

Issue #126 found that the Stage 2 transfer comparison mixed entrant sets: the
solo-trained arm had 360 scheduled 1v1 games and the 1v1-trained arm had 288.
The six extra agents per block (5 untrained ``plan_*__base`` planners and
``init_mini_winner__base``) are controls, not solo-trained policies, and failed
or missing games removed different (map, seat) cells from each arm. Comparing
the two arms then compares different games.

This module is the single place that turns raw per-game records into the
2x2 transfer table. It:

* assigns a record to a training arm only when its agent name ends in
  ``__solo`` or ``__1v1``; everything else is reported as a control and never
  scored inside an arm;
* compares the two training arms only over the *common entrant set*: the
  (algorithm, evaluation mode, map, civilization) cells that have a valid game
  in both arms. Every excluded cell is listed with the reason;
* keeps engine failures and computer (wall-clock) timeouts out of every
  denominator, counts them separately, and keeps genuine draws (neither player
  finished within the game-time limit) as valid games;
* reports wins / valid games, draws, losses and mean match points (a draw is
  half a point) as separate numbers.

It reads both record layouts in use: ``transfer_elo_runner.py``
(``seed2_transfer_eval.jsonl``: ``eval_mode`` ``solo``, ``wonder``) and
``redesigned_suite_runner.py`` Suite 3 (``redesigned_transfer_games.jsonl``:
``eval_mode`` ``solo_counterfactual``, ``wonder_s``).

It has no dependency on the experiment machine, so it can be imported by the
runners, by tests, and run on its own:

    python transfer_scoring.py seed2_transfer_eval.jsonl [--out paired.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median
from typing import Iterable, Mapping

TRAINING_MODES = ("solo", "1v1")
SOLO_EVAL_MODES = frozenset({"solo", "solo_counterfactual"})
DUEL_EVAL_MODES = frozenset({"1v1_p1", "1v1_p2"})
VALID_DUEL_SCORES = (0.0, 0.5, 1.0)


def split_agent(name: str) -> tuple[str, str]:
    """Return (algorithm, training mode) for an agent name such as ``ps_cem__1v1``.

    The training mode is the text after the last ``__``. Names without it get
    an empty mode, so they can never be mistaken for a training arm.
    """
    algo, sep, mode = name.rpartition("__")
    return (algo, mode) if sep else (name, "")


def eval_family(eval_mode: str) -> str:
    if eval_mode in SOLO_EVAL_MODES:
        return "solo"
    if eval_mode in DUEL_EVAL_MODES:
        return "1v1"
    raise ValueError(f"unknown evaluation mode {eval_mode!r}")


def _wonder_seconds(record: Mapping) -> float | None:
    for key in ("wonder", "wonder_s"):
        value = record.get(key)
        if value is not None:
            return float(value)
    return None


def classify(record: Mapping) -> dict:
    """Return the status and outcome of one game record.

    status is ``valid``, ``timeout`` (computer wall-clock cap) or ``failed``
    (engine error, malformed result, or no score). Only valid games are scored.
    """
    match = record.get("match") or {}
    family = eval_family(record["eval_mode"])
    if record.get("timeout") or match.get("timeout"):
        return {"status": "timeout", "family": family}
    score = record.get("win_score")
    if record.get("failed") or match.get("failed") or score is None:
        return {"status": "failed", "family": family}
    score = float(score)
    wonder = _wonder_seconds(record)
    completed = wonder is not None and wonder > 0
    if family == "solo":
        if score not in (0.0, 1.0) or (score == 1.0) != completed:
            raise ValueError(f"solo record disagrees with its Wonder time: {_cell_label(record)}")
        return {"status": "valid", "family": family, "completed": completed,
                "wonder_min": wonder / 60.0 if completed else None}
    if score not in VALID_DUEL_SCORES:
        raise ValueError(f"1v1 score must be 0, 0.5 or 1, got {score!r}: {_cell_label(record)}")
    return {"status": "valid", "family": family, "score": score, "completed": completed,
            "wonder_min": wonder / 60.0 if completed else None}


def _cell_label(record: Mapping) -> str:
    return f"{record.get('agent')} {record.get('eval_mode')} {record.get('map')} {record.get('civ')}"


def latest_records(records: Iterable[Mapping]) -> tuple[dict, int]:
    """Keep the last record per (agent, eval_mode, map, civ), as the runners' resume logic does.

    Returns the mapping and the number of earlier records it replaced (retries).
    """
    latest: dict[tuple, Mapping] = {}
    replaced = 0
    for record in records:
        key = (record["agent"], record["eval_mode"], record["map"], record.get("civ"))
        if key in latest:
            replaced += 1
        latest[key] = record
    return latest, replaced


def _arm_stats(family: str, outcomes: list[dict]) -> dict:
    n = len(outcomes)
    times = [o["wonder_min"] for o in outcomes if o.get("wonder_min") is not None]
    stats = {
        "n_valid_common": n,
        "completions": len(times),
        "completion_rate": round(len(times) / n, 4) if n else None,
        "median_completed_wonder_min": round(median(times), 2) if times else None,
    }
    if family == "1v1":
        scores = [o["score"] for o in outcomes]
        wins, draws, losses = scores.count(1.0), scores.count(0.5), scores.count(0.0)
        stats.update({
            "wins": wins, "draws": draws, "losses": losses,
            "win_rate": round(wins / n, 4) if n else None,
            "mean_match_points": round(sum(scores) / n, 4) if n else None,
        })
    return stats


def paired_transfer(records: Iterable[Mapping], algorithms: Iterable[str] | None = None) -> dict:
    """Build the 2x2 transfer table over the common entrant set.

    For each evaluation family (solo, 1v1) the solo-trained and 1v1-trained
    arms are scored on exactly the same (algorithm, eval_mode, map, civ) cells:
    those with a valid game in both arms. ``algorithms`` optionally restricts
    the comparison to a declared list; algorithms outside it are reported.
    """
    latest, replaced = latest_records(records)
    wanted = set(algorithms) if algorithms is not None else None

    controls: dict[str, int] = {}
    arms: dict[tuple, dict] = {}  # (family, train_mode, algo) -> {cell: (record, outcome)}
    not_requested: set[str] = set()
    counts = {f"{tr}_to_{fam}": {"n_scheduled": 0, "n_valid": 0, "n_failed": 0, "n_timeout": 0}
              for tr in TRAINING_MODES for fam in ("solo", "1v1")}

    for record in latest.values():
        algo, mode = split_agent(record["agent"])
        if mode not in TRAINING_MODES:
            controls[record["agent"]] = controls.get(record["agent"], 0) + 1
            continue
        if wanted is not None and algo not in wanted:
            not_requested.add(algo)
            continue
        outcome = classify(record)
        family = outcome["family"]
        arm = counts[f"{mode}_to_{family}"]
        arm["n_scheduled"] += 1
        arm["n_" + outcome["status"]] += 1
        cell = (record["eval_mode"], record["map"], record.get("civ"))
        arms.setdefault((family, mode, algo), {})[cell] = outcome

    result: dict = {
        "method": "common entrant set: a cell counts only if both training arms have a valid game on it",
        "records_replaced_by_retry": replaced,
        "controls_excluded": dict(sorted(controls.items())),
        "algorithms_not_requested": sorted(not_requested),
        "families": {},
    }
    all_algos = sorted({algo for (_, _, algo) in arms} | (wanted or set()))
    for family in ("solo", "1v1"):
        by_algo = {}
        excluded = []
        pooled = {mode: [] for mode in TRAINING_MODES}
        algos_without_pair = []
        for algo in all_algos:
            cells = {mode: arms.get((family, mode, algo), {}) for mode in TRAINING_MODES}
            scheduled = set(cells["solo"]) | set(cells["1v1"])
            if not scheduled:
                continue
            common = []
            for cell in sorted(scheduled, key=lambda c: tuple(str(x) for x in c)):
                reasons = []
                for mode in TRAINING_MODES:
                    outcome = cells[mode].get(cell)
                    if outcome is None:
                        reasons.append(f"missing in {mode}-trained arm")
                    elif outcome["status"] != "valid":
                        reasons.append(f"{outcome['status']} in {mode}-trained arm")
                if reasons:
                    excluded.append({"algo": algo, "eval_mode": cell[0], "map": cell[1], "civ": cell[2],
                                     "reasons": reasons})
                else:
                    common.append(cell)
            if not common:
                algos_without_pair.append(algo)
                continue
            row = {"n_common": len(common)}
            for mode in TRAINING_MODES:
                outs = [cells[mode][cell] for cell in common]
                pooled[mode].extend(outs)
                row[f"{mode}_to_{family}"] = _arm_stats(family, outs)
            by_algo[algo] = row
        arms_out = {}
        for mode in TRAINING_MODES:
            key = f"{mode}_to_{family}"
            arms_out[key] = {**counts[key], **_arm_stats(family, pooled[mode])}
        n_solo, n_duel = (arms_out[f"{m}_to_{family}"]["n_valid_common"] for m in TRAINING_MODES)
        assert n_solo == n_duel, "paired arms must share one denominator"
        result["families"][family] = {
            "n_common_cells": n_solo,
            "common_algorithms": sorted(by_algo),
            "algorithms_without_common_cells": algos_without_pair,
            "arms": arms_out,
            "by_algorithm": by_algo,
            "excluded_cells": excluded,
        }
    return result


def restrict_to_common(*tables: Mapping[str, float]) -> tuple[list[str], list[str]]:
    """Return (keys present in every table, keys missing from at least one)."""
    if not tables:
        return [], []
    common = set(tables[0]).intersection(*tables[1:])
    union = set().union(*tables)
    return sorted(common), sorted(union - common)


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def _pearson(x: list[float], y: list[float]) -> float | None:
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def common_entrant_correlation(x: Mapping[str, float], y: Mapping[str, float]) -> dict:
    """Pearson and Spearman correlation over the entrants present in both tables.

    Use this to correlate, for example, solo median Wonder time with a 1v1
    rating so that an entrant missing from either table is reported, not
    silently paired with a different set.
    """
    keys, dropped = restrict_to_common(x, y)
    xs = [float(x[k]) for k in keys]
    ys = [float(y[k]) for k in keys]
    pearson = _pearson(xs, ys)
    spearman = _pearson(_ranks(xs), _ranks(ys)) if len(keys) >= 3 else None
    return {
        "n": len(keys),
        "entrants": keys,
        "dropped_entrants": dropped,
        "pearson_r": None if pearson is None else round(pearson, 4),
        "spearman_rho": None if spearman is None else round(spearman, 4),
    }


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("records", type=Path, help="seed2_transfer_eval.jsonl or redesigned_transfer_games.jsonl")
    ap.add_argument("--algorithms", nargs="*", help="restrict to these algorithm names")
    ap.add_argument("--out", type=Path, help="write the JSON result here instead of stdout")
    args = ap.parse_args(argv)
    result = paired_transfer(read_jsonl(args.records), args.algorithms)
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
