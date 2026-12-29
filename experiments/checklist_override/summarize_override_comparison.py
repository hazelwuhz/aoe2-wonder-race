#!/usr/bin/env python3
"""Summarize run_override_comparison.py output: one row per method, nudge arm
and evaluation game (map, map seed, civilization), then one row per method and
arm over all games.

Units: override rate is a share of decisions (0 to 1) among decisions where the
checklist's macro-action was legal and at least one other action was legal;
Wonder time is in game minutes; "Wonder by 2 h" counts games whose Wonder
finished within the 7,200-game-second horizon. The headline table uses the
evaluation after the full training budget; a second table lists every rl_train
checkpoint (after half and after all of the training games). Evaluation play is greedy, so
every override is the trained policy's own choice, not exploration.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path


def checkpoint_games(ev, default):
    """Training games seen before this evaluation, from a checkpoint name such as "ac_gae@8"."""
    name = str(ev.get("checkpoint", ""))
    tail = name.rsplit("@", 1)[-1]
    return int(tail) if "@" in name and tail.isdigit() else default


def rows_from_rl(path: Path, arm: str):
    d = json.loads(path.read_text())
    algo = d["algo"]
    for i, ev in enumerate(d["evals"]):
        final = i == len(d["evals"]) - 1  # the evaluation after the full training budget
        for g in ev["games"]:
            c = g.get("checklist", {})
            yield {
                "method": algo, "source": "rl_train", "nudge": arm, "map": g["map"], "map_seed": g["seed"],
                "civ": g["civ"], "train_games": d.get("episodes"), "final": final,
                "checkpoint_train_games": checkpoint_games(ev, d.get("episodes")),
                "decisions": c.get("decisions"), "choice_decisions": c.get("choice_decisions"),
                "overrides": c.get("overrides"), "override_rate": c.get("override_rate"),
                "wonder_min": None if g.get("wonder") is None else g["wonder"] / 60.0,
            }


def rows_from_macro(path: Path, arm: str):
    d = json.loads(path.read_text())
    if d.get("reach") != "fixed":
        raise SystemExit(f"{path}: games were not played with --reach fixed")
    for algo, block in d["algos"].items():
        for g in block["games"]:
            c = g.get("checklist", {})
            wonder = g.get("wonder")
            yield {
                "method": algo, "source": "macroeval", "nudge": arm, "map": g["map"], "map_seed": g["seed"],
                "civ": g["civ"], "train_games": d.get("ac_episodes") if algo in ("ac", "acmcts") else 0,
                "final": True,
                "checkpoint_train_games": d.get("ac_episodes") if algo in ("ac", "acmcts") else 0,
                "decisions": c.get("decisions"), "choice_decisions": c.get("choice_decisions"),
                "overrides": c.get("overrides"), "override_rate": c.get("override_rate"),
                "wonder_min": None if wonder is None or wonder < 0 else wonder / 60.0,
                "status": g.get("status"),
            }


def collect(out_dir: Path):
    rows = []
    for path in sorted(out_dir.glob("rl_*.json")):
        stem = path.stem[len("rl_"):]
        arm = "reference" if stem == "prior" else stem.rsplit("_", 1)[1]
        rows.extend(rows_from_rl(path, arm))
    for path in sorted(out_dir.glob("macro_*.json")):
        rows.extend(rows_from_macro(path, path.stem.split("_", 1)[1]))
    return rows


def median_with_misses(times, n):
    """Median Wonder time over all n games, a missed Wonder counting as later than 2 h.
    None when half or more of the games missed (the median is then past the horizon)."""
    ordered = sorted(times) + [float("inf")] * (n - len(times))
    if not ordered:
        return None
    mid = len(ordered) // 2
    m = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    return None if m == float("inf") else m


def summarize(rows, by_checkpoint=False):
    groups = {}
    for r in rows:
        if not by_checkpoint and not r.get("final", True):
            continue
        key = (r["method"], r["nudge"]) + ((r.get("checkpoint_train_games"),) if by_checkpoint else ())
        groups.setdefault(key, []).append(r)
    out = []
    def order(item):
        key = item[0]
        return tuple((0, x, "") if isinstance(x, int) else (1, 0, str(x)) for x in key)

    for key, rs in sorted(groups.items(), key=order):
        method, nudge = key[0], key[1]
        choice = sum(r["choice_decisions"] or 0 for r in rs)
        overrides = sum(r["overrides"] or 0 for r in rs)
        times = [r["wonder_min"] for r in rs if r["wonder_min"] is not None]
        out.append({
            "method": method, "nudge": nudge, "games": len(rs),
            "train_games": rs[0].get("checkpoint_train_games"),
            "pooled_override_rate": overrides / choice if choice else None,
            "games_with_any_override": sum(1 for r in rs if (r["overrides"] or 0) > 0),
            "wonder_by_2h": f"{len(times)}/{len(rs)}",
            "median_wonder_min_finished": statistics.median(times) if times else None,
            "median_wonder_min_all": median_with_misses(times, len(rs)),
        })
    return out


def fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out_dir = Path(sys.argv[1])
    rows = collect(out_dir)
    if not rows:
        print(f"no rl_*.json or macro_*.json files in {out_dir}", file=sys.stderr)
        return 1
    with (out_dir / "per_game.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    by_ckpt = summarize([r for r in rows if r["source"] == "rl_train"], by_checkpoint=True)
    (out_dir / "summary.json").write_text(json.dumps({"final": summary, "rl_by_checkpoint": by_ckpt}, indent=1))
    cols = ["method", "nudge", "train_games", "games", "pooled_override_rate", "games_with_any_override",
            "wonder_by_2h", "median_wonder_min_all", "median_wonder_min_finished"]
    for title, table in (("after the full training budget", summary), ("rl_train, every checkpoint", by_ckpt)):
        print(f"\n{title}\n" + " | ".join(cols))
        for s in table:
            print(" | ".join(fmt(s[c]) for c in cols))
    print("\nmedian_wonder_min_all counts a missed Wonder as later than 2 h (n/a: half or more missed);"
          " median_wonder_min_finished uses only games that built one.")
    print(f"\nper-game rows (map, map seed, civ): {out_dir / 'per_game.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
