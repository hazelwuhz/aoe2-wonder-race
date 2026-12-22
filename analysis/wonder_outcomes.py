"""Rank Wonder Race games by finished Wonders, then censored Wonder time.

An unfinished or failed game counts at the horizon. The ordering key is only
for comparing candidates. It is not a game score.
"""
from __future__ import annotations


def wonder_finished(game, horizon):
    # Dataset lines write wonder -1 when the Wonder never finished, and they
    # have no status field. A finish after the horizon is not a finish.
    if game.get("status") == "failed":
        return False
    wonder = game.get("wonder")
    if wonder is None:
        return False
    try:
        finish = float(wonder)
    except (TypeError, ValueError):
        return False
    return 0.0 <= finish <= float(horizon)


def censored_wonder_time(game, horizon):
    if not wonder_finished(game, horizon):
        return float(horizon)
    return float(game.get("wonder"))


def wonder_rank(games, horizon):
    if not games:
        return {"games": 0, "wonders": 0, "censored_median": 0.0, "censored_mean": 0.0}
    times = sorted(censored_wonder_time(game, horizon) for game in games)
    wonders = sum(1 for game in games if wonder_finished(game, horizon))
    mid = len(times) // 2
    median = times[mid] if len(times) % 2 else 0.5 * (times[mid - 1] + times[mid])
    return {
        "games": len(games),
        "wonders": wonders,
        "censored_median": median,
        "censored_mean": sum(times) / len(times),
    }


def wonder_order(games, horizon):
    rank = wonder_rank(games, horizon)
    span = float(horizon) + 1.0
    return rank["wonders"] * span * span - rank["censored_median"] * span - rank["censored_mean"]


def row_scores(games, horizon):
    return [wonder_order(row, horizon) for row in games]
