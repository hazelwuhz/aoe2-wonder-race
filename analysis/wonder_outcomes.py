"""Rank Wonder Race games by finished Wonders, then censored Wonder time.

An unfinished or failed game counts at the horizon. The ordering key is only
for comparing candidates. It is not a game score.
"""
from __future__ import annotations


def censored_wonder_time(game, horizon):
    wonder = game.get("wonder")
    if game.get("status") == "failed" or wonder is None:
        return float(horizon)
    return float(wonder)


def wonder_rank(games, horizon):
    if not games:
        return {"games": 0, "wonders": 0, "censored_median": 0.0, "censored_mean": 0.0}
    times = sorted(censored_wonder_time(game, horizon) for game in games)
    wonders = sum(
        1 for game in games
        if game.get("status") != "failed" and game.get("wonder") is not None
    )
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
