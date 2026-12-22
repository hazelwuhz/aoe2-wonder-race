"""Wonder Race scores for game records, used in place of the old fitness score (22 Dec 2026).

A game record is a dict from `aoe2sim` (evalvecs, transfer, macroeval, rl_train): it has
"wonder" (seconds, or None / -1 when no Wonder finished) and "age" (a name such as
"castle", or an age index 0-3). Every function takes the game horizon H in seconds.

  wonder_done(g, H)     True when the Wonder finished within H seconds.
  censored_time(g, H)   the Wonder time, or H for a game with no Wonder by H.
  time_saved(g, H)      (H - censored_time) / H: 0 for no Wonder, up to 1 for an instant one.
                        A per-game number for methods that need one per game (coordinate
                        ranking, finite differences); its mean is 1 - censored mean / H.
  rank_key(games, H)    the Wonder Race rule as a tuple, compared lexicographically (larger is
                        better): (Wonders finished, -censored median, -censored mean).
  row_score(games, H)   the same order as one number, the engine's `transfer --objective
                        wonders` formula: wonders + 0.5 (1 - median/H) + 5e-7 (1 - mean/H).
                        Exactly lexicographic while game times are multiples of a tick longer
                        than 2e-6 H (see main.cpp wonder_objective). Ages play no part.
  summary(games, H)     the game numbers to report: Wonders finished, games, censored median
                        and mean Wonder time in seconds, and the share reaching each age.

No partial credit is given for resources in stock or construction progress.
"""
from __future__ import annotations

import math

AGE_INDEX = {"dark": 0, "feudal": 1, "castle": 2, "imperial": 3}


def age_index(g) -> int:
    age = g.get("age", 0)
    if isinstance(age, str):
        return AGE_INDEX.get(age, 0)
    try:
        return max(0, min(3, int(age)))
    except (TypeError, ValueError):
        return 0


def wonder_done(g, horizon: float) -> bool:
    t = g.get("wonder")
    if t is None or g.get("failed") or g.get("status") not in (None, "played"):
        return False
    t = float(t)
    return math.isfinite(t) and 0 <= t <= horizon


def censored_time(g, horizon: float) -> float:
    return float(g["wonder"]) if wonder_done(g, horizon) else float(horizon)


def time_saved(g, horizon: float) -> float:
    return (horizon - censored_time(g, horizon)) / horizon


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def rank_key(games, horizon: float) -> tuple:
    games = list(games)
    if not games:
        return (0, -float(horizon), -float(horizon))
    H = float(horizon)
    t = [censored_time(g, H) for g in games]
    return (sum(wonder_done(g, H) for g in games), -_median(t), -sum(t) / len(t))


def row_score(games, horizon: float) -> float:
    games = list(games)
    if not games:
        return 0.0
    wonders, neg_median, neg_mean = rank_key(games, horizon)
    H = float(horizon)
    return wonders + 0.5 * (1 + neg_median / H) + 5e-7 * (1 + neg_mean / H)


def rank_scores(rows, horizon: float) -> list:
    """Dense ranks (0 = worst) of candidate rows by rank_key; equal keys share a rank."""
    keys = [rank_key(r, horizon) for r in rows]
    order = {k: i for i, k in enumerate(sorted(set(keys)))}
    return [float(order[k]) for k in keys]


def summary(games, horizon: float) -> dict:
    games = list(games)
    H = float(horizon)
    n = len(games)
    t = [censored_time(g, H) for g in games]
    done = [g for g in games if wonder_done(g, H)]
    return {
        "wonders": len(done),
        "games": n,
        "wonder_rate": len(done) / n if n else 0.0,
        "censored_median_s": _median(t) if n else None,
        "censored_mean_s": sum(t) / n if n else None,
        "wonder_time_mean_finished_s": sum(float(g["wonder"]) for g in done) / len(done) if done else None,
        "castle_rate": sum(age_index(g) >= 2 for g in games) / n if n else 0.0,
        "imperial_rate": sum(age_index(g) >= 3 for g in games) / n if n else 0.0,
        "score": row_score(games, H),
    }


def label(s: dict) -> str:
    """Short text for a summary, e.g. 'W 3/8 med 3412s'."""
    med = s.get("censored_median_s")
    return f"W {s['wonders']}/{s['games']} med {med:.0f}s" if med is not None else "W 0/0"
