#!/usr/bin/env python3
"""Audit two-way interactions in map/civilization/algorithm match records.

The full model has an intercept, all main effects and all two-way interactions.
Each partial sum of squares compares that model with one missing the named
interaction. The partial shares overlap and must not be added together. Time
analysis includes completed matches only; technical failures are excluded.

Records are read the way the factorial runner resumes them: one row per
(algo, map, civ), the last line winning. Every excluded or replaced row is
counted in the output, and the audit stops if the analysed rows come from more
than one engine build or an excluded map is not in the data.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

KEY = ("algo", "map", "civ")


def _failed(row):
    return bool(row.get("failed") or row.get("timeout"))


def _finished(row):
    return row.get("wonder") is not None and row["wonder"] > 0


def _engine(row):
    return (row.get("match") or {}).get("engine_sha256")


def load_records(lines, exclude_maps=()):
    """Parse JSONL lines into the rows the factorial runner would keep.

    Returns the rows and a dict describing what was dropped or replaced.
    """
    parsed = [json.loads(line) for line in lines if line.strip()]
    latest = {}
    for row in parsed:
        latest[tuple(row[k] for k in KEY)] = row
    rows = list(latest.values())

    present = {row["map"] for row in rows}
    missing = sorted(set(exclude_maps) - present)
    if missing:
        raise ValueError(f"Excluded map(s) not in the data: {', '.join(missing)}")
    excluded = set(exclude_maps)
    kept = [row for row in rows if row["map"] not in excluded]

    engines = Counter(_engine(row) for row in kept)
    if len(engines) > 1:
        detail = ", ".join(f"{h or 'missing'}: {n}" for h, n in sorted(engines.items(), key=lambda x: str(x[0])))
        raise ValueError(f"Rows come from more than one engine build ({detail})")

    return kept, {
        "lines_read": len(parsed),
        "duplicate_rows_replaced": len(parsed) - len(rows),
        "rows_in_excluded_maps": len(rows) - len(kept),
        "engine_sha256": next(iter(engines)) if engines else None,
    }


def _design(rows, keys):
    """Treatment-coded design matrix: intercept, main effects, two-way interactions."""
    codes = {}
    for key in ("map", "algo", "civ"):
        values = sorted({r[key] for r in rows})
        if len(values) < 2:
            raise ValueError(f"At least two values required for {key}")
        lookup = {value: index for index, value in enumerate(values)}
        codes[key] = (np.array([lookup[r[key]] for r in rows]), len(values))

    n = len(rows)
    blocks = {}
    for key, (code, levels) in codes.items():
        block = np.zeros((n, levels - 1))
        active = code > 0
        block[np.flatnonzero(active), code[active] - 1] = 1.0
        blocks[key] = block
    for a, b in (("map", "algo"), ("map", "civ"), ("algo", "civ")):
        x, nx = codes[a]
        z, nz = codes[b]
        block = np.zeros((n, (nx - 1) * (nz - 1)))
        active = (x > 0) & (z > 0)
        block[np.flatnonzero(active), (x[active] - 1) * (nz - 1) + z[active] - 1] = 1.0
        blocks[f"{a}:{b}"] = block
    return lambda use: np.hstack([np.ones((n, 1))] + [blocks[k] for k in keys if k in use])


TERMS = ("map", "algo", "civ", "map:algo", "map:civ", "algo:civ")


def audit(records, outcome):
    failed = [r for r in records if _failed(r)]
    rows = [r for r in records if not _failed(r)]
    excluded = {"failed_or_timed_out": len(failed),
                "failed_or_timed_out_by_map": dict(sorted(Counter(r["map"] for r in failed).items()))}
    if outcome == "time":
        unfinished = [r for r in rows if not _finished(r)]
        rows = [r for r in rows if _finished(r)]
        excluded["no_wonder"] = len(unfinished)
    if not rows:
        raise ValueError("No eligible matches")
    if outcome == "completion":
        y = np.array([float(_finished(r)) for r in rows])
    else:
        y = np.array([r["wonder"] / 60 for r in rows])

    total = float(((y - y.mean()) ** 2).sum())
    if total == 0:
        raise ValueError(f"No variation in {outcome}")
    design = _design(rows, TERMS)

    def residual_ss(use):
        # Exact least squares; lstsq handles empty cells (rank deficiency) via the pseudo-inverse.
        matrix = design(use)
        coef, *_ = np.linalg.lstsq(matrix, y, rcond=None)
        residual = y - matrix @ coef
        return float(residual @ residual)

    full = residual_ss(TERMS)
    partial = {}
    for term in ("map:algo", "map:civ", "algo:civ"):
        reduced = residual_ss([key for key in TERMS if key != term])
        partial[term] = 100 * (reduced - full) / total
    return {"outcome": outcome, "matches": len(rows), "excluded": excluded, "total_ss": total,
            "residual_percent": 100 * full / total,
            "interaction_partial_percent_of_total": partial}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="JSONL with map, algo, civ, wonder and failure fields")
    parser.add_argument("--exclude-map", action="append", default=[], help="Map key to omit, repeatable")
    args = parser.parse_args(argv)
    payload = args.records.read_bytes()
    rows, loading = load_records(payload.decode().splitlines(), args.exclude_map)
    report = {"input_sha256": hashlib.sha256(payload).hexdigest(), "excluded_maps": args.exclude_map,
              **loading, "analyses": [audit(rows, kind) for kind in ("completion", "time")]}
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
