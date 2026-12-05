#!/usr/bin/env python3
"""Audit two-way interactions in map/civilization/algorithm match records.

The full model has an intercept, all main effects and all two-way interactions.
Each partial sum of squares compares that model with one missing the named
interaction. The partial shares overlap and must not be added together. Time
analysis includes completed matches only; technical failures are excluded.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr


def audit(records, outcome):
    rows = [r for r in records if not r.get("failed") and not r.get("timeout")]
    if outcome == "time":
        rows = [r for r in rows if r.get("wonder") is not None and r["wonder"] > 0]
    if not rows:
        raise ValueError("No eligible matches")
    if outcome == "completion":
        y = np.array([float(r.get("wonder") is not None and r["wonder"] > 0) for r in rows])
    else:
        y = np.array([r["wonder"] / 60 for r in rows])

    indices = {}
    blocks = {}
    for key in ("map", "algo", "civ"):
        values = sorted({r[key] for r in rows})
        if len(values) < 2:
            raise ValueError(f"At least two values required for {key}")
        lookup = {value: index for index, value in enumerate(values)}
        codes = np.array([lookup[r[key]] for r in rows])
        indices[key] = (codes, len(values))
        active = codes > 0
        blocks[key] = csr_matrix((np.ones(active.sum()), (np.flatnonzero(active), codes[active] - 1)),
                                 shape=(len(rows), len(values) - 1))

    for a, b in (("map", "algo"), ("map", "civ"), ("algo", "civ")):
        x, nx = indices[a]
        z, nz = indices[b]
        active = (x > 0) & (z > 0)
        columns = (x[active] - 1) * (nz - 1) + z[active] - 1
        blocks[f"{a}:{b}"] = csr_matrix((np.ones(active.sum()), (np.flatnonzero(active), columns)),
                                        shape=(len(rows), (nx - 1) * (nz - 1)))

    def residual_ss(keys):
        matrix = hstack([csr_matrix(np.ones((len(rows), 1)))] + [blocks[k] for k in keys], format="csr")
        result = lsqr(matrix, y, atol=1e-10, btol=1e-10, iter_lim=20000)
        if result[1] not in (1, 2):
            raise RuntimeError(f"Least-squares solve did not converge: {result[1:4]}")
        residual = y - matrix @ result[0]
        return float(residual @ residual)

    total = float(((y - y.mean()) ** 2).sum())
    if total == 0:
        raise ValueError(f"No variation in {outcome}")
    keys = list(blocks)
    full = residual_ss(keys)
    partial = {}
    for term in ("map:algo", "map:civ", "algo:civ"):
        reduced = residual_ss([key for key in keys if key != term])
        partial[term] = 100 * (reduced - full) / total
    return {"outcome": outcome, "matches": len(rows), "total_ss": total,
            "residual_percent": 100 * full / total,
            "interaction_partial_percent_of_total": partial}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="JSONL with map, algo, civ, wonder and failure fields")
    parser.add_argument("--exclude-map", action="append", default=[], help="Map key to omit, repeatable")
    args = parser.parse_args()
    payload = args.records.read_bytes()
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    rows = [r for r in rows if r["map"] not in args.exclude_map]
    print(json.dumps({"input_sha256": hashlib.sha256(payload).hexdigest(), "excluded_maps": args.exclude_map,
                      "analyses": [audit(rows, kind) for kind in ("completion", "time")]}, indent=2))


if __name__ == "__main__":
    main()
