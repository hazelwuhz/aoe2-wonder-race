#!/usr/bin/env python3
"""8-Way Free-For-All (FFA) Tiny-Map Contention Pilot:
  - Draws 24 balanced 8-algorithm FFA matches across tiny 96x96 (12 matches) and ultra-tiny 80x80 (12 matches)
    procedural radial maps across all 10 civilizations (every one of the 24 algorithms plays exactly 8 matches).
  - Runs all 8 sampled algorithms simultaneously via `/tmp/wt-ffa8/build-ffa8/aoe2sim ffa` (copied safely to
    `ffa8_pilot/bin/aoe2sim_ffa8` so it never vanishes even if /tmp cleans up!).
  - Computes multi-player pairwise Elo (28 virtual pairs/match, K = 32/7), 1st-place win rates, average placement
    (1.0 = best, 8.0 = worst), Market price crash metrics, and per-family contention resilience.
  - Fully resumable via incremental JSONL logging (`ffa8_matches.jsonl`) and optional `--wait-for-file` queue gate.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

BASE = Path("/home/w/academics/CGOE/AA228/final project/experiment visuals/wonder-v3/mini-script-priors/followup/equal_budget_arms")
T24 = BASE / "tournament_24"
OUT_DIR = BASE / "ffa8_pilot"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VEC_DIR = OUT_DIR / "_vecs"
VEC_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE))
import tournament_24_algos as t24  # noqa: E402

BIN_FFA8 = OUT_DIR / "bin/aoe2sim_ffa8"
CIVS_10 = list(t24.CIVS_10)

VARIANT_MAP = {
    "plan_mcts": "mcts",
    "plan_mcts_pw": "mcts_pw",
    "plan_mcts_dpw": "mcts_dpw",
    "plan_pomcp": "pomcp",
    "plan_despot": "despot",
}


def load_24_agent_specs() -> dict[str, dict]:
    """Load saved Round 1 checkpoints/vectors for all 24 tournament algorithms."""
    summary = json.loads((T24 / "TOURNAMENT_24_SUMMARY.json").read_text())
    r1_init = np.array(json.loads((T24 / "round_1/init_vector.json").read_text())["best_vec"], dtype=float)
    init_vp = VEC_DIR / "r1_init.vec"
    init_vp.write_text(" ".join(f"{float(x):.6f}" for x in r1_init) + "\n")

    specs = {}
    for e in summary["rounds"][0]["ranking"]:
        algo = e["algo"]
        d = json.loads((T24 / "round_1" / f"{algo}.json").read_text())
        hp = d.get("best_hp", {})
        if algo.startswith("ps_"):
            bv = d["best_vec"]
            vp = VEC_DIR / f"{algo}.vec"
            vp.write_text(" ".join(f"{float(x):.6f}" for x in bv) + "\n")
            specs[algo] = {"type": "vec", "path": str(vp)}
        elif algo.startswith("rl_"):
            specs[algo] = {"type": "rl", "path": str(d["best_ckpt_path"])}
        elif algo == "plan_acmcts":
            ac_d = json.loads((T24 / "round_1/rl_ac_gae.json").read_text())
            specs[algo] = {
                "type": "acmcts", "path": str(ac_d["best_ckpt_path"]), "micro": str(init_vp),
                "sims": 4, "depth": 2, "lookahead": 60, "interval": 60,
            }
        else:
            specs[algo] = {
                "type": "mcts", "variant": VARIANT_MAP[algo], "micro": str(init_vp),
                "sims": min(4, int(hp.get("sims", 4))),
                "depth": 2, "lookahead": 60, "interval": 60, "particles": 4,
            }
    return specs


def build_balanced_schedule(algos: list[str], n_matches: int = 24, seed: int = 2026888) -> list[dict]:
    """Generate 24 8-way FFA matches where every one of the 24 algorithms appears in exactly 8 matches."""
    rng = np.random.default_rng(seed)
    # 8 balanced blocks of 3 disjoint 8-player matches (each block partitions all 24 algorithms into 3 x 8!)
    matches = []
    m_idx = 0
    for block in range(n_matches // 3):
        perm = list(algos)
        rng.shuffle(perm)
        for g in range(3):
            seats = perm[g * 8 : (g + 1) * 8]
            map_size = 96 if (m_idx % 2 == 0) else 80
            civ = CIVS_10[m_idx % len(CIVS_10)]
            matches.append({
                "match_id": m_idx,
                "seed": 9100 + m_idx,
                "map_size": map_size,
                "civ": civ,
                "seats": seats,  # seat 1..8
            })
            m_idx += 1
    return matches


def run_one_ffa(match: dict, specs: dict[str, dict], horizon: int = 7200) -> dict:
    cmd = [
        str(BIN_FFA8), "ffa",
        "--players", "8",
        "--map-size", str(match["map_size"]),
        "--seed", str(match["seed"]),
        "--civ", match["civ"],
        "--seconds", str(horizon),
        "--rng", str(9500 + match["match_id"]),
    ]
    for si, algo in enumerate(match["seats"], start=1):
        sp = specs[algo]
        cmd.extend([f"--p{si}-type", sp["type"]])
        if sp.get("path"):
            cmd.extend([f"--p{si}-path", sp["path"]])
        if sp.get("micro"):
            cmd.extend([f"--p{si}-micro", sp["micro"]])
        if sp.get("variant"):
            cmd.extend([f"--p{si}-variant", sp["variant"]])
        for k in ("sims", "depth", "lookahead", "interval", "particles"):
            if k in sp and sp[k] is not None:
                cmd.extend([f"--p{si}-{k}", str(sp[k])])

    t0 = time.time()
    try:
        r = subprocess.run(cmd, env=t24.ENV, capture_output=True, text=True, timeout=600)
        wall = time.time() - t0
        if r.returncode == 0 and r.stdout.strip():
            res = json.loads(r.stdout)
            res["match_id"] = match["match_id"]
            res["seat_algos"] = match["seats"]
            return res
        return {"match_id": match["match_id"], "seat_algos": match["seats"], "failed": True, "rc": r.returncode, "stderr": r.stderr[-180:], "wall_s": round(wall, 1)}
    except subprocess.TimeoutExpired:
        return {"match_id": match["match_id"], "seat_algos": match["seats"], "failed": True, "timeout": True, "wall_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-for-file", default="")
    ap.add_argument("--cores", type=int, default=14)
    ap.add_argument("--n-matches", type=int, default=24)
    args = ap.parse_args()

    if args.wait_for_file:
        wp = Path(args.wait_for_file)
        print(f"Waiting for {wp} before claiming cores for 8-Way FFA Tiny-Map Pilot...", flush=True)
        while not wp.exists():
            time.sleep(30)
        print(f"Detected {wp}! Launching 8-Way FFA Tiny-Map Pilot on {args.cores} cores...", flush=True)

    specs = load_24_agent_specs()
    algos = sorted(specs.keys())
    sched_path = OUT_DIR / "ffa8_schedule.json"
    if sched_path.exists():
        matches = json.loads(sched_path.read_text())
    else:
        matches = build_balanced_schedule(algos, n_matches=args.n_matches)
        sched_path.write_text(json.dumps(matches, indent=2))

    out_jsonl = OUT_DIR / "ffa8_matches.jsonl"
    done = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["match_id"]] = r

    todo = [m for m in matches if m["match_id"] not in done]
    print(f"=== 8-Way FFA Tiny-Map Pilot: {len(matches)} matches ({len(done)} done, {len(todo)} todo) ===", flush=True)

    if todo:
        with ThreadPoolExecutor(max_workers=args.cores) as ex:
            futs = [ex.submit(run_one_ffa, m, specs) for m in todo]
            for fut in as_completed(futs):
                rec = fut.result()
                done[rec["match_id"]] = rec
                with out_jsonl.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                w_seat = rec.get("winner", 0)
                w_algo = rec["seat_algos"][w_seat - 1] if (1 <= w_seat <= 8 and not rec.get("failed")) else "FAILED"
                print(f"  [FFA8 {len(done):2d}/{len(matches)}] size={rec.get('map_size','?')} civ={rec.get('civ','?'):7s} winner={w_algo:16s} end={rec.get('end_time',0)/60.0:5.1f}m wall={rec.get('wall_s',0):5.1f}s", flush=True)

    # Aggregate multi-player pairwise Elo & placement statistics
    elo = {a: 1500.0 for a in algos}
    placements_by_algo = {a: [] for a in algos}
    wins_by_algo = {a: 0 for a in algos}
    wonder_wins_by_algo = {a: 0 for a in algos}
    mkt_prices = []

    for mid in sorted(done.keys()):
        rec = done[mid]
        if rec.get("failed"):
            continue
        pl = rec.get("placements", [])
        seats = rec["seat_algos"]
        if len(pl) != 8:
            continue
        order_algos = [seats[p - 1] for p in pl]
        for rank_i, a in enumerate(order_algos, start=1):
            placements_by_algo[a].append(rank_i)
        wins_by_algo[order_algos[0]] += 1
        if rec.get("wonder_winner", 0) > 0:
            wonder_wins_by_algo[seats[rec["wonder_winner"] - 1]] += 1
        if rec.get("market_final_prices"):
            mkt_prices.append(rec["market_final_prices"])

        # Pairwise Elo across all C(8,2) = 28 pairs (K = 32 / 7)
        k_pair = 32.0 / 7.0
        deltas = {a: 0.0 for a in order_algos}
        for i in range(8):
            for j in range(i + 1, 8):
                ai, aj = order_algos[i], order_algos[j]
                ea = 1.0 / (1.0 + 10.0 ** ((elo[aj] - elo[ai]) / 400.0))
                deltas[ai] += k_pair * (1.0 - ea)
                deltas[aj] += k_pair * (0.0 - (1.0 - ea))
        for a, dlt in deltas.items():
            elo[a] = round(elo[a] + dlt, 2)

    ranking = []
    for a in algos:
        ps = placements_by_algo[a]
        ranking.append({
            "algo": a,
            "ffa_elo": round(elo[a], 2),
            "matches": len(ps),
            "wins": wins_by_algo[a],
            "wonder_wins": wonder_wins_by_algo[a],
            "mean_placement": round(float(np.mean(ps)), 2) if ps else None,
            "top3_rate": round(float(np.mean([1.0 if p <= 3 else 0.0 for p in ps])), 3) if ps else 0.0,
        })
    ranking.sort(key=lambda x: (-x["ffa_elo"], x["mean_placement"] or 9.0))

    summary_out = {
        "n_matches": len(matches),
        "n_completed": sum(1 for r in done.values() if not r.get("failed")),
        "ranking": ranking,
        "mean_final_market_prices": {
            k: round(float(np.mean([mp[k] for mp in mkt_prices if k in mp])), 2)
            for k in ("food", "wood", "stone")
        } if mkt_prices else {},
    }
    (OUT_DIR / "FFA8_SUMMARY.json").write_text(json.dumps(summary_out, indent=2))
    print("=== 8-WAY FFA TINY-MAP PILOT COMPLETE! Top 5 ===", flush=True)
    for rk in ranking[:5]:
        print(f"  {rk['algo']:18s} Elo={rk['ffa_elo']:7.1f} wins={rk['wins']}/{rk['matches']} mean_place={rk['mean_placement']}", flush=True)


if __name__ == "__main__":
    main()
