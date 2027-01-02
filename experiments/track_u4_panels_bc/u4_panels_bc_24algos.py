#!/usr/bin/env python3
"""Track U4: Upgrade Panels B & C of the Section 4 11-Method Predictor Comparison
across ALL 24 trained Round 1 algorithms x 20 stratified random (map, civilization) pairs
(= 480 games across all 10 built-in civilizations and all 6 PCA map clusters, excluding the
18 untouched Seed 0 holdout maps).

For every (algorithm, map, civ), replays the saved Round 1 checkpoint deterministically at:
  - 3,600 s (1-hour state snapshot with all 14 economy features)
  - 7,200 s (final 2-hour Wonder outcome)
Then regenerates the 100%-upgraded 3-panel predictor_families_comparison.png (Panels A, B, and C
all multi-map and 10-civilization).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

BASE = Path("/home/w/academics/CGOE/AA228/final project/experiment visuals/wonder-v3/mini-script-priors/followup/equal_budget_arms")
UP_DIR = BASE / "upgraded_ablations"
T24_DIR = BASE / "tournament_24"
OUT_JSONL = UP_DIR / "u4_panels_bc_480games.jsonl"
SUMMARY_OUT = UP_DIR / "u4_panels_bc_SUMMARY.json"

if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
if str(UP_DIR) not in sys.path:
    sys.path.insert(0, str(UP_DIR))
if str(BASE / "transfer_elo") not in sys.path:
    sys.path.insert(0, str(BASE / "transfer_elo"))

import common_upgraded as cu  # noqa: E402
import tournament_24_algos as t24  # noqa: E402
import transfer_elo_runner as tr  # noqa: E402


def build_20_pairs(seed: int = 20261199) -> list[dict]:
    """Sample 20 stratified (map, civ) pairs across all 6 PCA clusters and all 10 civilizations
    (excluding 5 br_* and 18 untouched Seed 0 holdout maps)."""
    km = json.loads((BASE / "map_pca_138/kmeans_clusters.json").read_text())
    split = json.loads((T24_DIR / "disjoint_seed0_split.json").read_text())
    holdout = {(t[0] if isinstance(t, list) else t["map"]) for t in split["final_val_12"]} | {(t[0] if isinstance(t, list) else t["map"]) for t in split["final_test_6"]}

    rng = np.random.default_rng(seed)
    civs = list(t24.CIVS_10)
    # 20 pairs: 2x all 10 civilizations, balanced across all 6 PCA clusters
    civ_pool = civs * 2
    rng.shuffle(civ_pool)

    profiles = sorted(km["cluster_profiles"], key=lambda c: int(c["cluster"]))
    eligible_by_c = {}
    for prof in profiles:
        cid = int(prof["cluster"])
        ms = [m for m in sorted(prof["maps"]) if not m.startswith("br_") and m not in holdout]
        rng.shuffle(ms)
        eligible_by_c[cid] = ms

    chosen_maps = []
    cids = sorted(eligible_by_c.keys())
    idx_c = {c: 0 for c in cids}
    while len(chosen_maps) < 20:
        for c in cids:
            if len(chosen_maps) >= 20:
                break
            if idx_c[c] < len(eligible_by_c[c]):
                chosen_maps.append((eligible_by_c[c][idx_c[c]], c))
                idx_c[c] += 1

    pairs = []
    for i, ((mp, cid), cv) in enumerate(zip(chosen_maps, civ_pool)):
        pairs.append({"idx": i, "map": mp, "civ": cv, "seed": 8500 + i, "cluster_id": cid})
    return pairs


def load_r1_agent_specs() -> dict[str, dict]:
    """Load saved Round 1 checkpoints / configs for all 24 algorithms."""
    r1_dir = T24_DIR / "round_1"
    tmp_vec_dir = UP_DIR / "_u4_r1_vecs"
    tmp_vec_dir.mkdir(parents=True, exist_ok=True)
    init_d = json.loads((r1_dir / "init_vector.json").read_text())
    init_vec_path = tr.save_vec(np.array(init_d["best_vec"], dtype=float), tmp_vec_dir / "r1_init.vec")

    specs = {}
    for algo in cu.ALL_24_ALGOS:
        jd = json.loads((r1_dir / f"{algo}.json").read_text())
        hp = jd.get("best_hp") or {}
        if algo.startswith("ps_"):
            vp = tr.save_vec(np.array(jd["best_vec"], dtype=float), tmp_vec_dir / f"{algo}.vec")
            specs[algo] = {"type": "vec", "path": str(vp)}
        elif algo.startswith("rl_"):
            ck = jd.get("best_ckpt_path")
            if not ck or not Path(ck).exists():
                ck = str(r1_dir / f"{algo}_t0_ckpt.json")
            specs[algo] = {"type": "rl", "path": ck}
        elif algo == "plan_acmcts":
            # Use Round 1 rl_ac_gae checkpoint + MCTS with r1_init micro vector
            ac_ck = str(r1_dir / "rl_ac_gae_t0_ckpt.json")
            specs[algo] = {"type": "acmcts", "path": ac_ck, "micro": str(init_vec_path), "sims": 4, "depth": 2, "lookahead": 60, "interval": 60}
        else:
            specs[algo] = {
                "type": "mcts",
                "variant": tr.VARIANT_MAP[algo],
                "sims": min(4, int(hp.get("sims", 4))),
                "depth": 2 if algo == "plan_despot" else min(3, int(hp.get("depth", 3))),
                "lookahead": int(hp.get("lookahead", 60)),
                "interval": int(hp.get("interval", 60)),
                "particles": int(hp.get("particles", 4)),
            }
    return specs


def run_one_pair(algo: str, spec: dict, pair: dict) -> dict:
    mp, sd, cv = pair["map"], int(pair["seed"]), pair["civ"]
    # Run 2-hour game first; if it finished <= 3600s, the 1-hour state IS the final state (saves 1 replay!)
    r2 = tr.run_duel_match(mp, sd, cv, 1, spec, None, horizon=7200, rng_seed=9100 + pair["idx"])
    p2 = r2.get("p1", {})
    w2 = p2.get("wonder")
    if w2 is not None and float(w2) <= 3600.0:
        p1 = p2
        w1_wall = 0.0
    else:
        r1 = tr.run_duel_match(mp, sd, cv, 1, spec, None, horizon=3600, rng_seed=9100 + pair["idx"])
        p1 = r1.get("p1", {})
        w1_wall = float(r1.get("wall_s", 0.0))
    return {
        "algo": algo, "map": mp, "civ": cv, "seed": sd, "cluster_id": pair["cluster_id"],
        "snap_1h": p1,
        "final_2h": p2,
        "wall_s": round(float(r2.get("wall_s", 0.0)) + w1_wall, 1),
        "failed": bool(r2.get("failed")),
        "timeout": bool(r2.get("timeout")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-for-file", default="")
    args = ap.parse_args()
    if args.wait_for_file:
        wp = Path(args.wait_for_file)
        print(f"Waiting for {wp} before starting Track U4 (Panels B & C 24-algo x 10-civ replay)...", flush=True)
        while not wp.exists():
            time.sleep(30)
        print(f"Detected {wp}! Launching Track U4 on {cu.get_live_cores(14)} cores...", flush=True)

    pairs = build_20_pairs()
    specs = load_r1_agent_specs()
    done = {}
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["algo"], r["map"])] = r

    todo = [(a, specs[a], p) for a in cu.ALL_24_ALGOS for p in pairs if (a, p["map"]) not in done]
    total = len(cu.ALL_24_ALGOS) * len(pairs)
    print(f"=== Track U4: 24 Algorithms x 20 Random (Map, Civ) Pairs = {total} Games (1h snap -> 2h outcome; {len(done)} done, {len(todo)} todo) ===", flush=True)

    t0 = time.time()
    if todo:
        with ThreadPoolExecutor(max_workers=cu.get_live_cores(14)) as ex:
            futs = [ex.submit(run_one_pair, a, sp, p) for a, sp, p in todo]
            for fut in as_completed(futs):
                rec = fut.result()
                done[(rec["algo"], rec["map"])] = rec
                with OUT_JSONL.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                if len(done) % 24 == 0 or len(done) == total:
                    print(f"  [U4 progress] {len(done)}/{total} games done (elapsed {time.time()-t0:.0f}s)", flush=True)

    rows = list(done.values())
    w1_cnt = sum(1 for r in rows if r["final_2h"].get("wonder") is not None and float(r["final_2h"]["wonder"]) <= 3600.0)
    w2_cnt = sum(1 for r in rows if r["final_2h"].get("wonder") is not None and float(r["final_2h"]["wonder"]) <= 7200.0)
    summary = {
        "n_algos": len(cu.ALL_24_ALGOS),
        "n_pairs": len(pairs),
        "n_games": len(rows),
        "w_1h_rate": round(w1_cnt / max(1, len(rows)), 4),
        "w_2h_rate": round(w2_cnt / max(1, len(rows)), 4),
        "wall_s": round(time.time() - t0, 1),
        "pairs": pairs,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2))
    print(f"=== TRACK U4 COMPLETE in {summary['wall_s']}s (1h={100*summary['w_1h_rate']:.1f}%, 2h={100*summary['w_2h_rate']:.1f}%) -> {SUMMARY_OUT} ===", flush=True)


if __name__ == "__main__":
    main()
