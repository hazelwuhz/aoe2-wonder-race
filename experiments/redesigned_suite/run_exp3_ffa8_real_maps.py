#!/usr/bin/env python3
"""Experiment 3 (Round 1): 8-Player FFA Tournament on Real 8-Player Tiny Scenario Editor Maps.

For each collected real 8-player Tiny FFA map in named_map_cache_8p_tiny_real.json.gz:
  - Chooses a random civilization (from the 10 engine civilizations, deterministically seeded).
  - Schedules balanced 8-player pods across the available distinct algorithms (1v1v1v1v1v1v1v1).
  - Logs Wonder completion times, Market buy/sell volumes, final Market prices,
    villager_deaths, and destroyed_enemy_unit_cost (measuring anti-cooperative behavior).
  - 100% resumable via exp3_ffa8_real_matches.jsonl.
"""
from __future__ import annotations

import gzip
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(r"C:\Users\hongz\.gemini\antigravity\scratch\aoe2-wonder-race-main")
sys.path.insert(0, str(REPO / "experiments"))
import common_splits as cs  # noqa: E402

CACHE_8P_GZ = REPO / "experiments" / "redesigned_suite" / "named_map_cache_8p_tiny_real.json.gz"
CACHE_8P_JSON = REPO / "experiments" / "_caches" / "named_map_cache_8p_tiny_real.json"
OUT_DIR = REPO / "experiments" / "redesigned_suite" / "exp3_ffa8_real_maps"
MATCH_JSONL = OUT_DIR / "exp3_ffa8_real_matches.jsonl"
STAGE3_AGENTS = REPO / "experiments" / "stage3_ffa8_market_impact" / "agents"


def ensure_8p_cache() -> list[str]:
    CACHE_8P_JSON.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(CACHE_8P_GZ, "rt", encoding="utf-8") as f:
        data = json.load(f)
    CACHE_8P_JSON.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    maps = sorted(k for k, v in data["8"].items() if v.get("n_players_found", 0) == 8)
    print(f"[Exp 3] Unpacked {len(maps)} verified 8-player real maps -> {CACHE_8P_JSON.name}", flush=True)
    return maps


def load_agents() -> list[dict]:
    agents = []
    for vp in sorted(STAGE3_AGENTS.glob("*.vec")):
        agents.append({"slug": vp.stem, "type": "vec", "path": str(vp)})
    for jp in sorted(STAGE3_AGENTS.glob("ffa_rl_*.json")):
        agents.append({"slug": jp.stem.replace("ffa_rl_", ""), "type": "rl", "path": str(jp)})
    agents.append({"slug": "prior_checklist", "type": "prior", "path": ""})
    print(f"[Exp 3] Loaded {len(agents)} distinct agents for 8-player FFA", flush=True)
    return agents


def run_one_real_ffa(map_key: str, civ: str, pod_id: int, seat_agents: list[dict], tmp_dir: Path) -> dict:
    out_p = tmp_dir / f"{map_key.replace('#', '_')}_pod{pod_id}.json"
    env = os.environ.copy()
    env["AOE_REAL_MAP_CACHE"] = str(CACHE_8P_JSON)
    cmd = [
        str(REPO / "build_win_v2" / "aoe2sim_8p.exe"), "ffa",
        "--players", "8",
        "--map", map_key,
        "--civ", civ,
        "--seconds", "7200",
        "--rng", str(11000 + pod_id * 31 + abs(hash(map_key)) % 997),
        "--out", str(out_p),
    ]
    for s_idx, ag in enumerate(seat_agents, 1):
        cmd.extend([f"--p{s_idx}-type", ag["type"]])
        if ag["path"]:
            cmd.extend([f"--p{s_idx}-path", ag["path"]])

    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0 or not out_p.is_file():
        return {"map": map_key, "civ": civ, "pod_id": pod_id, "failed": True, "err": proc.stderr[-250:]}
    rec = json.loads(out_p.read_text(encoding="utf-8"))
    rec["map"] = map_key
    rec["pod_id"] = pod_id
    rec["agent_slugs"] = [a["slug"] for a in seat_agents]
    rec["proc_wall_s"] = round(time.time() - t0, 2)
    return rec


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    maps = ensure_8p_cache()
    agents = load_agents()
    rng = random.Random(20261202)

    done_keys: set[tuple[str, int]] = set()
    if MATCH_JSONL.is_file():
        for ln in MATCH_JSONL.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_keys.add((r["map"], int(r.get("pod_id", 0))))

    # Schedule 1 balanced 8-player pod per map (135 maps -> 135 matches, random civ per map)
    jobs = []
    for m_idx, m_key in enumerate(maps):
        civ = rng.choice(cs.CIVS_10)
        perm = agents[:]
        rng.shuffle(perm)
        seat_agents = perm[:8]
        if (m_key, 0) not in done_keys:
            jobs.append((m_key, civ, 0, seat_agents))

    print(f"[Exp 3] Running {len(jobs)} real-map 8-player FFA matches (2 workers alongside Exp 1/2)...", flush=True)
    ok_cnt = 0
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_one_real_ffa, mk, cv, pid, sa, tmp_dir): (mk, cv) for mk, cv, pid, sa in jobs}
        for fut in as_completed(futs):
            rec = fut.result()
            with MATCH_JSONL.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if not rec.get("failed"):
                ok_cnt += 1
                deaths = sum(s.get("villager_deaths", 0) for s in rec.get("seats", []))
                wood_p = rec.get("market_final_prices", {}).get("wood", "?")
                print(
                    f"  [Exp 3 {ok_cnt:3d}/{len(jobs)}] {rec['map']:24s} ({rec['civ']:7s}) | "
                    f"end={rec['end_time']/60.0:5.1f}m | wood_p={wood_p} | vil_deaths={deaths} | wall={rec['proc_wall_s']:.1f}s",
                    flush=True,
                )
            else:
                print(f"  [Exp 3 FAIL] {rec['map']} ({rec['civ']}): {rec.get('err', '')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
