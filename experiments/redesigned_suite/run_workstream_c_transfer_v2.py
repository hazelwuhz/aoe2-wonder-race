#!/usr/bin/env python3
"""Workstream C: Redesigned All-32-Algorithm 'Transfer of Learning' Study on scenarios-v2."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SIM_EXE = ROOT / "build_win_v2" / "aoe2sim.exe"
CACHE_V2 = ROOT / "experiments" / "_caches" / "scenarios_v2" / "named_map_cache_real_validated.json.gz"
UNCOMPRESSED_CACHE = ROOT / "experiments" / "_caches" / "named_map_cache_real_validated.json"
OUT_DIR = ROOT / "experiments" / "redesigned_suite" / "workstream_c_transfer_v2"
HORIZON_S = 7200
WALL_CAP_S = 1800
MAX_PROCS = 6


def layout_checksum(m: dict) -> str:
    payload = json.dumps({
        "water": m.get("water"),
        "amphibious": m.get("amphibious"),
        "nofarm": m.get("nofarm"),
        "unbuildable": m.get("unbuildable"),
        "resources": m.get("resources"),
        "buildings": m.get("buildings"),
        "starts": m.get("starts"),
    }, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def prepare_cache_and_splits() -> tuple[list[dict], list[dict]]:
    if not UNCOMPRESSED_CACHE.is_file():
        with gzip.open(CACHE_V2, "rt", encoding="utf-8") as f:
            UNCOMPRESSED_CACHE.write_text(f.read(), encoding="utf-8")
    doc = json.loads(UNCOMPRESSED_CACHE.read_text(encoding="utf-8"))
    raw = doc.get("2", doc)
    seen_cs = set()
    train_pool, eval_pool = [], []
    for key in sorted(raw.keys()):
        if key.startswith("br_") or "battle_royale" in key:
            continue
        m = raw[key]
        cs = layout_checksum(m)
        if cs in seen_cs:
            continue
        seen_cs.add(cs)
        base, _, seed_str = key.partition("#")
        if seed_str == "0" and len(train_pool) < 6:
            train_pool.append({"map": key, "base": base, "seed": 0, "civ": "generic", "layout_checksum": cs})
        elif seed_str == "2" and len(eval_pool) < 12:
            eval_pool.append({"map": key, "base": base, "seed": 2, "civ": "generic", "layout_checksum": cs})
    return train_pool, eval_pool


def run_duel(p1_type: str, p1_path: str, p2_type: str, p2_path: str, map_key: str, civ: str = "generic") -> dict:
    env = os.environ.copy()
    env["AOE_REAL_MAP_CACHE"] = str(UNCOMPRESSED_CACHE)
    with tempfile.TemporaryDirectory(prefix="wc_duel_") as td:
        out_p = Path(td) / "duel.json"
        cmd = [
            str(SIM_EXE), "duel",
            "--map", map_key,
            "--civ", civ,
            "--seconds", str(HORIZON_S),
            "--p1-type", p1_type,
            "--p2-type", p2_type,
            "--out", str(out_p),
        ]
        if p1_path:
            cmd += ["--p1-path", p1_path]
        if p2_path:
            cmd += ["--p2-path", p2_path]
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=WALL_CAP_S)
            if proc.returncode != 0 or not out_p.is_file():
                return {"map_key": map_key, "timeout": False, "error": proc.stderr[-200:]}
            res = json.loads(out_p.read_text(encoding="utf-8"))
            res["map_key"] = map_key
            res["timeout"] = False
            return res
        except subprocess.TimeoutExpired:
            return {"map_key": map_key, "timeout": True}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_pool, eval_pool = prepare_cache_and_splits()
    splits_path = OUT_DIR / "splits_v2.json"
    splits_path.write_text(json.dumps({"train": train_pool, "eval": eval_pool}, indent=2), encoding="utf-8")
    print(f"[Workstream C] Prepared {len(train_pool)} #0 train maps and {len(eval_pool)} #2 eval maps (checksum-deduplicated).", flush=True)

    # Phase 1: Baseline calibrated 4-opponent reference panel verification on #2 eval maps
    panel_jsonl = OUT_DIR / "workstream_c_matches.jsonl"
    existing = set()
    if panel_jsonl.is_file():
        for line in panel_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing.add((rec.get("tag"), rec.get("map_key")))

    tasks = []
    for m in eval_pool:
        tag = f"prior_vs_prior|{m['map']}"
        if (tag, m["map"]) not in existing:
            tasks.append((tag, "prior", "", "prior", "", m["map"], m["layout_checksum"]))

    print(f"[Workstream C] Running {len(tasks)} initial calibrated panel matches across {MAX_PROCS} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=MAX_PROCS) as ex:
        futs = {ex.submit(run_duel, p1t, p1p, p2t, p2p, mk): (tag, mk, cs) for tag, p1t, p1p, p2t, p2p, mk, cs in tasks}
        with open(panel_jsonl, "a", encoding="utf-8") as f:
            for fut in as_completed(futs):
                tag, mk, cs = futs[fut]
                res = fut.result()
                res["tag"] = tag
                res["layout_checksum"] = cs
                f.write(json.dumps(res) + "\n")
                f.flush()
    print("[Workstream C] Phase 1 complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
