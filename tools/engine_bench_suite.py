#!/usr/bin/env python3
"""Run the issue #189 engine benchmark matrix and summarize it.

Every case plays the same editor map with the same seed and controllers at several seat counts.
The 2- and 4-seat versions of a map are cut from its 8-seat editor export by keeping seats 1..N
(their starts and buildings) and Gaia, so the terrain, resources and positions of the remaining
seats are identical across seat counts. No seat is invented. These cut-down maps are benchmark
fixtures only, not authentic 2- or 4-player exports.

Outputs in --out:
  derived_cache.json   the cut-down cache the runs read (AOE_REAL_MAP_CACHE)
  runs.jsonl           one engine_bench record per run
  checks.jsonl         profile-on/off state digest comparisons, one per case
  summary.md           tables: speed, latency, phase shares, counters, frames
  cost_vs_population.csv (+ .png when matplotlib is installed)

Example:
  python3 tools/engine_bench_suite.py --bench build/engine_bench \\
      --cache named_map_cache_8p_tiny_real.json.gz --out bench_out
"""
import argparse
import csv
import gzip
import json
import os
import statistics
import subprocess
import sys
from collections import defaultdict

DEFAULT_MAPS = [
    ("open", "acclivity#1"),      # open land, no walls, no water starts
    ("walled", "fortress#0"),     # every seat inside its own stone walls and gates
    ("transport", "graupel#0"),   # every seat starts with a transport ship
]


def load_cache(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return json.load(f)


def cut_seats(entry, n):
    """Keep seats 1..n and Gaia from an 8-seat editor entry."""
    out = dict(entry)
    out["starts"] = [s for s in entry.get("starts", []) if int(s[0]) <= n]
    out["buildings"] = [b for b in entry.get("buildings", []) if int(b[4]) == 0 or int(b[4]) <= n]
    if "player_starting_units" in entry:
        out["player_starting_units"] = {k: v for k, v in entry["player_starting_units"].items() if int(k) <= n}
    if "n_players_found" in entry:
        out["n_players_found"] = n
    missing = [p for p in range(1, n + 1) if not any(int(s[0]) == p for s in out["starts"])
               and not any(b[1] == "town_center" and int(b[4]) == p for b in out["buildings"])]
    if missing:
        raise SystemExit(f"map has no start for seats {missing}; refusing to invent one")
    return out


def derive_cache(source, maps, seat_counts):
    eight = source.get("8")
    if eight is None:
        raise SystemExit("cache has no 8-seat table")
    derived = {}
    for n in seat_counts:
        table = {}
        for _, key in maps:
            if key not in eight:
                raise SystemExit(f"{key} is not in the 8-seat cache")
            table[key] = eight[key] if n == 8 else cut_seats(eight[key], n)
        derived[str(n)] = table
    return derived


def run(cmd, env):
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        record = {"end_reason": "error", "error": proc.stderr.strip()[-500:]}
    if proc.returncode != 0 and "error" not in record:
        record["error"] = proc.stderr.strip()[-500:]
    return record


def fmt(x, digits=2):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def summarize(records, checks, out_dir):
    groups = defaultdict(list)
    for r in records:
        groups[(r.get("mode"), r.get("case"), r.get("players"))].append(r)
    lines = ["# Engine benchmark (issue #189)", ""]
    hosts = {json.dumps(r.get("host"), sort_keys=True) for r in records if r.get("host")}
    for h in sorted(hosts):
        h = json.loads(h)
        lines.append(f"Host: {h.get('cpu')}, compiler {h.get('compiler')}, build {h.get('build')}.")
    lines.append("")
    lines.append("Medians over repeats. Speed is game seconds per wall second for the game loop only (map loading "
                 "excluded). Decision is all seats' controllers; step is Simulation::step.")
    lines.append("")

    headless = sorted(k for k in groups if k[0] == "headless")
    if headless:
        lines += ["## Headless", "",
                  "| case | seats | runs | end | game s/wall s (min-max) | step median / p95 ms | decision median / p95 ms "
                  "| decision share | final pop | peak MiB | same digest |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for key in headless:
            rs = [r for r in groups[key] if "step" in r]
            if not rs:
                lines.append(f"| {key[1]} | {key[2]} | 0 | error: {groups[key][0].get('error', '')[:60]} |||||||")
                continue
            speeds = [r["game_seconds_per_wall_second"] for r in rs]
            step_med = statistics.median(r["step"]["median_ms"] for r in rs)
            step_p95 = statistics.median(r["step"]["p95_ms"] for r in rs)
            dec_med = statistics.median(r["decision"]["median_ms"] for r in rs)
            dec_p95 = statistics.median(r["decision"]["p95_ms"] for r in rs)
            share = statistics.median(r["decision"]["total_s"] / max(1e-12, r["decision"]["total_s"] + r["step"]["total_s"])
                                      for r in rs)
            peak = max(r["memory_kib"]["peak"] for r in rs) / 1024
            same = len({r["state_sha256"] for r in rs}) == 1
            ends = ",".join(sorted({r["end_reason"] for r in rs}))
            lines.append(f"| {key[1]} | {key[2]} | {len(rs)} | {ends} | {statistics.median(speeds):.0f} "
                         f"({min(speeds):.0f}-{max(speeds):.0f}) | {step_med:.3f} / {step_p95:.3f} | "
                         f"{dec_med:.3f} / {dec_p95:.3f} | {share:.0%} | {rs[0]['final']['population']} | {peak:.0f} | "
                         f"{'yes' if same else 'NO'} |")
        lines += ["", "### Where step time goes (share of Simulation::step, median run)", ""]
        phases = None
        for key in headless:
            rs = [r for r in groups[key] if "phases_s" in r]
            if rs:
                phases = list(rs[0]["phases_s"].keys())
                break
        if phases:
            lines.append("| case | seats | " + " | ".join(phases) + " | largest |")
            lines.append("|---|---|" + "---|" * (len(phases) + 1))
            for key in headless:
                rs = [r for r in groups[key] if "phases_s" in r]
                if not rs:
                    continue
                rs.sort(key=lambda r: r["wall_s"])
                r = rs[len(rs) // 2]
                total = sum(r["phases_s"].values()) or 1e-12
                shares = {p: r["phases_s"][p] / total for p in phases}
                top = max(shares, key=shares.get)
                lines.append(f"| {key[1]} | {key[2]} | " + " | ".join(f"{shares[p]:.0%}" for p in phases) + f" | {top} |")
        lines += ["", "### Engine counters per game second (median run, step only)", ""]
        cols = ["path_requests", "path_region_rejects", "path_expansions", "path_cap_hits", "nearby_queries",
                "nearby_checks", "separation_pairs", "fog_sources"]
        lines.append("| case | seats | " + " | ".join(cols) + " | decision path_requests |")
        lines.append("|---|---|" + "---|" * (len(cols) + 1))
        for key in headless:
            rs = [r for r in groups[key] if "step_counters" in r]
            if not rs:
                continue
            rs.sort(key=lambda r: r["wall_s"])
            r = rs[len(rs) // 2]
            g = max(r["game_s"], 1e-9)
            lines.append(f"| {key[1]} | {key[2]} | " + " | ".join(fmt(r["step_counters"][c] / g, 1) for c in cols)
                         + f" | {fmt(r['decision_counters']['path_requests'] / g, 1)} |")

    live = sorted(k for k in groups if k[0] == "live")
    if live:
        lines += ["", "## Live frames (the C ABI the viewers use)", "",
                  "| case | seats | runs | game s/wall s | step median / p95 ms | frame build+copy median / p95 ms "
                  "| frame KiB mean / max | replay MiB raw / zlib |",
                  "|---|---|---|---|---|---|---|---|"]
        for key in live:
            rs = [r for r in groups[key] if "frame" in r]
            if not rs:
                lines.append(f"| {key[1]} | {key[2]} | 0 | error: {groups[key][0].get('error', '')[:60]} |||||")
                continue
            speeds = [r["game_seconds_per_wall_second"] for r in rs]
            r = sorted(rs, key=lambda x: x["wall_s"])[len(rs) // 2]
            lines.append(f"| {key[1]} | {key[2]} | {len(rs)} | {statistics.median(speeds):.0f} | "
                         f"{r['step']['median_ms']:.3f} / {r['step']['p95_ms']:.3f} | "
                         f"{r['frame']['median_ms']:.3f} / {r['frame']['p95_ms']:.3f} | "
                         f"{r['frame_bytes_mean'] / 1024:.1f} / {r['frame_bytes_max'] / 1024:.1f} | "
                         f"{r['replay_bytes'] / 2**20:.1f} / {r['replay_zlib_bytes'] / 2**20:.2f} |")

    if checks:
        lines += ["", "## Timing does not change the game", ""]
        for c in checks:
            lines.append(f"- {c['case']} at {c['players']} seats: {c.get('check', 'error')}"
                         + (f" ({c.get('error')})" if c.get("error") else ""))
    timeouts = [r for r in records if r.get("end_reason") == "wall_limit"]
    if timeouts:
        lines += ["", "## Wall-clock timeouts (computer limits, not game outcomes)", ""]
        for r in timeouts:
            lines.append(f"- {r['case']} {r['players']} seats {r['mode']}: stopped at game time "
                         f"{r.get('timeout_state', {}).get('game_time')}")
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    rows = []
    for r in records:
        if r.get("mode") != "headless" or "samples" not in r:
            continue
        for s in r["samples"]:
            if s["ticks"]:
                rows.append({"case": r["case"], "players": r["players"], "repeat": r["repeat"], "t": s["t"],
                             "population": s["population"], "villagers": s["villagers"], "units": s["units"],
                             "step_ms_per_tick": 1e3 * s["step_s"] / s["ticks"],
                             "decision_ms_per_tick": 1e3 * s["decision_s"] / s["ticks"],
                             "path_requests": s["path_requests"], "path_expansions": s["path_expansions"]})
    if rows:
        path = os.path.join(out_dir, "cost_vs_population.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
        markers = {"open": "o", "walled": "s", "transport": "^"}
        for (case, players), pts in sorted(_group(rows).items()):
            pts = [p for p in pts if p["repeat"] == 0]
            label = f"{case}, {players} seats"
            m = markers.get(case, "o")
            axes[0].plot([p["population"] for p in pts], [p["step_ms_per_tick"] for p in pts], m, ms=3, label=label)
            axes[1].plot([p["population"] for p in pts], [p["decision_ms_per_tick"] for p in pts], m, ms=3, label=label)
        axes[0].set_title("Engine step")
        axes[1].set_title("Controllers (all seats)")
        for ax in axes:
            ax.set_xlabel("total population on the map")
            ax.set_ylabel("wall ms per 0.5 s tick (30 s buckets)")
            ax.grid(alpha=0.3)
        axes[1].legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "cost_vs_population.png"), dpi=130)


def _group(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["case"], r["players"])].append(r)
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="engine_bench binary")
    ap.add_argument("--cache", required=True, help="8-seat editor cache (.json or .json.gz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", nargs="*", help="case=key pairs, default: " + " ".join(f"{c}={k}" for c, k in DEFAULT_MAPS))
    ap.add_argument("--players", default="2,4,8")
    ap.add_argument("--seconds", type=float, default=1200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--policy", default="boom")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--modes", default="headless,live")
    ap.add_argument("--wall-limit", type=float, default=600)
    ap.add_argument("--mechanics", help="mechanics.json (default: the path compiled into engine_bench)")
    ap.add_argument("--summarize-only", action="store_true", help="rebuild summary.md from existing runs.jsonl")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    runs_path = os.path.join(args.out, "runs.jsonl")
    checks_path = os.path.join(args.out, "checks.jsonl")
    if args.summarize_only:
        records = [json.loads(l) for l in open(runs_path)]
        checks = [json.loads(l) for l in open(checks_path)] if os.path.exists(checks_path) else []
        summarize(records, checks, args.out)
        return 0

    maps = [tuple(m.split("=", 1)) for m in args.maps] if args.maps else DEFAULT_MAPS
    seats = [int(x) for x in args.players.split(",")]
    derived = derive_cache(load_cache(args.cache), maps, seats)
    cache_path = os.path.join(args.out, "derived_cache.json")
    with open(cache_path, "w") as f:
        json.dump(derived, f)
    env = dict(os.environ, AOE_REAL_MAP_CACHE=os.path.abspath(cache_path))
    base = [args.bench, "--seconds", str(args.seconds), "--seed", str(args.seed), "--policy", args.policy,
            "--wall-limit", str(args.wall_limit)]
    if args.mechanics:
        base += ["--mechanics", args.mechanics]

    records, checks = [], []
    with open(runs_path, "w") as runs, open(checks_path, "w") as chk:
        for case, key in maps:
            for n in seats:
                c = run(base + ["--map", key, "--players", str(n), "--check"], env)
                c.update(case=case, players=n, map=key)
                checks.append(c)
                chk.write(json.dumps(c) + "\n")
                for mode in args.modes.split(","):
                    for rep in range(args.repeats):
                        r = run(base + ["--map", key, "--players", str(n), "--mode", mode, "--label", f"{case}/{n}/{rep}"],
                                env)
                        r.update(case=case, repeat=rep, players=n, mode=mode, map=key)
                        records.append(r)
                        runs.write(json.dumps(r) + "\n")
                        runs.flush()
                        print(f"{case:9s} {n} seats {mode:8s} rep {rep}: {r.get('end_reason')} "
                              f"{fmt(r.get('game_seconds_per_wall_second'), 0)} game s/wall s", file=sys.stderr)
    summarize(records, checks, args.out)
    print(os.path.join(args.out, "summary.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
