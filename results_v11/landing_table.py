"""Landings per map (17 Nov 2026), engine v11 (build_v11x), all-fixes vector, game seed 7000.
Landing 0 = the start: resources reachable on foot from the starting villagers' walkable region (trees counted only at a forest
edge, i.e. with an open neighbour, as the landing check does). Landings 1, 2, ... = each unload logged by the policy (first-Town-Center
landing or ferry unload), with the resources the landing check counted from that drop point. Ferry checks that found nowhere to go
are counted separately."""
import json, os, subprocess, sys, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build_v11x", "aoe2sim")
VEC = os.path.join(ROOT, "results_v11", "vectors", "all_fixes.vec")
tmp = sys.argv[1]
games = {}
for l in open(os.path.join(ROOT, "results_v11", "v11_final50.jsonl")):
    r = json.loads(l)
    g = r["game"]
    if r["cand"] == 1 and g["seed"] == 7000:
        games[g["map"]] = g
out = {}
for m, g in sorted(games.items()):
    task = f"{m}@7000:{g['civ']}"
    dump = os.path.join(tmp, f"land0_{m}.json")
    subprocess.run([BIN, "dumpstate", "--tasks", task, "--vector", VEC, "--at", "0", "--reach", "fixed", "--out", dump], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    d = json.load(open(dump)); f = d["frames"][0]; W = d["width"]; reg = f["region"]
    vr = collections.Counter(reg[int(v[1] + 0.5) * W + int(v[0] + 0.5)] for v in f["villagers"])
    home = vr.most_common(1)[0][0] if vr else -1
    c = collections.Counter()
    for res in f["resources"]:
        x, y = int(round(res[1])), int(round(res[2]))
        nb = {reg[(y + dy) * W + x + dx] for dx in (-1, 0, 1) for dy in (-1, 0, 1) if 0 <= x + dx < W and 0 <= y + dy < W and (dx or dy)}
        if home in nb:
            k = res[0]
            c["trees" if k == "wood" else ("gold" if k == "gold" else ("stone" if k == "stone" else "food"))] += 1
    lands = [x for x in g["extra"].get("landings", []) if x["kind"] in (0, 2)]
    checks = sum(1 for x in g["extra"].get("landings", []) if x["kind"] == 1)
    out[m] = {"start": dict(c), "start_region_tiles": sum(1 for r in reg if r == home), "landings": lands, "ferry_checks": checks,
              "fitness": g["fitness"], "wonder": g.get("wonder")}
    print(f"{m:18s} start T{c['trees']:4d} G{c['gold']:3d} S{c['stone']:3d} F{c['food']:3d}  landings {len(lands)} checks {checks}  " +
          " | ".join(f"t{int(x['t'])} T{x['trees']} G{x['gold']} S{x['stone']} F{x['food']}" for x in lands[:3]))
json.dump(out, open(os.path.join(ROOT, "results_v11", "landing_table.json"), "w"), indent=1)
