"""Per-civilization sensitivity (17 Nov 2026): do parameters stop mattering when a civilization makes them irrelevant?
House parameters for the Huns (no houses), farm-layout parameters for the Khmer (farmers drop food in place, no age buildings).
Each parameter moved up and down by 10% of its range (at least one step) from the start vector; played on the 6 generator test
seeds of split_v11 under Huns, Khmer and Britons (control). Effect = larger |change| in mean fitness. Engine build_v11x."""
import json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
os.environ.setdefault("AOE_BIN", os.path.join(ROOT, "build_v11x", "aoe2sim"))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import search_driver as sd
BIN = os.environ["AOE_BIN"]
PARAMS = {"house_margin": 4, "house_lead": 78, "max_houses": 114, "tc_farm_radius": 59, "mill_farm_radius": 60, "farm_max_distance": 61,
          "age_farm_cap": 43, "farm_at": 15, "farm_count": 16, "age_food_fraction": 48, "feudal_villager_count": 0}
split = json.load(open(os.path.join(ROOT, "results_v11", "split_v11.json")))
seeds = [t["seed"] for t in split["test"] if t["map"] == "gen"]
civs = ["huns", "khmer", "britons"]
tasks = [{"map": "gen", "seed": s, "civ": c} for c in civs for s in seeds]
x0 = np.array([float(v) for v in open(os.path.join(ROOT, "results_v11", "vectors", "start.vec")).read().split()])
u0 = sd.to_unit(x0)
vecs, meta = [x0], [None]
for name, i in PARAMS.items():
    d = max(0.1, (1.0 / (sd.HI[i] - sd.LO[i])) if sd.ISINT[i] else 0.0)
    for sgn in (1, -1):
        u = u0.copy(); u[i] = np.clip(u0[i] + sgn * d, 0, 1)
        vecs.append(sd.from_unit(u)); meta.append((name, sgn))
tmp = os.path.join(ROOT, "results_v11", "civsens"); os.makedirs(tmp, exist_ok=True)
vf, of = os.path.join(tmp, "vecs.txt"), os.path.join(tmp, "out.jsonl")
open(vf, "w").write("\n".join(" ".join(repr(float(a)) for a in v) for v in vecs) + "\n")
spec = ",".join(f"gen@{t['seed']}:{t['civ']}" for t in tasks)
subprocess.run([BIN, "evalvecs", "--vectors", vf, "--tasks", spec, "--seconds", "3600", "--threads", sys.argv[1] if len(sys.argv) > 1 else "4",
                "--reach", "fixed", "--out", of], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
F = np.zeros((len(vecs), len(tasks)))
for l in open(of):
    r = json.loads(l); F[r["cand"], r["task"]] = r["game"]["fitness"]
out = {"seeds": seeds, "base": {}, "effects": {}}
for ci, c in enumerate(civs):
    cols = [k for k, t in enumerate(tasks) if t["civ"] == c]
    base = F[0, cols].mean(); out["base"][c] = base
    for name in PARAMS:
        ups = [k for k, m in enumerate(meta) if m and m[0] == name]
        ch = [F[k, cols].mean() - base for k in ups]
        out["effects"].setdefault(name, {})[c] = max(ch, key=abs)
json.dump(out, open(os.path.join(ROOT, "results_v11", "civ_sensitivity.json"), "w"), indent=1)
print("base", {c: round(v, 3) for c, v in out["base"].items()})
for name, d in out["effects"].items():
    print(f"  {name:22s} " + "  ".join(f"{c} {v:+.3f}" for c, v in d.items()))
