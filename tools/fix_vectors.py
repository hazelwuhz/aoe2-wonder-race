"""Vectors for the v6 stall-fix test (16 Nov 2026): the start vector, each new parameter on alone,
and all on (age_bank 2 = bank for Castle and Imperial). Writes one vector per line."""
import subprocess, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
x0 = [float(v) for v in subprocess.run([os.path.join(ROOT, "build_v6", "aoe2sim"), "startvec"], capture_output=True, text=True, check=True).stdout.split()]
assert len(x0) == 108, len(x0)
names = ["start", "wonder_reserve", "age_bank", "market_gold_floor", "prospect_needed", "farm_when_no_food", "all_fixes"]
vals = {103: 1, 104: 2, 105: 1, 106: 1, 107: 1}
rows = [x0]
for i, v in vals.items():
    x = x0[:]; x[i] = v; rows.append(x)
x = x0[:]
for i, v in vals.items():
    x[i] = v
rows.append(x)
open(sys.argv[1], "w").write("\n".join(" ".join(repr(v) for v in r) for r in rows) + "\n")
open(sys.argv[1] + ".names", "w").write("\n".join(names) + "\n")
