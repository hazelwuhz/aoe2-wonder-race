"""Top-down images of a game state from `aoe2sim dumpstate`, or of a cached named map (16 Nov 2026).

  python3 tools/map_image.py state DUMP.json OUT_PREFIX [--region-of-idle]
      one PNG per dumped frame: OUT_PREFIX_t<seconds>.png
  python3 tools/map_image.py cache MAP_KEY OUT.png [--players 1]
      the map as the engine loads it from aoe2_revised/data/named_map_cache.json

Colours: water blue; land pale green (unexplored darker when a fog layer is given); trees dark
green; gold yellow; stone grey; berries magenta; sheep white; deer brown; boar black; fish cyan;
buildings outlined (Town Center red, Wonder gold, farms tan, others blue); villagers coloured by
task (idle red, exploring orange, wood green, gold yellow, stone grey, food pink, building blue).
Tiles of the walkable region an idle villager stands in can be tinted (--region-of-idle).
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

RES = {"wood": ("#1f5f2a", 9, "s"), "gold": ("#e8c21a", 14, "s"), "stone": ("#8d8d8d", 14, "s"), "berries": ("#c2185b", 12, "o"),
       "sheep": ("#ffffff", 14, "o"), "deer": ("#8d5a2b", 12, "o"), "boar": ("#111111", 16, "o"), "fish": ("#00bcd4", 10, "o"),
       "deep_fish": ("#00838f", 10, "o"), "farm": ("#c8a46a", 6, "s")}
VIL = {"idle": "#e53935", "explore": "#fb8c00", "wood": "#2e7d32", "gold": "#f9a825", "stone": "#616161", "build": "#1565c0", "ship": "#6a1b9a"}
FOOD = {"berries", "sheep", "deer", "boar", "farm", "fish", "deep_fish", "food"}


def draw(ax, W, H, water, explored=None, region=None, tint_region=None):
    img = np.zeros((H, W, 3))
    land = np.array([0.80, 0.88, 0.72])
    sea = np.array([0.36, 0.58, 0.84])
    for y in range(H):
        for x in range(W):
            i = y * W + x
            c = sea if water[i] == "1" else land
            if explored is not None and explored[i] == "0":
                c = c * 0.55
            if tint_region is not None and region is not None and region[i] == tint_region:
                c = c * 0.6 + np.array([1.0, 0.85, 0.3]) * 0.4
            img[y, x] = c
    ax.imshow(img, origin="upper", extent=(-0.5, W - 0.5, H - 0.5, -0.5), interpolation="nearest")


def render_frame(dump, fr, out, region_of_idle=False):
    W, H = dump["width"], dump["height"]
    fig, ax = plt.subplots(figsize=(9.5, 9.5), dpi=110)
    tint = None
    if region_of_idle:
        idle = [v for v in fr["villagers"] if v[2] == "idle" and v[3] == 1]
        if idle:
            x, y = int(round(idle[0][0])), int(round(idle[0][1]))
            if 0 <= x < W and 0 <= y < H:
                tint = fr["region"][y * W + x]
    draw(ax, W, H, dump["water"], fr.get("explored"), fr.get("region"), tint)
    for kind, (col, size, mk) in RES.items():
        pts = [(r[1], r[2]) for r in fr["resources"] if r[0] == kind]
        if pts and kind != "farm":
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, s=size, c=col, marker=mk, edgecolors="black" if kind in ("sheep", "gold", "stone") else "none", linewidths=0.3, zorder=3)
    for b in fr["buildings"]:
        kind, x, y, w, h, owner, prog = b
        col = {"town_center": "#d32f2f", "wonder": "#ffb300", "farm": "#c8a46a"}.get(kind, "#1565c0")
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), w, h, fill=kind == "farm", facecolor=col if kind == "farm" else "none", edgecolor=col,
                               linewidth=2 if kind in ("town_center", "wonder") else 1, alpha=1 if prog >= 1 else 0.5, zorder=4))
        if kind == "wonder":
            ax.text(x + w / 2 - 0.5, y - 1.2, f"Wonder {prog * 100:.0f}%", fontsize=8, ha="center", zorder=6)
    for v in fr["villagers"]:
        x, y, task, owner = v
        col = VIL.get(task, "#ec407a" if task in FOOD else "#424242")
        ax.scatter([x], [y], s=16, c=col, edgecolors="black", linewidths=0.4, zorder=5)
    for u in fr["units"]:
        kind, x, y, owner = u
        mk = {"transport_ship": "D", "fishing_ship": "^", "scout": "*"}.get(kind, "x")
        ax.scatter([x], [y], s=40 if kind != "scout" else 60, c="#6a1b9a" if "ship" in kind else "#000000", marker=mk, zorder=6)
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    ax.set_xticks(range(0, W, 20))
    ax.set_yticks(range(0, H, 20))
    tasks = {}
    for v in fr["villagers"]:
        k = v[2] if v[2] in VIL else ("food" if v[2] in FOOD else "other")
        tasks[k] = tasks.get(k, 0) + 1
    explored = fr["explored"].count("1") / len(fr["explored"]) if fr.get("explored") else 1
    t = fr["t"]
    title = (f"{dump['map']} seed {dump['seed']} ({dump['civ']})  t = {int(t) // 60}:{int(t) % 60:02d}  {fr['age']} age  "
             f"stock F/W/G/S {' / '.join(str(int(s)) for s in fr['stock'])}\n"
             f"villagers: " + ", ".join(f"{k} {n}" for k, n in sorted(tasks.items(), key=lambda kv: -kv[1])) + f"   explored {explored:.0%}")
    ax.set_title(title, fontsize=9)
    handles = [plt.Line2D([], [], marker=RES[k][2], color="w", markerfacecolor=RES[k][0], markeredgecolor="black", markersize=7, label=k)
               for k in ("wood", "gold", "stone", "berries", "sheep", "deer", "boar", "fish")]
    handles += [plt.Line2D([], [], marker="o", color="w", markerfacecolor=c, markeredgecolor="black", markersize=6, label=f"villager: {k}") for k, c in VIL.items()]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def render_cache(key, out, players=1):
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cache = json.load(open(os.path.join(here, "aoe2_revised", "data", "named_map_cache.json")))[str(players)][key]
    W = H = 120
    fr = {"t": 0, "age": "dark", "stock": [0, 0, 0, 0], "explored": None, "region": None,
          "resources": [[r[1], r[2], r[3], 1] for r in cache["resources"]],
          "buildings": [[b[1], b[2], b[3], b[5], b[6], b[4], 1.0] for b in cache["buildings"]], "villagers": [], "units": []}
    starts = cache["starts"]
    dump = {"map": key, "seed": "-", "civ": "-", "width": W, "height": H, "water": cache["water"]}
    render_frame(dump, fr, out)
    return starts


def main():
    if sys.argv[1] == "state":
        dump = json.load(open(sys.argv[2]))
        for fr in dump["frames"]:
            out = f"{sys.argv[3]}_t{int(fr['t'])}.png"
            render_frame(dump, fr, out, "--region-of-idle" in sys.argv)
            print("wrote", out)
    elif sys.argv[1] == "cache":
        p = int(sys.argv[sys.argv.index("--players") + 1]) if "--players" in sys.argv else 1
        render_cache(sys.argv[2], sys.argv[3], p)
        print("wrote", sys.argv[3])


if __name__ == "__main__":
    main()
