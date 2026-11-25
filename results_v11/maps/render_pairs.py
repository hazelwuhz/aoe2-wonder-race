"""Before/after map images (17 Nov 2026): the cache every benchmark used until 17 Nov (named_map_cache.json, written
16 Nov 00:30, before the forest fix) vs the v12 cache (forest fix, land origins, mine shapes, DE berry ids,
min_distance_to_players for global objects, no wreck transport). 1-player maps, as the engine loads them."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import map_image as mi  # noqa: E402
DATA = os.path.join(ROOT, "..", "aoe2_revised", "data")
caches = {"old": json.load(open(os.path.join(DATA, "named_map_cache.json")))["1"],
          "v12": json.load(open(os.path.join(DATA, "named_map_cache_v12.json")))["1"]}
MAPS = ["pilgrims", "dorothea_quarry", "alpine_lakes", "shipwreck", "migration", "pacific_islands", "socotra", "graupel", "border_dispute", "crater"]
for key in MAPS:
    for tag, c in caches.items():
        e = c[key]
        fr = {"t": 0, "age": "dark", "stock": [0, 0, 0, 0], "explored": None, "region": None,
              "resources": [[r[1], r[2], r[3], 1] for r in e["resources"]],
              "buildings": [[b[1], b[2], b[3], b[5], b[6], b[4], 1.0] for b in e["buildings"]], "villagers": [], "units": []}
        dump = {"map": key, "seed": "-", "civ": "-", "width": 120, "height": 120, "water": e["water"]}
        out = os.path.join(HERE, f"{key}_{tag}.png")
        mi.render_frame(dump, fr, out)
        print("wrote", out)
