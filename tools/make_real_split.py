"""Train/test split on the saved real samples (19 Nov 2026). Same 8 train / 12 test maps as split_v11.json; train = train maps at real seeds 0 and 1
(16 games), test = test maps at real seeds 2-5 (48 games). Civs by a fixed rng. Writes results_v11/split_real.json."""
import json, os, random
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_v11")
s = json.load(open(os.path.join(R, "split_v11.json")))
cache = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "aoe2_revised", "data", "named_map_cache_real.json")))["1"]
CIVS = ["generic", "britons", "franks", "mongols", "chinese", "celts", "goths", "aztecs", "huns", "khmer"]
rng = random.Random(1119)
have = lambda m, k: f"{m}#{k}" in cache
train = [{"map": f"{m}#{k}", "seed": 7100 + k, "civ": rng.choice(CIVS)} for m in s["train_maps"] for k in (0, 1) if have(m, k)]
test = [{"map": f"{m}#{k}", "seed": 7200 + k, "civ": rng.choice(CIVS)} for m in s["test_maps"] for k in (2, 3, 4, 5) if have(m, k)]
screen = train[:6]
json.dump({"train": train, "test": test, "screen": screen, "train_maps": s["train_maps"], "test_maps": s["test_maps"]}, open(os.path.join(R, "split_real.json"), "w"), indent=1)
print(len(train), "train,", len(test), "test")
