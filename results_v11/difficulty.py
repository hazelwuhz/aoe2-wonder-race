"""Difficulty per map (17 Nov 2026): every method's final vector on the split_v11 test games (and the full training games), from
results_v11/search/*/games.jsonl (tags 'test:final' and 'trainfull:final') and bench (start vector, all fixes).
Difficulty = 1 - mean over methods of min(F, 1) (0 = every method finishes the Wonder, 1 = nothing done); also the share of
(method, game) pairs that finish the Wonder, and the best method on that map."""
import json, glob, os, collections, statistics as st
R = os.path.dirname(os.path.abspath(__file__))
rows = collections.defaultdict(list)  # (map) -> [(method, seed, civ, F, wonder)]
for gj in glob.glob(os.path.join(R, "search", "*", "games.jsonl")):
    method = os.path.basename(os.path.dirname(gj))
    for l in open(gj):
        r = json.loads(l)
        tag = r.get("tag", "")
        if method == "bench":
            if tag in ("bench:test", "bench:train"):
                m = "start vector" if r["cand"] == 0 else "all fixes"
                rows[r["map"]].append((m, r["seed"], r["civ"], r["fitness"], r.get("wonder")))
        elif tag in ("test:final", "trainfull:final"):
            rows[r["map"]].append((method, r["seed"], r["civ"], r["fitness"], r.get("wonder")))
out = []
for m, rs in rows.items():
    per_method = collections.defaultdict(list)
    for meth, s, c, f, w in rs:
        per_method[meth].append((f, w))
    score = st.mean(min(f, 1.0) for _, _, _, f, _ in rs)
    wr = sum(1 for *_, w in rs if w is not None) / len(rs)
    best = max(per_method.items(), key=lambda kv: st.mean(f for f, _ in kv[1]))
    out.append({"map": m, "games": len(rs), "methods": len(per_method), "difficulty": 1 - score, "wonder_share": wr,
                "best_method": best[0], "best_F": st.mean(f for f, _ in best[1])})
out.sort(key=lambda d: -d["difficulty"])
json.dump(out, open(os.path.join(R, "difficulty.json"), "w"), indent=1)
for d in out:
    print(f"{d['map']:18s} difficulty {d['difficulty']:.2f}  Wonder share {d['wonder_share']:.2f}  ({d['games']} games, {d['methods']} methods)  best {d['best_method']} {d['best_F']:.3f}")
