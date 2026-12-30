#!/usr/bin/env python3
"""v16 rules, game by game (17 Nov 2026 night). Reads the files of results_v11/run_v16d.sh (build_v16d: v16 source with the
N24 fix, so every game is independent of the batch it runs in):
  - 50 benchmark games (tasks50.txt) x the start and all-fixes vectors, per variant, against the same build with every v16 rule
    off (v16d_off_50.jsonl); also v15's own batch against that baseline (what the N24 fix changed) and the baseline at 4 vs 8 threads;
  - the two best v15 vectors (top-8 hill climbing from all fixes, seeds 5 and 6) on the 42 split games (30 test + 12 train),
    per variant, against the same vectors with every v16 rule off (v16d_best_off_42.jsonl).
(The first runs, run_v16m.sh / run_v16u.sh on builds without the N24 fix, are superseded.)
Paired mean difference of censored Wonder time in seconds (no Wonder = 3,600 s; negative = faster; before 22 Dec
2026 this was the old fitness score F) +/- SE over games, Wonders before -> after with gained/lost lists, Wonder-time change on games that
finish in both, sign test on games whose Wonder outcome changed. Writes results_v11/v16_ab.json.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(os.path.dirname(HERE), "results_v11")
sys.path.insert(0, HERE)
import wonder_score as ws  # noqa: E402


def T(g):
    """Censored Wonder time of a 1-hour game (3,600 s when no Wonder); lower is better."""
    return ws.censored_time(g, 3600.0)


def same_game(a, b):
    return all(a.get(k) == b.get(k) for k in ("wonder", "end_time", "age", "gathered"))


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return None
    out = {}
    for line in open(p):
        r = json.loads(line)
        out[(r["cand"], r["task"])] = r["game"]
    return out


def sign_p(g, l):
    n = g + l
    if n == 0:
        return None
    k = min(g, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(base, new, cand, test_only=None):
    keys = sorted(k for k in base if k[0] == cand and (test_only is None or k[1] < test_only))
    d = [T(new[k]) - T(base[k]) for k in keys]
    m = sum(d) / len(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1)) / math.sqrt(len(d))
    won = lambda g: g.get("wonder") is not None and g["wonder"] >= 0
    gained = [f"{base[k]['map']} {base[k]['seed']}" for k in keys if won(new[k]) and not won(base[k])]
    lost = [f"{base[k]['map']} {base[k]['seed']}" for k in keys if won(base[k]) and not won(new[k])]
    both = [new[k]["wonder"] - base[k]["wonder"] for k in keys if won(new[k]) and won(base[k])]
    return {"games": len(keys), "T_before": sum(T(base[k]) for k in keys) / len(keys), "T_after": sum(T(new[k]) for k in keys) / len(keys),
            "dT": m, "se": se, "W_before": sum(won(base[k]) for k in keys), "W_after": sum(won(new[k]) for k in keys),
            "gained": gained, "lost": lost, "sign_p": sign_p(len(gained), len(lost)),
            "wonder_dt": sum(both) / len(both) if both else None, "wonder_n": len(both),
            "better": sum(1 for x in d if x < -1e-9), "worse": sum(1 for x in d if x > 1e-9)}


def probes(games, key):
    return sum(g.get("probes", {}).get(key, 0) for g in games.values())


def identical(a, b):
    return sum(1 for k in a if k in b and same_game(a[k], b[k]))


def main():
    out = {"bench50": {}, "best42": {}, "n24": {}}
    v15 = load("v15_50.jsonl")
    base = load("v16d_off_50.jsonl")  # build_v16d (N24 fix), every v16 rule off
    if base and v15:
        # what the N24 fix changed: v15's own batch against the deterministic build with the v16 rules off
        out["n24"]["v15_vs_fixed_identical"] = identical(v15, base)
        out["n24"]["v15_vs_fixed_changed"] = [f"{v15[k]['map']} {v15[k]['seed']} ({'start' if k[0] == 0 else 'all fixes'}): "
                                              f"{T(v15[k]):.0f}s -> {T(base[k]):.0f}s"
                                              for k in sorted(v15) if k in base and not same_game(v15[k], base[k])]
        for c, nm in ((0, "start"), (1, "fixes")):
            out["n24"][nm] = compare(v15, base, c)
    t8 = load("v16d_off_50_t8.jsonl")
    if base and t8:
        out["n24"]["threads4_vs_threads8_identical"] = identical(base, t8)
    for f, lab in (("v16d_M_50.jsonl", "M: need-based market"), ("v16d_U_50.jsonl", "U: unstick"), ("v16d_C_50.jsonl", "C: satellite camps"),
                   ("v16d_UM_50.jsonl", "U + M"), ("v16d_UMC_50.jsonl", "U + M + C")):
        g = load(f)
        if not g or not base:
            continue
        row = {"label": lab, "file": f, "identical": identical(base, g)}
        for c, nm in ((0, "start"), (1, "fixes")):
            row[nm] = compare(base, g, c)
        row["market_buys"] = sum(ok for gg in g.values() for k, (_, ok) in gg.get("commands", {}).items()
                                 if k in ("market:buy_stone", "market:buy_wood"))
        row["unstuck"] = probes(g, "v16_unstuck")
        row["camps"] = sum(v for gg in g.values() for k, v in gg.get("probes", {}).items() if k.startswith("v16_satellite"))
        out["bench50"][f] = row
    off = load("v16d_best_off_42.jsonl")
    for f, lab in (("v16d_best_M_42.jsonl", "M"), ("v16d_best_U_42.jsonl", "U"), ("v16d_best_UM_42.jsonl", "U + M"), ("v16d_best_UMC_42.jsonl", "U + M + C")):
        g = load(f)
        if not g or not off:
            continue
        row = {"label": lab, "file": f}
        for c, nm in ((0, "s5"), (1, "s6")):
            row[nm + "_test"] = compare(off, g, c, test_only=30)
            row[nm + "_all42"] = compare(off, g, c)
        out["best42"][f] = row
    # Stay rule (18 Nov 2026, run_v16s.sh), against engine v16's defaults (U + M on, = the v16d U + M files).
    um50, um42 = load("v16d_UM_50.jsonl"), load("v16d_best_UM_42.jsonl")
    s_off, s_on, s_b = load("v16s_off_50.jsonl"), load("v16s_on_50.jsonl"), load("v16s_best_on_42.jsonl")
    st = {}
    if um50 and s_off:
        st["parity_identical"] = identical(um50, s_off)
    if um50 and s_on:
        st["bench50"] = {nm: compare(um50, s_on, c) for c, nm in ((0, "start"), (1, "fixes"))}
        st["bench50_identical"] = identical(um50, s_on)
    if um42 and s_b:
        st["best42"] = {nm + suf: compare(um42, s_b, c, test_only=30 if suf == "_test" else None)
                        for c, nm in ((0, "s5"), (1, "s6")) for suf in ("_test", "_all42")}
    out["stay"] = st
    json.dump(out, open(os.path.join(R, "v16_ab.json"), "w"), indent=1)
    if st:
        print("STAY:", {k: (v if not isinstance(v, dict) else {kk: (round(vv['dT']), round(vv['se']), vv['W_before'], vv['W_after'], vv['gained'], vv['lost'])
                                                                    for kk, vv in v.items()}) for k, v in st.items()})
    print("N24:", {k: v for k, v in out["n24"].items() if k not in ("start", "fixes")})
    for f, r in out["bench50"].items():
        print(f"{r['label']:44s} identical {r['identical']:3d}  start {r['start']['dT']:+.0f}s±{r['start']['se']:.0f} W {r['start']['W_before']}->{r['start']['W_after']} "
              f"(+{len(r['start']['gained'])}/-{len(r['start']['lost'])})  fixes {r['fixes']['dT']:+.0f}s±{r['fixes']['se']:.0f} W {r['fixes']['W_before']}->{r['fixes']['W_after']} "
              f"(+{len(r['fixes']['gained'])}/-{len(r['fixes']['lost'])})")
    for f, r in out["best42"].items():
        for nm in ("s5", "s6"):
            t = r[nm + "_test"]
            print(f"best {nm} {r['label']:10s} test {t['dT']:+.0f}s±{t['se']:.0f} W {t['W_before']}->{t['W_after']} gained {t['gained']} lost {t['lost']}")


if __name__ == "__main__":
    main()
