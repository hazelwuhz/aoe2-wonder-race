"""Build results_v5/site/index.html: the v5 results (16 Nov 2026) on top, the v4 page below.
Re-run after any v5 job finishes; sections whose data is missing say so."""
from __future__ import annotations

import datetime
import glob
import html
import json
import os
import re
import shutil
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R5 = os.path.join(ROOT, "results_v5")
R4 = os.path.join(ROOT, "results_v4")
SITE = os.path.join(R5, "site")
sys.path.insert(0, HERE)
import build_report_html as v4  # noqa: E402

E = html.escape
f = v4.f
table = v4.table
AGE = {"dark": 0, "feudal": 1, "castle": 2, "imperial": 3}
AGE_NAME = ["Dark", "Feudal", "Castle", "Imperial"]


def load(path, default=None):
    try:
        return json.load(open(path))
    except Exception:
        return default


def jsonl(path):
    out = []
    try:
        for line in open(path):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except FileNotFoundError:
        pass
    return out


def pending(msg="Still running; this section fills in when the job finishes."):
    return f'<p class="pending">{E(msg)}</p>'


def mapname(k):
    return "Generator" if k == "gen" else k.replace("_", " ").title()


def wonder_of(g):
    w = g.get("wonder")
    return None if w is None or w < 0 else w


def objectives(games):
    if not games:
        return None
    w = [wonder_of(g) for g in games if wonder_of(g) is not None]
    age = lambda g: AGE.get(g["age"], g["age"] if isinstance(g["age"], int) else 0)
    return {"n": len(games), "fitness": st.mean(g["fitness"] for g in games), "wonder_rate": len(w) / len(games),
            "wonder_time": st.mean(w) if w else None, "castle": st.mean(age(g) >= 2 for g in games),
            "imperial": st.mean(age(g) >= 3 for g in games), "feudal": st.mean(age(g) >= 1 for g in games)}


def xy_chart(series, title, xlabel, ylabel, ref=None, ref_label="", yfmt="{:.2f}"):
    """Lines over a numeric x. series: (label, [(x, y)], cls)."""
    pts = [p for _, s, _ in series for p in s]
    if not pts:
        return ""
    W, H, l, r, t, b = 760, 300, 56, 190, 14, 44
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts] + ([ref] if ref is not None else [])
    x0, x1 = min(xs), max(xs) or 1
    lo, hi = min(ys), max(ys)
    pad = (hi - lo) * 0.08 or 0.05
    lo, hi = lo - pad, hi + pad
    sx = lambda x: l + (W - l - r) * ((x - x0) / ((x1 - x0) or 1))
    sy = lambda y: t + (H - t - b) * (1 - (y - lo) / (hi - lo))
    o = [f'<figure class="chart"><figcaption>{E(title)}</figcaption><div class="scroll"><svg viewBox="0 0 {W} {H}" role="img" aria-label="{E(title)}">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        o.append(f'<line x1="{l}" x2="{W - r}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" class="grid"/><text x="{l - 6}" y="{sy(v) + 4:.1f}" class="tick" text-anchor="end">{E(yfmt.format(v))}</text>')
    for k in range(5):
        x = x0 + (x1 - x0) * k / 4
        o.append(f'<text x="{sx(x):.1f}" y="{H - 24}" class="tick" text-anchor="middle">{x:,.0f}</text>')
    o.append(f'<text x="{(l + W - r) / 2:.0f}" y="{H - 6}" class="tick" text-anchor="middle">{E(xlabel)}</text>')
    o.append(f'<text x="12" y="{t + 4}" class="tick">{E(ylabel)}</text>')
    if ref is not None:
        o.append(f'<line x1="{l}" x2="{W - r}" y1="{sy(ref):.1f}" y2="{sy(ref):.1f}" class="ref"/><text x="{W - r + 8}" y="{sy(ref) + 4:.1f}" class="tick">{E(ref_label)}</text>')
    ends = []
    for lab, s, cls in series:
        if not s:
            continue
        p = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in s)
        o.append(f'<polyline points="{p}" class="line {cls}"><title>{E(lab)}</title></polyline>')
        for x, y in s:
            o.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" class="dot {cls}"><title>{E(lab)}: {yfmt.format(y)} at {x:,.0f}</title></circle>')
        ends.append([sy(s[-1][1]), lab, cls])
    ends.sort()
    for k in range(1, len(ends)):
        if ends[k][0] - ends[k - 1][0] < 13:
            ends[k][0] = ends[k - 1][0] + 13
    for y, lab, cls in ends:
        o.append(f'<text x="{W - r + 8}" y="{y + 4:.1f}" class="lab">{E(lab)}</text>')
    o.append("</svg></div></figure>")
    return "".join(o)


# --------------------------------------------------------------------------- sections
def sec_engine():
    a = {(g["map"], g["seed"]): g for g in (load(os.path.join(R4, "start_rand_1.json"), {}) or {}).get("games", [])}
    b = (load(os.path.join(R5, "start_rand_1.json"), {}) or {}).get("games", [])
    if not a or not b:
        return pending()
    val = (load(os.path.join(R5, "map_validation.json"), {}) or {}).get("maps", {})
    rows = []
    for g in b:
        o = a.get((g["map"], g["seed"]))
        if not o:
            continue
        flag = ""
        if g["map"] in val and not val[g["map"]]["p1"]["valid"]:
            flag = ' <span class="chip warn">short of ' + E(", ".join(val[g["map"]]["p1"]["short"])) + "</span>"
        if g["map"] == "pilgrims":
            flag += ' <span class="chip">regenerated</span>'
        out = lambda x: (f'Wonder {x["wonder"]:,.0f}' if x["wonder"] is not None else x["age"].title())
        d = g["fitness"] - o["fitness"]
        rows.append([E(mapname(g["map"]) + ("" if g["map"] != "gen" else f' {g["seed"]}')) + flag, E(g["civ"].title()), f'{o["fitness"]:.3f}', E(out(o)),
                     f'{g["fitness"]:.3f}', E(out(g)), ("+" if d > 1e-9 else "") + (f"{d:.3f}" if abs(d) > 1e-9 else "0")])
    ma = st.mean(x["fitness"] for x in a.values())
    mb = st.mean(x["fitness"] for x in b)
    wa = sum(x["wonder"] is not None for x in a.values())
    wb = sum(x["wonder"] is not None for x in b)
    return (f"<p>The start vector on the 25 games of split 1 (6 training, 19 test), v4 engine against v5. Mean fitness {ma:.3f} → {mb:.3f}; "
            f"Wonders {wa} → {wb}. Generator maps are unchanged; the named maps changed through the landing rule, the ferry, prospecting, "
            "two placement bugs and Pilgrims' regenerated map.</p>" +
            table(["Game", "Civ", "v4 fitness", "v4 result", "v5 fitness", "v5 result", "Change"], rows, "num"))


def sec_landing():
    r0, r1 = jsonl(os.path.join(R5, "landing_rule0.jsonl")), jsonl(os.path.join(R5, "landing_rule1.jsonl"))
    if not r0 or not r1:
        return pending()
    by = {}
    for rule, rows in ((0, r0), (1, r1)):
        for r in rows:
            g = r["game"]
            by.setdefault(g["map"], {}).setdefault(rule, []).append(g)
    out = []
    for m, d in by.items():
        cells = [E(mapname(m))]
        for rule in (0, 1):
            gs = d.get(rule, [])
            tc = [g["extra"]["tc_done"] for g in gs if g.get("extra", {}).get("tc_done", -1) >= 0]
            un = [g["extra"]["unloads"] for g in gs]
            ages = [AGE[g["age"]] for g in gs]
            cells += [f'{st.mean(g["fitness"] for g in gs):.3f}', (f"{st.mean(tc):,.0f}" if tc else "–") + (f' <span class="muted">({len(tc)}/{len(gs)})</span>' if len(tc) < len(gs) else ""),
                      f"{st.mean(un):.1f}", f'{sum(a >= 1 for a in ages)}/{len(gs)}']
        firsts = [l for g in d.get(1, []) for l in g.get("extra", {}).get("landings", [])[:1] if l.get("kind", 0) == 0]
        if firsts:
            cells.append(f'{st.mean(l["passed"] for l in firsts):.0f}/{st.mean(l["sampled"] for l in firsts):.0f} · '
                         f'{st.mean(l["trees"] for l in firsts):.0f} trees, {st.mean(l["gold"] for l in firsts):.0f} gold, {st.mean(l["stone"] for l in firsts):.0f} stone')
        else:
            cells.append('<span class="muted">starts on land</span>')
        out.append(cells)
    return ('<p>Start vector, 5 seeds per map (the seed changes the random draws, not the map). v4: the engine sails to the largest other landmass, '
            'lands at the shore nearest the ship, re-checks there and re-boards if the landing has under 20 reachable trees. v5: before sailing, 64 '
            'random drop-off points the ship can reach are drawn and the resource nodes reachable on foot from each are counted (the same reachability '
            'rule as the engine); the ship goes to the nearest point with at least 25 trees, 4 gold and 4 stone tiles and a Town Center site, and the '
            'party settles there. A start whose own land passes does not sail. Mid-game ferries use the same check and keep one destination; '
            'with nowhere worth going, nobody is ferried. The check counts nodes on the whole map, not only seen ones.</p>' +
            table(["Map", "v4 fitness", "v4 Town Center done (s)", "v4 unloads", "v4 Feudal", "v5 fitness", "v5 Town Center done (s)", "v5 unloads", "v5 Feudal",
                   "v5 first landing: passed/sampled · counts at the chosen point"], out, "num wide"))


def cmd_stats(rows):
    mins = sum(r["end_time"] for r in rows) / 60
    C = sum(v[0] for r in rows for v in r["commands"].values())
    O = sum(v[1] for r in rows for v in r["commands"].values())
    P = sum(v for r in rows for v in r.get("probes", {}).values())
    rej = {}
    for r in rows:
        for k, v in r.get("rejects", {}).items():
            rej[k] = rej.get(k, 0) + v
    return mins, C, O, P, rej


def sec_commands():
    v4rows = jsonl(os.path.join(R4, "datasets", "start_rand_1.jsonl"))
    acct = jsonl(os.path.join(R5, "datasets", "acct_check.jsonl"))
    v5rows = jsonl(os.path.join(R5, "datasets", "start_rand_1.jsonl"))
    if not (v4rows and acct and v5rows):
        return pending()
    m4, C4, O4, _, _ = cmd_stats(v4rows)
    ma, Ca, Oa, _, reja = cmd_stats(acct)
    m5, C5, O5, P5, rej5 = cmd_stats(v5rows)
    summ = [["v4 as reported", f"{C4 / m4:,.0f}", f"{O4 / m4:,.0f}", f"{O4 / C4:.0%}", "–"],
            ["v4 policy, each order counted once", f"{Ca / ma:,.0f}", f"{Oa / ma:,.0f}", f"{Oa / Ca:.0%}", "–"],
            ["v5 policy", f"{C5 / m5:,.0f}", f"{O5 / m5:,.0f}", f"{O5 / C5:.0%}", f"{P5 / m5:,.0f}"]]
    groups = {}
    for k, v in reja.items():
        key, why = k.split("|")
        groups.setdefault(why, [0, 0])[0] += v
    for k, v in rej5.items():
        key, why = k.split("|")
        groups.setdefault(why, [0, 0])[1] += v
    expl = {"none_known": "no node of that kind known yet (fog)", "slots_full": "every reachable known node already has its workers",
            "no_path": "A* found no path (node in reach by region but walled in)", "no_dropoff_path": "carrying, and no path to a drop-off",
            "unreachable": "every known node is in another walkable region (the reachability check)", "cost": "not enough resources",
            "researched": "already researched", "queued": "already queued", "no_shore": "transport has no other shore", "footprint": "site not free",
            "requires": "missing a required building", "age_locked": "needs a later age", "pop_cap": "population cap", "other": "other"}
    rr = sorted(groups.items(), key=lambda kv: -kv[1][0])
    rrows = [[E(w), E(expl.get(w, w)), f"{a / ma:.1f}", f"{b / m5:.1f}"] for w, (a, b) in rr if a / ma >= 0.5 or b / m5 >= 0.5]
    return (f'<p>Orders per game minute on the 25 split-1 games (the earlier page\'s 1,049 and 232 were the 19 test games only). v4 counted the engine\'s '
            'internal tries inside "gather nearest" as orders of their own (one order could count up to seven times), so both figures were inflated. '
            f'Counted once, the v4 policy sent {Ca / ma:,.0f} a minute and {Oa / Ca:.0%} were accepted. The reachability check did what it was meant to: only "unreachable" refusals come from it, '
            'and they are a small share. Most refusals were the same order resent every tick for an idle villager: no tree known yet, every gold slot '
            'taken, sheep across a lake, a farmer who cannot reach a drop-off. v5 skips orders the game would refuse for reasons a player can see '
            '(researched, queued, unaffordable), counts the failed tries of the idle-villager fallback chain (meat, then berries, then gold, ...) as '
            'probes rather than orders, filters unreachable sheep, and sends one villager to explore when nothing known is workable.</p>' +
            table(["Counting", "Orders / min", "Accepted / min", "Accepted", "Probes / min"], summ, "num") +
            "<h3>Refused orders by reason (per game minute)</h3>" +
            table(["Reason", "Meaning", "v4 policy", "v5 policy"], rrows, "num"))


def sec_diagnosis():
    import diagnose as dg
    runs = [("Start vector", "start_2h.jsonl", None), ("Prior checklist", "prior_2h.jsonl", None),
            ("Prior checklist + searched micro", "prior_micro_2h.jsonl", None), ("MCTS + searched micro (3 games)", "mcts_micro_2h.jsonl", None)]
    tk = load(os.path.join(R5, "tasks_rand1.json"), {})
    test_keys = {(t["map"], t["seed"]) for t in tk.get("test", [])}
    blocks, summary = [], []
    reasons_all = {}
    for name, fn, _ in runs:
        rows = jsonl(os.path.join(R5, "datasets", fn))
        rows = [r for r in rows if (r["map"], r["seed"]) in test_keys]
        if not rows:
            summary.append([E(name), pending("running").replace("<p", "<span").replace("</p>", "</span>"), "", "", ""])
            continue
        res = [dg.diagnose(g) for g in rows]
        h1 = sum(1 for g in rows if wonder_of(g) is not None and wonder_of(g) <= 3600)
        h2 = sum(1 for g in rows if wonder_of(g) is not None)
        late = [g for g in rows if wonder_of(g) is not None and wonder_of(g) > 3600]
        summary.append([E(name), str(len(rows)), str(h1), str(h2), ", ".join(f'{mapname(g["map"])} {wonder_of(g):,.0f} s' for g in late) or "none"])
        trs = []
        for g, r in sorted(zip(rows, res), key=lambda gr: (gr[1]["finished"], gr[1]["stage"])):
            reasons_all[r["reason"]] = reasons_all.get(r["reason"], 0) + 1
            times = ", ".join(f"{k} {v:,.0f}" for k, v in r["stage_times"].items() if k != "Dark")
            inc = r.get("income_per_min_last10", {})
            trs.append([E(mapname(g["map"]) + ("" if g["map"] != "gen" else f' {g["seed"]}')),
                        E(f'Wonder {r["wonder_time"]:,.0f} s' if r["finished"] else r["stage"]), E(r["reason"].replace("_", " ")), E(times),
                        f'{r["villagers_end"]} ({r["idle_end"]} idle)', E(" / ".join(str(x) for x in r["stock_end"])),
                        E(" / ".join(str(inc.get(k, "")) for k in ("food", "wood", "gold", "stone"))), f'{r["explored"]:.2f}'])
        blocks.append(f"<h3>{E(name)}</h3>" + table(["Game", "At 2 hours", "Blocked by", "Stages reached (s)", "Villagers at end", "Stock F/W/G/S",
                                                     "Income per min, last 10 min", "Explored"], trs, "num wide"))
    if not blocks:
        return pending()
    return ('<p>The same test games played to 7,200 s instead of 3,600 s. Each unfinished game is labelled by the first rule that holds over the stretch '
            'since its last stage: population capped most of the time; no tree known while villagers idle; over a quarter of villagers idle; the next '
            'stage\'s cost not in stock and the last 10 minutes\' income too slow to cover it within 20 minutes (starved); under 25 villagers; or, once '
            'the Wonder is placed, too few builders or too slow progress.</p>' +
            table(["Method", "Test games", "Wonders by 1 h", "Wonders by 2 h", "Finished only after 1 h"], summary, "num") + "".join(blocks))


def sec_plateau():
    start = 0.7644063318
    rows = []
    for fn in sorted(glob.glob(os.path.join(R4, "datasets", "rand_1_*.jsonl"))):
        data = jsonl(fn)
        groups = {}
        for r in data:
            groups.setdefault(tuple(round(x, 9) for x in r["vector"]), []).append(r["fitness"])
        fs = [sum(v) / 6 for v in groups.values() if len(v) == 6]
        if not fs:
            continue
        name = os.path.basename(fn)[:-6]
        rows.append([E(v4.label(name)), str(len(fs)), f"{st.mean(fs):.3f}", f"{max(fs):.3f}", str(sum(x > start + 1e-9 for x in fs))])
    return ('<p>Two reasons. First, the budget: each v4 learner had 32 candidates, 4 rounds of 8, each candidate played on the 6 training maps. '
            'The curve has five points, so "plateau" means no improvement in rounds 3 and 4. Second, almost every move of the build-order '
            '(macro) parameters makes the policy worse: with every one of the 103 parameters moved by about 4% of its range, the average '
            f'candidate scored 0.35–0.52 against the start vector\'s {start:.3f}, and none beat it. Moving only the 31 micro parameters, the average '
            'candidate scored 0.74–0.79 and up to 24 of 31 beat the start. Hill climbing keeps a move only if it beats the incumbent on the same 6 '
            'maps, so once the easy micro gains are taken, almost every new candidate is worse and the curve stops.</p>' +
            table(["v4 learner (split 1)", "Candidates", "Mean candidate fitness", "Best", "Beat the start vector"], rows, "num"))


def sec_rank():
    rk = load(os.path.join(R5, "rank.json"))
    if not rk:
        return pending()
    base = rk["base_mean"]
    co = rk["coords"]
    items = [(int(i), p) for i, p in co.items()]
    top = sorted(items, key=lambda ip: -ip[1]["gain"])[:12]
    worst = sorted(items, key=lambda ip: min(ip[1]["up"]["mean"], ip[1]["down"]["mean"]))[:10]
    inert = [ip for ip in items if ip[1]["sensitivity"] <= 1e-9]

    def row(i, p):
        return [str(i), E(p["name"]), "micro" if p["micro"] else "macro", f'{p["start"]:g}', f'{p["up"]["mean"] - base:+.3f}' + ("" if p["up"]["moved"] else " ·"),
                f'{p["down"]["mean"] - base:+.3f}' + ("" if p["down"]["moved"] else " ·"), f'{max(p["up"]["changed_tasks"], p["down"]["changed_tasks"])}/6']
    H = ["#", "Parameter", "Kind", "Start", "Up", "Down", "Maps changed"]
    return (f'<p>Each of the 103 parameters moved alone, up and down by 10% of its range (at least one step for integers), from the start vector, '
            f'each move played on the 6 training games (mean fitness {base:.3f}). {len(inert)} parameters change nothing on these maps in either '
            'direction. "·" marks a move clipped at the box edge.</p><h3>Largest one-sided gains</h3>' + table(H, [row(i, p) for i, p in top], "num") +
            "<h3>Most harmful moves</h3>" + table(H, [row(i, p) for i, p in worst], "num"))


def learner_runs():
    names = [("hill_micro_full", "Hill climb · micro 31 · full games"), ("hill_micro_surrogate{T}", "Hill climb · micro 31 · surrogate reward"),
             ("sgd_full_b4_k16", "Block SGD · top 16 in blocks of 4 · full games"), ("sgd_surrogate{T}_b4_k16", "Block SGD · top 16 · surrogate reward")]
    T = open(os.path.join(R5, "surrogate_T.txt")).read().strip() if os.path.exists(os.path.join(R5, "surrogate_T.txt")) else "1800"
    out = []
    for key, lab in names:
        d = load(os.path.join(R5, key.format(T=T) + ".json"))
        out.append((lab.replace("surrogate reward", f"surrogate reward (stop at {T} s)"), d))
    return out, T


def sec_learners():
    runs, T = learner_runs()
    if not any(d for _, d in runs):
        return pending()
    cls = ["s1", "s2", "s3", "s4"]
    series_te, series_tr, rows = [], [], []
    start_te = None
    for (lab, d), c in zip(runs, cls):
        if not d:
            rows.append([E(lab)] + ["running"] + [""] * 7)
            continue
        cur = d["curve"]
        start_te = start_te or cur[0]["test"]["fitness"]
        series_te.append((lab, [(p["fge"], p["test"]["fitness"]) for p in cur], c))
        series_tr.append((lab, [(p["fge"], p["train"]["fitness"]) for p in cur], c))
        last = cur[-1]
        steps = d.get("generations") or len(cur) - 1
        rows.append([E(lab), f'{d.get("fge", last["fge"]):.0f}', f'{d.get("cpu_s", last["cpu_s"]) / 3600:.1f}', str(steps),
                     f'{cur[0]["train"]["fitness"]:.3f} → {last["train"]["fitness"]:.3f}', f'{cur[0]["test"]["fitness"]:.3f} → {last["test"]["fitness"]:.3f}',
                     f(last["test"]["wonder_rate"], pct=True), f(last["test"]["castle_rate"], pct=True), f(last["test"]["imperial_rate"], pct=True)])
    return ('<p>Same budget for every learner: 384 full-game equivalents of training play (simulated game time ÷ 3,600 s; held-out evaluations not counted). '
            'Hill climbing: 8 moves per round around the incumbent, 4% of each range. Block SGD: the 16 top-ranked parameters cut into 4 blocks; a step '
            'estimates one block\'s gradient by central differences on a random minibatch of 3 of the 6 training games (the same games for + and −) '
            'and moves that block along it. Held-out evaluation: full 3,600 s games on the 12 fast test games, after every few rounds.</p>' +
            xy_chart(series_te, "Held-out fitness (12 fast test games) against training spent", "training full-game equivalents", "test fitness",
                     ref=start_te, ref_label="start vector") +
            xy_chart(series_tr, "Training fitness (all 6 training games, full games) against training spent", "training full-game equivalents", "train fitness") +
            table(["Learner", "Training FGE", "CPU hours (all games)", "Rounds / epochs", "Train fitness", "Test fitness", "Test Wonders", "Test Castle", "Test Imperial"],
                  rows, "num wide"))


def sec_perturb():
    p = load(os.path.join(R5, "perturb.json"))
    if not p or not p.get("sets"):
        return pending()
    names = {"k1": "1 random parameter", "k4": "4 random parameters", "k16": "16 random parameters", "micro": "micro set (31)", "macro": "macro set (72)", "all": "all 103"}
    rows = []
    for k, s in p["sets"].items():
        rows.append([E(names.get(k, k)), str(s["n"]), f'{s["mean_d_train"]:+.3f}', f'{s["sd_d_train"]:.3f}', f'{s["mean_d_test"]:+.3f}', f'{s["sd_d_test"]:.3f}',
                     "–" if s["corr_train_test"] is None else f'{s["corr_train_test"]:.2f}', f(s["p_train_up"], pct=True),
                     f(s["p_test_up_given_train_up"], pct=True) if s["p_test_up_given_train_up"] is not None else "–",
                     f'{s["mean_d_test_given_train_up"]:+.3f}' if s["mean_d_test_given_train_up"] is not None else "–", f(s["noop_share"], pct=True)])
    return (f'<p>Random moves of the hill climber\'s size (Gaussian, 4% of each range) applied to k parameters of the start vector, each scored on the 6 '
            f'training games and the 12 fast test games (start vector: train {p["base_train"]:.3f}, test {p["base_test"]:.3f}). A search keeps a move '
            'when training improves, so what matters is how often a training gain is also a test gain.</p>' +
            table(["Parameters moved", "Moves", "Δ train", "SD", "Δ test", "SD", "Corr(Δtrain, Δtest)", "Train improved", "…and test improved", "Δ test when train improved", "Changed nothing"],
                  rows, "num wide"))


def sec_surrogate():
    s = load(os.path.join(R5, "surrogate_report.json"))
    if not s:
        return pending()
    rows = []
    for T, r in sorted(s["by_T"].items(), key=lambda kv: int(kv[0])):
        for m in ("gbr", "random_forest"):
            x = r.get(m)
            if not x:
                continue
            rows.append([f"{int(T):,} s", "Gradient boosting" if m == "gbr" else "Random forest", f'{r["rows"]:,}', f'{x["r2"]:.2f}', f'{x["mae"]:.3f}',
                         f'{x["spearman_within_task_mean"]:.2f}' if x["spearman_within_task_mean"] is not None else "–",
                         f'{x["spearman_candidate_mean"]:.2f}' if x["spearman_candidate_mean"] is not None else "–"])
    T = open(os.path.join(R5, "surrogate_T.txt")).read().strip() if os.path.exists(os.path.join(R5, "surrogate_T.txt")) else "?"
    return (f'<p>The surrogate predicts a game\'s full-horizon fitness from its snapshot at T seconds (villagers, ages, resources gathered and in stock, '
            f'buildings, technologies, what villagers are doing, known resources left, plus which training game it is). It is fitted on the '
            f'{s["games"]:,} full training games of the parameter ranking and cross-validated with every game of a parameter vector held out together. '
            'For search the question is ranking: does the prediction order different vectors the way the real outcome does? "Within a game" is the '
            'Spearman correlation across vectors on the same training game; "candidate mean" ranks vectors by their mean over the 6 training games, '
            f'which is what the learners compare. The learners below used T = {E(T)} s, the earliest T with candidate-mean correlation ≥ 0.8.</p>' +
            table(["Stop at", "Model", "Games", "R²", "MAE (fitness)", "Spearman within a game", "Spearman, candidate mean"], rows, "num"))


def sec_ac():
    curves = [(lr, load(os.path.join(R5, f"ac_curve_lr{lr}.json"))) for lr in ("0.03", "0.3")]
    if not any(c for _, c in curves):
        return pending()
    series, rows = [], []
    prior_ref = None
    for (lr, c), cls in zip(curves, ["s1", "s2"]):
        if not c:
            continue
        pts = []
        for ck in c["checkpoints"]:
            o = objectives(ck["games"])
            dec = sum(g.get("decisions", 0) for g in ck["games"])
            dis = sum(g.get("disagree", 0) for g in ck["games"])
            if ck["episodes"] == 0:
                prior_ref = o["fitness"]
            pts.append((ck["episodes"], o["fitness"]))
            rows.append([f"{lr}", str(ck["episodes"]), f'{ck["train_wall_s"] / 60:.0f}', f'{o["fitness"]:.3f}', f(o["wonder_rate"], pct=True),
                         f(o["castle"], pct=True), f(o["imperial"], pct=True), f(dis / dec if dec else None, pct=True), f'{ck["w_norm"]:.2f}', f'{ck["beta"]:.2f}'])
        series.append((f"learning rate {lr}", pts, cls))
    return ('<p>Linear softmax actor over the 67 macro actions with a linear critic, trained by batch REINFORCE with the critic as baseline on the 6 '
            'training games (8 episodes per update, exploring by sampling), then played greedily on the 12 fast test games after 0, 32, 64, 128 and 256 '
            'episodes. The actor starts with a bias of 2 toward the prior checklist\'s action, so at 0 episodes it is the prior. "Differs from prior" is '
            'the share of decisions where the greedy actor chose something else.</p>' +
            xy_chart(series, "Held-out fitness of the greedy actor against training episodes", "training episodes", "test fitness",
                     ref=prior_ref, ref_label="prior checklist") +
            table(["Learning rate", "Episodes", "Training minutes (wall, 4 threads)", "Test fitness", "Wonders", "Castle", "Imperial", "Differs from prior", "|W|", "Prior bias"],
                  rows, "num"))


def sec_maps():
    v = load(os.path.join(R5, "map_validation.json"))
    if not v:
        return pending()
    need = v["thresholds"]
    rows = []
    for k, m in v["maps"].items():
        cells = [E(mapname(k)), E(m["class"])]
        for p in ("p1", "p2"):
            x = m[p]
            pl = x["players"][0]
            use = pl["with_boat"] if (not pl["ok_home"] and m["class"] in ("water", "nomad")) else pl["home"]
            where = "by boat" if use is pl["with_boat"] and not pl["ok_home"] else "home"
            status = ('<span class="chip warn">flagged</span> short of ' + E(", ".join(x["short"]))) if not x["valid"] else "valid"
            if x["regenerated"]:
                status += f' <span class="chip">regenerated, seed {x["seed_kept"]}</span>'
            cells += [status, f'{use["trees"]} / {use["gold"]} / {use["stone"]} / {use["food"]} <span class="muted">{where}</span>']
        rows.append(cells)
    return (f'<p>For each player: the resources on the same landmass as the start (trees inside forests count, since villagers cut their way in), and '
            f'for water and nomad maps, plus the best other landmass a transport can reach. Needed per player: {need["trees"]} trees, {need["gold"]} gold '
            f'tiles, {need["stone"]} stone tiles and {need["food"]} food sources, which is what the start vector\'s Wonder games gathered on average plus '
            '20%. A failing map was regenerated with up to 11 other generator seeds. Only Pilgrims (1 player) found a passing seed; seven maps fail with '
            'every seed and are flagged. They are not bad luck: our interpreter of the game\'s map scripts does not reproduce how those scripts place '
            'forests (and, on Pacific Islands, gold and stone), so every seed comes out short the same way. Flagged maps stay in the benchmark, marked.</p>' +
            table(["Map", "Class", "1 player", "Trees / gold / stone / food", "1v1", "Trees / gold / stone / food"], rows, "num wide"))


R6 = os.path.join(ROOT, "results_v6")


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def sec_value_stats():
    s = load(os.path.join(R5, "value_stats.json"))
    if not s:
        return pending()
    lab = dict(s["features"])
    lab["const"] = "intercept"
    blocks = []
    tnames = {"y_feudal": "Reaches Feudal (rows before Feudal)", "y_castle": "Reaches Castle (rows before Castle)",
              "y_imperial": "Reaches Imperial (rows before Imperial)", "y_wonder": "Completes the Wonder (all rows)"}
    diag_rows = []
    for t, name in tnames.items():
        r = s["classification"].get(t, {})
        if not r or r.get("skipped"):
            diag_rows.append([E(name), "–", "–", "–", "–", "–", "–", E(r.get("skipped", "missing") if r else "missing")])
            continue
        hl = r["hosmer_lemeshow"]
        maxvif = max(r["vif"].values()) if r["vif"] else None
        diag_rows.append([E(name), f'{r["rows"]:,} ({r["games"]:,} games)', f'{r["pseudo_r2_mcfadden"]:.3f}', f'{r["auc_in_sample"]:.3f}',
                          f'{r["auc_cv_by_game"]:.3f}' if r["auc_cv_by_game"] else "–", f'{r["brier"]:.3f}',
                          f'{hl["stat"]:.1f} (p {hl["p"]:.3f})', f"{maxvif:.1f}" if maxvif else "–"])
        rows = []
        for c in r["coefs"]:
            rows.append([E(lab.get(c["term"], c["term"])), f'{c["coef"]:+.3f}', f'{c["se"]:.3f}', f'[{c["ci_low"]:+.3f}, {c["ci_high"]:+.3f}]',
                         f'{c["odds_ratio"]:.2f} [{c["or_low"]:.2f}, {c["or_high"]:.2f}]', f'{c["p"]:.3g}{stars(c["p"])}', f'{r["vif"].get(c["term"], 0):.1f}' if c["term"] != "const" else ""])
        blocks.append(f"<h3>Logistic regression: {E(name)}</h3>" +
                      table(["Term (per SD; 0/1 terms per unit)", "Coef (log-odds)", "SE (cluster)", "95% CI", "Odds ratio [95% CI]", "p", "VIF"], rows, "num"))
    reg_rows, rblocks = [], []
    for k in ("A_drop_unfinished", "B_impute_unfinished"):
        r = s["regression"].get(k)
        if not r:
            continue
        reg_rows.append([E(r["name"]), f'{r["rows"]:,} ({r["games"]:,} games)', f'{r["r2"]:.3f} / {r["adj_r2"]:.3f}', f'{r["f"]:.0f} (p {r["f_p"]:.2g})',
                         f'{r["mae_in_sample"]:.0f} / {r["mae_cv_by_game"]:.0f}', f'{r["breusch_pagan"]["lm"]:.0f} (p {r["breusch_pagan"]["p"]:.2g})',
                         f'{r["jarque_bera"]["jb"]:.0f} (p {r["jarque_bera"]["p"]:.2g}; skew {r["jarque_bera"]["skew"]:.2f}, kurt {r["jarque_bera"]["kurtosis"]:.1f})',
                         f'{r["durbin_watson"]:.2f}', f'{r["condition_number"]:.0f}', f'{max(r["vif"].values()):.1f}', f'{r["cooks_over_4_over_n"]:,}'])
        rows = [[E(lab.get(c["term"], c["term"])), f'{c["coef"]:+.1f}', f'{c["se"]:.1f}', f'[{c["ci_low"]:+.1f}, {c["ci_high"]:+.1f}]', f'{c["p"]:.3g}{stars(c["p"])}']
                for c in r["coefs"]]
        rblocks.append(f"<h3>OLS, Wonder time (s): {E(r['name'])}</h3>" + table(["Term (per SD)", "Coef (s)", "SE (cluster)", "95% CI", "p"], rows, "num") +
                       resid_chart(r))
    imp_blocks = []
    for k, name in (("wonder_rf", "Random forest, completes the Wonder"), ("wonder_gbm", "Gradient boosting, completes the Wonder"),
                    ("time_rf", "Random forest, Wonder time (imputed)")):
        rows = [[E(x["feature"]), f'{x["perm_mean"]:.4f}', f'[{x["perm_ci_low"]:.4f}, {x["perm_ci_high"]:.4f}]', f'{x["impurity"]:.3f}'] for x in s["importance"].get(k, [])]
        unit = "drop in AUC" if "wonder_" in k else "rise in MAE (s)"
        imp_blocks.append(f"<h3>{E(name)}</h3>" + table(["Feature", f"Permutation importance ({unit})", "95% CI", "Impurity importance"], rows, "num"))
    return (f'<p>The models behind the value-model results, refitted in an interpretable form on the same {s["games"]:,} games ({s["rows"]:,} snapshots, one every '
            '600 s, v4 datasets). Continuous features are standardized, so a coefficient is the effect of one standard deviation; ages and technologies are 0/1. '
            'Snapshots of one game are not independent (Durbin–Watson below 1 confirms it), so standard errors are cluster-robust by game. '
            '* p < 0.05, ** p < 0.01, *** p < 0.001. The tree models use every feature (all buildings and technologies) and are ranked by permutation '
            'importance on held-out games (5 folds × 5 repeats).</p>' +
            "<h3>Classification diagnostics</h3>" +
            table(["Target", "Rows", "McFadden R²", "AUC in sample", "AUC, held-out games", "Brier", "Hosmer–Lemeshow χ² (p)", "Max VIF"], diag_rows, "num") +
            "".join(blocks) + "<h3>Regression diagnostics</h3>" +
            table(["Model", "Rows", "R² / adj. R²", "F", "MAE in sample / held-out games (s)", "Breusch–Pagan", "Jarque–Bera", "Durbin–Watson", "Condition no.",
                   "Max VIF", "Cook's D > 4/n"], reg_rows, "num wide") + "".join(rblocks) + "".join(imp_blocks))


def resid_chart(r):
    pts = r.get("resid_vs_fitted", [])
    if not pts:
        return ""
    W, H, l, b, t, rr = 380, 260, 50, 36, 12, 12

    def scatter(data, title, xl, yl):
        xs, ys = [p[0] for p in data], [p[1] for p in data]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        sx = lambda x: l + (W - l - rr) * (x - x0) / ((x1 - x0) or 1)
        sy = lambda y: t + (H - t - b) * (1 - (y - y0) / ((y1 - y0) or 1))
        o = [f'<figure class="chart" style="min-width:0"><figcaption>{E(title)}</figcaption><svg viewBox="0 0 {W} {H}" style="min-width:300px">']
        for k in range(5):
            yv = y0 + (y1 - y0) * k / 4
            o.append(f'<line x1="{l}" x2="{W - rr}" y1="{sy(yv):.1f}" y2="{sy(yv):.1f}" class="grid"/><text x="{l - 4}" y="{sy(yv) + 4:.1f}" class="tick" text-anchor="end">{yv:,.0f}</text>')
        o.append(f'<text x="{(l + W) / 2:.0f}" y="{H - 6}" class="tick" text-anchor="middle">{E(xl)}</text>')
        for x, y in data:
            o.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.2" class="dot s1" style="stroke-width:0;opacity:.55"/>')
        o.append("</svg></figure>")
        return "".join(o)
    a = scatter(pts, "Residual vs fitted (s), 400 random rows", "fitted Wonder time (s)", "residual")
    q = scatter(r.get("qq", []), "Normal QQ of standardized residuals", "theoretical quantile", "sample quantile")
    return f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px">{a}{q}</div>'


def sec_fixes():
    rows = jsonl(os.path.join(R6, "fixes.jsonl"))
    names_p = os.path.join(R6, "fix_vectors.txt.names")
    if not rows or not os.path.exists(names_p):
        return pending()
    names = open(names_p).read().split()
    tk = load(os.path.join(R6, "tasks_rand1.json"), {})
    ntr = len(tk.get("train", []))
    by = {}
    for r in rows:
        by.setdefault(r["cand"], {})[r["task"]] = r["game"]
    out = []
    expl = {"start": "start vector (all off)", "wonder_reserve": "keep the Wonder's wood, gold, stone in Imperial",
            "age_bank": "bank the next age's food and gold once its villager count is met (Castle, Imperial)",
            "market_gold_floor": "market buys never spend gold the next age or Wonder needs", "prospect_needed": "explore when gold or stone is needed and none is known",
            "farm_when_no_food": "farm at once when no natural food is known", "all_fixes": "all five on"}
    base = None
    for c in sorted(by):
        gs = [by[c][t] for t in sorted(by[c])]
        te = gs[ntr:]
        o = objectives(te)
        if c == 0:
            base = o
        named = [g for g in te if g["map"] != "gen"]
        on = objectives(named)
        out.append([E(names[c] if c < len(names) else str(c)), E(expl.get(names[c], "")), f'{o["fitness"]:.3f}', f'{sum(wonder_of(g) is not None for g in te)}/{len(te)}',
                    f(o["castle"], pct=True), f(o["imperial"], pct=True), f'{on["fitness"]:.3f}' if on else "–",
                    f'{o["fitness"] - base["fitness"]:+.3f}' if base else ""])
    return ('<p>The five new policy parameters (search coordinates 103–107; all 0 in the start vector, so v6 with them off plays exactly as v5), each '
            'switched on alone and all together, on the 19 held-out games of split 1. Each targets a stall cause from the 2-hour diagnosis. They are '
            'ordinary search coordinates, so the learners below can also tune them.</p>' +
            table(["Setting", "What it does", "Test fitness", "Test Wonders", "Castle", "Imperial", "Named maps only", "Δ vs start"], out, "num wide"))


def sec_civs():
    rows = jsonl(os.path.join(R6, "civs.jsonl"))
    names_p = os.path.join(R6, "fix_vectors.txt.names")
    if not rows or not os.path.exists(names_p):
        return pending()
    names = open(names_p).read().split()
    by = {}
    for r in rows:
        g = r["game"]
        by.setdefault(names[r["cand"]], {}).setdefault(g["civ"], []).append(g)
    out = []
    civs = ["generic", "britons", "franks", "mongols", "chinese", "celts", "goths", "aztecs", "huns", "khmer"]
    for vec in ("start", "all_fixes"):
        if vec not in by:
            continue
        cells = [E("start vector" if vec == "start" else "all five fixes on")]
        for c in civs:
            gs = by[vec].get(c, [])
            w = [wonder_of(g) for g in gs if wonder_of(g) is not None]
            cells.append((f"{st.mean(w):,.0f}" if w else "–") + ("" if len(w) == len(gs) else f' <span class="muted">({len(w)}/{len(gs)})</span>'))
        out.append(cells)
    return ('<p>Mean Wonder completion time (s) on the 3 generator test seeds under each civilization (completed/played if not all). Huns and Khmer '
            'are new: Huns need no houses and start with −100 wood; Khmer need no buildings to advance an age or unlock buildings, and their farmers '
            'deposit food where they stand (both from the installed game\'s civilization text). Neither bonus is something the policy was tuned for.</p>' +
            table(["Vector"] + [c.title() for c in civs], out, "num wide"))


def sec_horizons():
    tk = load(os.path.join(R6, "tasks_rand1.json"), {})
    test = {(t["map"], t["seed"]) for t in tk.get("test", [])}
    fast = {(t["map"], t["seed"]) for t in tk.get("test_fast", [])}
    runs = [("Start vector", [(1, os.path.join(R5, "datasets", "start_2h.jsonl"), 3600), (2, os.path.join(R5, "datasets", "start_2h.jsonl"), 7200),
                              (3, os.path.join(R6, "start_3h.jsonl"), 10800), (6, os.path.join(R6, "start_6h.jsonl"), 21600)], test),
            ("Prior checklist", [(1, os.path.join(R5, "datasets", "prior_2h.jsonl"), 3600), (2, os.path.join(R5, "datasets", "prior_2h.jsonl"), 7200),
                                 (3, os.path.join(R6, "prior_3h.jsonl"), 10800), (6, os.path.join(R6, "prior_6h.jsonl"), 21600)], fast),
            ("Prior checklist + searched micro", [(1, os.path.join(R5, "datasets", "prior_micro_2h.jsonl"), 3600), (2, os.path.join(R5, "datasets", "prior_micro_2h.jsonl"), 7200),
                                                  (3, os.path.join(R6, "prior_micro_3h.jsonl"), 10800), (6, os.path.join(R6, "prior_micro_6h.jsonl"), 21600)], fast)]
    rows = []
    for name, cols, keys in runs:
        cells = [E(name)]
        for hours, path, cut in cols:
            rs = [r for r in jsonl(path) if (r["map"], r["seed"]) in keys]
            if not rs:
                cells.append("running")
                continue
            n = sum(1 for r in rs if 0 <= r["wonder"] <= cut)
            cells.append(f"{n}/{len(rs)} ({n / len(rs):.0%})")
        rows.append(cells)
    return ('<p>Share of test games whose Wonder is finished by each cutoff (the same games: the 1-hour column reads the 2-hour games at 3,600 s). '
            'Going from 1 to 2 hours changed the planners substantially (4 → 7 of 12), so 3 and 6 hours were run too.</p>' +
            table(["Method", "1 hour", "2 hours", "3 hours", "6 hours"], rows, "num"))


def sec_random_starts():
    rows = []
    for m in ("hill", "cem", "spsa", "reinforce", "random"):
        cells = [E(v4.label(f"rand_1_all_{m}_mean").split(" ·")[0])]
        for k in (1, 2, 3):
            d = load(os.path.join(R6, f"rs_{m}_{k}.json"))
            if not d:
                cells.append("running")
                continue
            tr0 = st.mean(g["fitness"] for g in d["train"]["start"])
            tr1 = st.mean(g["fitness"] for g in d["train"]["best"])
            te = objectives(d["test"]["best"])
            cells.append(f"{tr0:.2f} → {tr1:.2f} · test {te['fitness']:.2f}, {sum(wonder_of(g) is not None for g in d['test']['best'])}/{len(d['test']['best'])} W")
        rows.append(cells)
    if all(c == "running" for r in rows for c in r[1:]):
        return pending()
    return ('<p>Each v4 learner restarted from three random points, drawn uniformly over every parameter\'s range (the flat prior; for parameters that '
            'are shares of a whole that is the flat Dirichlet), all 108 parameters searched, 32 candidates each as before. Cells: training fitness at '
            'the random start → after search · held-out fitness and Wonders of the result. The start vector itself scores 0.836 on training and '
            '0.551 on the 19 test games.</p>' + table(["Learner", "Random start 1", "Random start 2", "Random start 3"], rows, "num wide"))


def sec_ea():
    rows = []
    vnames = {"select": "Selection only (crossover, no mutation)", "mutate": "Mutation only (evolution strategy)", "both": "Selection + crossover + mutation"}
    for v in ("select", "mutate", "both"):
        ch = load(os.path.join(R6, f"hpo_choice_{v}.json"))
        d = load(os.path.join(R6, f"final_{v}.json"))
        hp = glob.glob(os.path.join(R6, f"hpo_{v}_*.json"))
        grid = "; ".join(f'pop {x["pop"]}, ' + (f'init sd {x["init_sd"]}' if v == "select" else f'σ {x["sigma"]}') + f' → {x["best_train_reward"]:.3f}'
                         for x in (load(p) for p in sorted(hp)) if x)
        if not d:
            rows.append([E(vnames[v]), E(grid) or "running", "running", "", "", "", ""])
            continue
        c0, c1 = d["curve"][0], d["curve"][-1]
        chosen = ch["chosen"] if ch else {}
        rows.append([E(vnames[v]), E(grid), E(f'pop {chosen.get("pop")}, ' + (f'init sd {chosen.get("init_sd")}' if v == "select" else f'σ {chosen.get("sigma")}')),
                     f'{c0["train"]["fitness"]:.3f} → {c1["train"]["fitness"]:.3f}', f'{c0["test"]["fitness"]:.3f} → {c1["test"]["fitness"]:.3f}',
                     f(c1["test"]["wonder_rate"], pct=True), f'{d.get("final_diversity", 0):.3f}'])
    h = load(os.path.join(R6, "hill_micro_fix_full.json"))
    if h:
        c0, c1 = h["curve"][0], h["curve"][-1]
        rows.append([E("Hill climbing (reference)"), "–", "–", f'{c0["train"]["fitness"]:.3f} → {c1["train"]["fitness"]:.3f}',
                     f'{c0["test"]["fitness"]:.3f} → {c1["test"]["fitness"]:.3f}', f(c1["test"]["wonder_rate"], pct=True), "–"])
    if all(r[2] == "running" for r in rows[:3]) and not h:
        return pending()
    return ('<p>On the 36 micro and stall-fix parameters (v6), budget 384 full-game equivalents each. Hyperparameter search: each algorithm ran 4 '
            'configurations (population 8 or 16 × mutation size or initial spread) on 64 full-game equivalents; the one with the best training fitness '
            '(never the test games) got the full budget. Diversity: mean distance of the final population from its best member, in units of each range.</p>' +
            table(["Algorithm", "Short runs (training fitness)", "Chosen", "Train fitness", "Test fitness (12 fast)", "Test Wonders", "Final diversity"], rows, "num wide"))


def sec_rl():
    order = [("prior", "Prior checklist (baseline)"), ("random", "Random legal action (baseline)"), ("q_tab", "Tabular Q-learning, aggregated state"),
             ("sarsa_lin", "SARSA(λ), linear function approximation"), ("q_lin", "Q-learning, linear function approximation"), ("mc_lin", "Monte Carlo control, linear"),
             ("fqi_trees", "Fitted Q-iteration, extra-trees (batch)"), ("lspi", "Least-squares policy iteration (batch)"), ("ac", "Actor-critic (linear softmax)"),
             ("ac_shaped", "Actor-critic + value-model shaping"), ("ac_dirichlet", "Actor-critic from a random Dirichlet policy")]
    rows = []
    for k, name in order:
        d = load(os.path.join(R6, f"rl_{k}.json"))
        if not d:
            rows.append([E(name), "running", "", "", "", "", ""])
            continue
        evs = d["evals"]
        last = evs[-1]
        mid = evs[0] if len(evs) > 1 else None
        rows.append([E(name), str(last.get("episodes", 0)), f'{d["wall_s"] / 60:.0f}', (f'{mid["fitness"]:.3f} → ' if mid else "") + f'{last["fitness"]:.3f}',
                     f(last["wonder_rate"], pct=True), f(last["castle_rate"], pct=True),
                     f'{d["episodes_for_snr1"]:,.0f}' if d.get("episodes_for_snr1") else ""])
    if all(r[1] == "running" for r in rows):
        return pending()
    return ('<p>The macro-action problem as an MDP: 67 actions, one decision every 20 s, 27 state features, reward (H − t)/H at each age-up and at the '
            'Wonder. Each learner trained on the 6 training games (128 episodes for the online methods; the batch methods use one shared batch of 128 '
            'episodes played by the prior with 30% random actions), then its greedy policy played the 12 fast test games. All start at the prior: '
            'equal Q-values break ties toward its action, and the actor has a bias of 2 toward it, except the Dirichlet variant. The last column is '
            'the gradient noise-to-signal ratio, tr(Var g) / |mean g|²: roughly how many episodes one gradient estimate needs before its direction '
            'is reliable.</p>' +
            table(["Algorithm", "Training episodes", "Wall minutes", "Test fitness (after half → all episodes)", "Test Wonders", "Test Castle", "Episodes per reliable gradient step"],
                  rows, "num wide"))


R7 = os.path.join(ROOT, "results_v7")
R8 = os.path.join(ROOT, "results_v8")


def img(path, cap, rel):
    if not os.path.exists(path):
        return ""
    os.makedirs(os.path.join(SITE, os.path.dirname(rel)), exist_ok=True)
    shutil.copy(path, os.path.join(SITE, rel))
    return f'<figure class="chart" style="min-width:0"><img src="{E(rel)}" alt="{E(cap)}" style="width:100%;height:auto;display:block"><figcaption>{E(cap)}</figcaption></figure>'


def sec_refusals():
    def stats(path, cand):
        rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
        gs = [r["game"] for r in rows if r["cand"] == cand]
        if not gs:
            return None
        mins = sum(g["end_time"] for g in gs) / 60
        C = sum(v[0] for g in gs for v in g["commands"].values())
        O = sum(v[1] for g in gs for v in g["commands"].values())
        rej = {}
        for g in gs:
            for k, v in g["rejects"].items():
                w = k.split("|")[1]
                rej[w] = rej.get(w, 0) + v
        test = gs[6:]
        return {"orders": C / mins, "refused": 1 - O / C, "fit": st.mean(g["fitness"] for g in test), "w": sum(g["wonder"] is not None for g in test),
                "castle": sum(g["age"] in ("castle", "imperial") for g in test), "top": sorted(rej.items(), key=lambda kv: -kv[1])[:3], "mins": mins}
    rows = []
    for lab, path, c in [("v7, nearest node (as v6)", os.path.join(R7, "ts_compare.jsonl"), 0),
                         ("v7, Thompson sampling, pool 6, τ 8", os.path.join(R7, "ts_compare.jsonl"), 2),
                         ("v7, Thompson sampling, pool 12, τ 8", os.path.join(R7, "ts_compare.jsonl"), 3),
                         ("v7, Thompson sampling, pool 12, τ 4", os.path.join(R7, "ts_compare.jsonl"), 4),
                         ("v8, look before ordering (free-capacity check)", os.path.join(R8, "v8_check.jsonl"), 0),
                         ("v8, + 2 workers per tree/mine", os.path.join(R8, "slots2.jsonl"), 0),
                         ("v8, + 3 workers per tree/mine", os.path.join(R8, "slots3.jsonl"), 0),
                         ("v8, + 2 workers, all five stall fixes", os.path.join(R8, "slots2.jsonl"), 1)]:
        s = stats(path, c)
        if not s:
            continue
        rows.append([E(lab), f'{s["orders"]:.0f}', f'{s["refused"]:.1%}', E(", ".join(f"{k} {v / s['mins']:.0f}/min" for k, v in s["top"])),
                     f'{s["fit"]:.3f}', f'{s["w"]}/19', f'{s["castle"]}/19'])
    if not rows:
        return pending()
    return ('<p>Same 25 split-1 games for every row. Thompson sampling picks among the reachable nodes with a free slot: each node gets a draw from '
            'Beta(1 + deposits there, 1 + refused orders there), times exp(−walking distance / τ), and the best is tried first. It barely changes '
            'anything, because 63% of all orders were refused before any node was chosen: no node of that kind known yet (27%), or every reachable '
            'node already holding its one worker (36%). Node choice cannot fix either. Checking for a known, reachable node with a free slot before '
            'ordering (v8) cuts refusals from 70% to 14% with identical games. Most of what remains is path failures (building sites, sheep). '
            'In our mechanics a tree, gold tile, stone tile or berry bush takes one worker; in the real game several villagers share one. Allowing '
            'two takes refusals under 10% and makes the economy faster.</p>' +
            table(["Setting", "Orders/min", "Refused", "Main refusals", "Test fitness", "Test Wonders", "Test Castle"], rows, "num wide"))


def sec_forests():
    rows = [("Pilgrims", 82, 2098), ("Migration", 62, 881), ("Border Dispute", 42, 337), ("Dorothea Quarry", 40, 1480), ("Shipwreck", 59, 1932),
            ("Alpine Lakes", 89, 2105), ("Nomad", 562, 1347), ("Enclosed", 2034, 2994), ("Pacific Islands", 218, 218)]
    sc = load(os.path.join(R8, "seed_counts.json"))
    seeds = ""
    if sc:
        srows = [[E(mapname(k)), E(v["class"]), f'{v["seeds_passing"]}/{v["seeds_tried"]}', "yes" if v["default_passes"] else "no",
                  E(", ".join(v["short_when_failing"]))] for k, v in sc["maps"].items()]
        seeds = "<h3>Seeds that pass the resource check (fixed interpreter, 1 player)</h3>" + table(["Map", "Class", "Passing seeds", "Default seed passes", "Short of, when failing"], srows, "num")
    else:
        seeds = pending("Counting passing seeds per map with the fixed interpreter.")
    imgs = "".join([img(os.path.join(R8, "pilgrims_14_fixed.png"), "Pilgrims seed 14 with the first fix only: still bare (the second bug)", "img/pilgrims_14.png")])
    return ('<p>Two interpreter bugs removed most forests, not missing elevation as I said before. (1) Terrains 20 "Forest, Oak Bush", 89 "Forest, Bush" '
            'and 90 "Forest, Reeds" plant trees (terrain table of the installed game data) but were not on our forest list. (2) The parser did not know '
            'set_scale_by_groups takes no value, so in "set_scale_by_groups terrain_mask 1" it swallowed terrain_mask, and DE\'s visual blend layers were '
            'painted as real terrain, turning forests into grass. Dorothea Quarry had a third: a hill terrain limited to high elevation covered every '
            'tile because elevation is not modelled; such cosmetic land blocks are now skipped. Trees on each map, whole map, default seed:</p>' +
            table(["Map", "Trees before", "Trees after"], [[E(a), f"{b:,}", f"{c:,}"] for a, b, c in rows], "num") +
            '<p>Pacific Islands still has 5 gold and 3 stone tiles on the whole map, and Socotra 4 stone: their mine placement is a separate problem, '
            'not fixed yet. The running experiments keep the old maps; the corrected maps go to a separate cache for the next benchmark.</p>' + seeds + imgs)


def sec_explore():
    m = load(os.path.join(R7, "exploration_matrix.json"))
    if not m:
        return pending()
    rows = [[E(mapname(k.split()[0]) + (f" {k.split()[1]}" if " " in k else ""))] + [("–" if v is None else f"{v:.0%}") for v in vals] for k, vals in m["rows"].items()]
    return ('<p>Share of the map explored at the end of each 1-hour test game, by method (split 1). Generator maps are fully scouted; named maps are '
            'not, because the scout only explores for its first 150 s (then pushes deer), water and forest block it, and villagers only see around '
            'their work. The stall fixes raise it where a villager goes looking for missing gold.</p>' + table(["Map"] + [E(c) for c in m["columns"]], rows, "num wide"))


def sec_gametime():
    rows = [["v4 hill climbing, build-order parameters", "−236 s", "+63 s", "−46 s", "+2"],
            ["v4 random search, micro parameters", "−17 s", "+140 s", "+84 s", "+1"],
            ["v4 hill macro → hill micro", "−170 s", "+106 s", "−29 s", "+2"],
            ["v5 block SGD, top 16 parameters (12 fast test games)", "−92 s", "−109 s", "−370 s", "+1"],
            ["v6 all five stall fixes", "−217 s", "−205 s", "−23 s", "+4"]]
    return ('<p>Mean change in game time on the held-out games where both the start vector and the method reached that stage, and the number of extra '
            'Wonders. Negative is faster.</p>' + table(["Method", "Castle", "Imperial", "Wonder", "Extra Wonders"], rows, "num"))


def sec_images():
    figs = [img(os.path.join(R7, "maps", "pilgrims_rule0_t300.png"), "Pilgrims, start vector, v4 landing rule, 5:00: all 10 villagers still on the ship by their islet", "img/pilgrims_v4_300.png"),
            img(os.path.join(R7, "maps", "pilgrims_rule1_t300.png"), "Pilgrims, start vector, v5 landing rule, 5:00", "img/pilgrims_v5_300.png"),
            img(os.path.join(R7, "maps", "graupel_rule1_t900.png"), "Graupel, start vector, v5 rule, 15:00: 5% explored, 4 idle", "img/graupel_v5_900.png"),
            img(os.path.join(R7, "maps", "graupel_aztecs_t1500.png"), "Graupel (Aztecs), 25:00, tinted: the walkable region an idle villager is in", "img/graupel_1500.png"),
            img(os.path.join(R7, "maps", "gen7003_t0.png"), "Generator seed 7003 at 0:00 (our own generator, not Arabia)", "img/gen7003_0.png"),
            img(os.path.join(R7, "maps", "gen7003_t1500.png"), "Generator seed 7003 at 25:00, start vector", "img/gen7003_1500.png")]
    figs = [f for f in figs if f]
    if not figs:
        return pending()
    return ('<p>Top-down state from the engine (one pixel per tile). Water blue, land green (darker = unexplored), trees dark green, gold yellow, stone '
            'grey, berries magenta; Town Center red, other buildings blue; villagers coloured by task (idle red, exploring orange). "Generator seed" '
            'maps come from our own Arabia-like generator (an approximation, not the real Arabia script), which is why they look emptier than Arabia.</p>'
            f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px">{"".join(figs)}</div>')


def sec_confusion():
    c = load(os.path.join(R5, "value_confusion.json"))
    if not c:
        return pending()
    rows = []
    for m, d in c.items():
        for t, r in d["rates"].items():
            rows.append([E(m.replace("_", " ")), E("0.5" if t == "0.5" else f"{r['threshold']} (max TPR − FPR)"), f'{d["auc"]:.3f}', f'{r["TPR"]:.3f}', f'{r["TNR"]:.3f}',
                         f'{r["FPR"]:.3f}', f'{r["FNR"]:.3f}', f'{r["precision"]:.3f}'])
    bt = "; ".join(f'{m.replace("_", " ")}: ' + ", ".join(f"{t // 60} min {v:.3f}" for t, v in sorted(((int(k), v) for k, v in d["auc_by_time"].items()))) for m, d in c.items())
    return ('<p>"Will this game finish the Wonder?", out-of-fold predictions with whole games held out (5 folds), every snapshot of every game. The forest '
            'is near-perfect even at 10 minutes, which is map recognition (held-out games share maps with training games), not foresight; held out '
            f'by map the same models fall to AUC 0.66–0.92. AUC by snapshot time: {E(bt)}.</p>' +
            table(["Model", "Threshold", "AUC", "TPR", "TNR", "FPR", "FNR", "Precision"], rows, "num"))


def sec_realmaps():
    return ('<p>Real generated maps would replace our interpreter of the map scripts, and with it the flagged maps. What exists now:</p>'
            '<ul><li><b>The game install</b> has the generator scripts for all 20 maps (what we interpret), the campaigns, and 50 fixed maps as '
            '<code>.scx</code> scenarios (29 Real World maps such as Britain or Texas, 21 Special maps such as Twin Forests or Yin Yang). None of the '
            '20 maps here exists as a generated instance in the install.</li>'
            '<li><b>This Mac</b> has no saved or recorded games yet (the game\'s user folder is 4.7 MB of settings and logs).</li>'
            '<li><b>Online</b>, recorded games (<code>.aoe2record</code>) of ranked matches can be downloaded from replay sites, and they contain the '
            'whole starting map; but most of these 20 maps are rarely played in ranked, and downloading needs your go-ahead.</li></ul>'
            '<p>The surest source is the game itself. In the Scenario Editor: New scenario → Map → Generate map, pick the map script (for example '
            'Border Dispute), size Tiny (our 120 × 120), 1 player (and again with 2), any seed → Generate → File → Save as. Three to five per map, '
            'starting with the seven flagged ones, would be plenty. The files land in <code>~/Library/Application Support/Feral Interactive/Age Of '
            'Empires II/VFS/User/Games/Age of Empires 2 DE/&lt;profile&gt;/resources/_common/scenario/</code>. We would read terrain, elevation and '
            'every object (trees, mines, berries, animals, starting units) with the open-source AoE2ScenarioParser package, which needs installing, '
            'and write them into the same map cache the engine loads. Opening one of the 50 <code>.scx</code> maps in the editor and saving it as '
            '<code>.aoe2scenario</code> would make it readable too.</p>')


def sec_clips():
    os.makedirs(os.path.join(SITE, "clips"), exist_ok=True)
    vids = []
    order = ["start_vector", "prior_checklist", "best_learned"]
    files = sorted(glob.glob(os.path.join(R5, "clips", "*.mp4")), key=lambda p: ([i for i, o in enumerate(order) if os.path.basename(p).startswith(o)] or [9])[0])
    # 16 Nov 2026: planner clips rendered before the cpp_live fix played the default policy (macro:* fell
    # through to "parametric"); clips still rendering are placeholders. Neither is shown.
    planner_fix = datetime.datetime(2026, 11, 16, 5, 21, 27).timestamp()  # aoe2_revised/cpp_live.py saved
    redo = []
    for p in sorted(files):
        fn = os.path.basename(p)
        js = p[:-4] + ".json"
        stale = fn.startswith("prior_checklist") and (not os.path.exists(js) or os.path.getmtime(js) < planner_fix)
        if os.path.getsize(p) < 50_000 or not os.path.exists(js) or os.path.getmtime(js) < os.path.getmtime(p) - 300 or stale:
            redo.append(fn)
    for f in glob.glob(os.path.join(SITE, "clips", "*.mp4")):
        if os.path.basename(f) in redo:
            os.remove(f)
    for p in files:
        fn = os.path.basename(p)
        if fn.startswith("test_") or fn in redo:
            continue
        meta = load(p[:-4] + ".json", {})
        shutil.copy(p, os.path.join(SITE, "clips", fn))
        if meta.get("wonder_done"):
            res = f'Wonder completed at {int(float(meta["wonder_done"])) // 60}:{int(float(meta["wonder_done"])) % 60:02d}'
        else:
            res = f'No Wonder by {int(float(meta.get("end_time", 7200))) // 60} min; reached {str(meta.get("age", "?")).title()} Age'
            if meta.get("wonder_placed"):
                res += f', Wonder {float(meta.get("progress", 0)) * 100:.0f}% built'
        cap = f'<b>{E(meta.get("map", fn))}</b> ({E(meta.get("class", ""))}) · {E(meta.get("method", ""))}<br>{E(res)}'
        vids.append(f'<figure class="clip"><video src="clips/{E(fn)}" controls muted playsinline preload="metadata"></video><figcaption>{cap}</figcaption></figure>')
    if not vids:
        return pending("Clips are still rendering.")
    return ('<p>Each clip is one full game on the C++ engine, up to 2 hours at 240× (stopping a minute after a Wonder completes). The panel at the top '
            'left names the map and method and tracks the clock, age, villagers and Wonder progress; the last frame states the result. The view follows '
            'the base, then the Wonder once it is placed; the minimap at the bottom right shows the whole map. Clips use the generic civilization.</p>'
            + (f'<p class="pending">Re-rendering ({len(redo)}): {E(", ".join(sorted({f.split("__")[0].replace("_", " ") for f in redo})))}. '
               'The earlier "prior checklist planner" clips were wrong: the clip tool passed the planner to the engine under a name it did not '
               'recognise, so those clips played the default policy. They are left out until the corrected renders finish.</p>' if redo else '')
            + f'<div class="clips">{"".join(vids)}</div>')


def sec_reach():
    """v9 (16 Nov 2026): where a villager must stand to gather and to deposit."""
    s = load(os.path.join(ROOT, "results_v9", "reach_summary.json"))
    if not s:
        return pending()

    def mmss(v):
        return "–" if v is None else f'{v:+.0f} s'
    rows = []
    for vec, vlabel in (("start", "start vector"), ("all_fixes", "all five stall fixes")):
        for tag in ("old", "gather", "gather_drop", "gather_slots2"):
            r = s[vec].get(tag)
            if not r:
                continue
            d = r["delta_vs_old"]
            rows.append([E(vlabel), E(r["label"].replace("v9, ", "")), f'{r["fitness"]:.3f}', f'{r["wonders"]}/{r["n"]}', f'{r["castle"]}/{r["n"]}',
                         mmss(d["castle"][0]), mmss(d["imperial"][0]), mmss(d["wonder"][0]) + f' ({d["wonder"][1]})', f'{r["refused"]:.1%}'])
    same = s["start"].get("v8", {}).get("identical_to_old")
    return ('<p>Until v8 a villager gathered a tree, gold tile, stone tile or berry bush from anywhere within 1.8 tiles of the tile\'s centre, '
            'so it worked from the middle of the neighbouring tile (0.5 tiles from the edge, 0.71 on a diagonal). From v9 it walks up to within 0.1 tiles '
            'of the tile\'s edge first (it stops 0.05 away); measured on Generator 7003, gatherers now stand 0.02–0.07 tiles from the edge against '
            '0.3–1.1 before. Standing spots are the 8 tiles around the resource; tiles holding another tree, mine or bush, water, and buildings '
            'other than farms are never used. Drop-off was already "any tile next to the building" (deposit within 1.5 tiles of a footprint tile\'s '
            'centre, about 1 tile from its edge); the same 0.1-tile rule for drop-off was tested as well. Carcasses, fish and farms keep the old rule. '
            f'All 25 split-1 games, 1 hour, fixed reach. The engine with the old rule reproduces v8 exactly ({same}/25 identical games).</p>'
            + table(["Vector", "Reach rule", "Fitness", "Wonders", "Castle", "Castle vs old", "Imperial vs old", "Wonder vs old (games)", "Refused"], rows, "num")
            + '<p>Time changes are means over the games that reached the stage under both rules. Walking the last half tile to the edge costs about '
              'a second per trip; over an hour that delays the Wonder by about 1 minute (start vector) to 3 minutes (stall fixes). Requiring the same at '
              'the drop-off costs more (3 fewer Wonders with the stall fixes). Allowing 2 workers per tree or mine lifts fitness above the old rule '
              '(0.714 vs 0.619; 0.844 vs 0.809) and more games reach Castle, though the start vector still finishes one Wonder fewer.</p>')


def sec_v11():
    """17 Nov 2026: pointer to the v11 report, the parameter guide and the real-game checklist, with the headline numbers."""
    ab = load(os.path.join(ROOT, "results_v11", "engine_ab_summary.json"), [])
    bench = load(os.path.join(ROOT, "results_v11", "search", "bench.json"), None)
    head = ""
    if ab:
        a, b = ab[0], ab[-1]
        head = (f"<p>Same 50 games (25 maps × 2 seeds), all-fixes vector: v10 engine on the old maps {a['all_fixes']['fitness']:.3f} with "
                f"{a['all_fixes']['wonders']} Wonders and {100 * a['all_fixes']['refused']:.1f}% refused orders; v11 on the corrected maps "
                f"{b['all_fixes']['fitness']:.3f} with {b['all_fixes']['wonders']} Wonders and {100 * b['all_fixes']['refused']:.1f}% refused. "
                f"Start vector: {a['start']['fitness']:.3f} → {b['start']['fitness']:.3f}, refused {100 * a['start']['refused']:.1f}% → {100 * b['start']['refused']:.1f}%.</p>")
    hb = ""
    if bench:
        hb = (f"<p>New split, maps held out (12 training games, 30 test games, all 10 civilizations): start vector {bench['test']['start']['fitness']:.3f} "
              f"on test ({bench['test']['start']['wonders']}/30 Wonders), all fixes {bench['test']['all_fixes']['fitness']:.3f} ({bench['test']['all_fixes']['wonders']}/30). "
              "Hill climbing on 4 coordinates per step, chosen with probability proportional to their measured importance, reached 0.892 on test "
              "(17/30 Wonders) in 288 training games; the same with coordinates chosen uniformly at random did not improve.</p>")
    return f"""{head}{hb}
<p><b>Read this first:</b> every result further down this page (v4–v9) was measured on the map cache from before the forest fix (Alpine Lakes
89 trees, Shipwreck 59, Dorothea Quarry 40). The fixed maps sat in a file the engine never read until 17 Nov. Trends between methods on the same maps
still hold; absolute numbers on the named maps do not.</p>
<ul class="tight">
<li><a href="https://claude.ai/artifact/PfgwwZUJtP3U9aXwLHqPhG">Wonder Race v11 Report</a>: engine and map fixes, overnight experiments, value models,
and answers to the 17 Nov questions.</li>
<li><a href="https://claude.ai/artifact/8D4uXktBNWtqasP4RnnVvU">Wonder Race Parameter Guide</a>: all 119 parameters, what each does, and its measured
effect on every metric.</li>
<li><a href="https://claude.ai/artifact/PVWD72Bm2T96NcBDZ3a5k2">Real-Game Test Checklist</a>: running the AI scripts in the game and generating map samples.</li>
</ul>"""


def main():
    os.makedirs(SITE, exist_ok=True)
    v4page = v4.main()
    m = re.search(r"<main>(.*)</main>", v4page, re.S)
    v4body = m.group(1) if m else ""
    v4body = re.sub(r"<header>.*?</header>", "", v4body, flags=re.S)
    v4body = re.sub(r'<section><h2>Clips</h2>.*?</section>', "", v4body, flags=re.S)
    v4body = v4body.replace("<h2>", "<h2>v4 · ")
    css = open(os.path.join(HERE, "report_style.css")).read()
    keys = load(os.path.join(R5, "keys.json"), [])
    keys_html = "".join(f"<div><b>{E(k['head'])}</b> {E(k['body'])}</div>" for k in keys)
    sections = [
        ("17 Nov: engine v11 and corrected maps", sec_v11()),
        ("Refused orders: 70% to under 10%", sec_refusals()),
        ("Where villagers stand to gather (v9)", sec_reach()),
        ("What the gains mean in game time", sec_gametime()),
        ("Forests: two interpreter bugs", sec_forests()),
        ("Map and game-state images", sec_images()),
        ("Exploration by map and method", sec_explore()),
        ("What changed in the engine (v5)", sec_engine()),
        ("Landing rule for ship starts", sec_landing()),
        ("Refused orders: what they were", sec_commands()),
        ("Why Wonders don't finish (2-hour games)", sec_diagnosis()),
        ("Why the training curves stopped early", sec_plateau()),
        ("One parameter at a time", sec_rank()),
        ("Few parameters at a time, and surrogate rewards", sec_learners()),
        ("Why smaller searches transfer", sec_perturb()),
        ("Surrogate reward accuracy", sec_surrogate()),
        ("Actor-critic learning curves", sec_ac()),
        ("Longer horizons: 1, 2, 3 and 6 hours", sec_horizons()),
        ("Policy parameters for the stall causes (v6)", sec_fixes()),
        ("Huns and Khmer", sec_civs()),
        ("Random starting points", sec_random_starts()),
        ("Three evolutionary algorithms", sec_ea()),
        ("Classical RL on the macro actions", sec_rl()),
        ("Value models: error rates", sec_confusion()),
        ("Value models: coefficients, standard errors, diagnostics", sec_value_stats()),
        ("Map validation", sec_maps()),
        ("Real map files", sec_realmaps()),
        ("Clips", sec_clips()),
    ]
    body = "".join(f"<section><h2>{E(h)}</h2>{c}</section>" for h, c in sections)
    page = f"""<title>AoE2 Wonder Race Results</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@400;500&family=Fraunces:opsz,wght@9..144,600&display=swap">
<style>{css}</style>
<main>
<header>
<p class="eyebrow">CS 238 · C++ engine v5–v11 · 17 Nov 2026</p>
<h1>Wonder Race results</h1>
<p class="lede">The v5 results come first: engine and policy fixes, the 2-hour diagnosis, parameter ranking, few-at-a-time SGD, surrogate rewards, the perturbation study, actor-critic learning curves, map validation and new clips. Below them is the v4 report from 15 Nov, unchanged except for its clips; its numbers come from the v4 engine. One game is 3,600 s of game time unless stated.</p>
</header>
{('<section class="keys">' + keys_html + '</section>') if keys_html else ''}
{body}
<section><h2>Earlier results (v4 engine, 15 Nov)</h2><p>Everything below was measured on the v4 engine and the v4 maps, before the fixes above.</p></section>
{v4body}
</main>"""
    open(os.path.join(SITE, "index.html"), "w").write(page)
    print("wrote", os.path.join(SITE, "index.html"))


if __name__ == "__main__":
    main()
