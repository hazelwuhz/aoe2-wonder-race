#!/usr/bin/env python3
"""v11 report page (17 Nov 2026): engine/map fixes, overnight experiments, and answers to the 17 Nov questions.
Reads results_v11/* (and a few earlier files) and writes results_v11/site/index.html plus its images.
Re-run when more overnight results land. Usage: python3 analysis/build_report_v11.py
"""
from __future__ import annotations

import glob
import html
import json
import math
import os
import re
import shutil
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = os.path.join(ROOT, "results_v11")
SITE = os.path.join(R, "site")
os.makedirs(os.path.join(SITE, "img"), exist_ok=True)


def J(p):
    p = p if os.path.isabs(p) else os.path.join(ROOT, p)
    return json.load(open(p)) if os.path.exists(p) else None


def e(s):
    return html.escape(str(s))


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


# ------------------------------------------------------------------------------------------------ SVG charts
def line_chart(series, xlabel, ylabel, w=640, h=300, xlog=False, ylim=None, note=""):
    """series: [(label, [(x, y), ...], dashed)]"""
    pts = [p for _, s, _ in series for p in s if p[1] is not None]
    if not pts:
        return '<p class="pending">No data yet.</p>'
    xs = [math.log10(p[0]) if xlog else p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = (min(ys), max(ys)) if ylim is None else ylim
    if x1 == x0:
        x1 = x0 + 1
    pad = (y1 - y0) * 0.08 or 0.05
    y0, y1 = (y0 - pad, y1 + pad) if ylim is None else (y0, y1)
    L, Rm, T, B = 56, 150, 14, 42
    W, H = w - L - Rm, h - T - B
    X = lambda v: L + ((math.log10(v) if xlog else v) - x0) / (x1 - x0) * W  # noqa: E731
    Y = lambda v: T + (1 - (v - y0) / (y1 - y0)) * H  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{e(ylabel)} against {e(xlabel)}">']
    for k in range(5):
        yv = y0 + (y1 - y0) * k / 4
        out.append(f'<line x1="{L}" x2="{L + W}" y1="{Y(yv):.1f}" y2="{Y(yv):.1f}" class="grid"/>')
        out.append(f'<text x="{L - 6}" y="{Y(yv) + 4:.1f}" class="tick" text-anchor="end">{yv:.2f}</text>')
    xt = sorted(set(p[0] for p in pts))
    if len(xt) > 8:
        step = max(1, len(xt) // 6)
        xt = xt[::step] + ([xt[-1]] if xt[-1] not in xt[::step] else [])
    for xv in xt:
        out.append(f'<text x="{X(xv):.1f}" y="{T + H + 16}" class="tick" text-anchor="middle">{xv:g}</text>')
    out.append(f'<text x="{L + W / 2}" y="{h - 6}" class="axis" text-anchor="middle">{e(xlabel)}</text>')
    out.append(f'<text x="14" y="{T + H / 2}" class="axis" text-anchor="middle" transform="rotate(-90 14 {T + H / 2})">{e(ylabel)}</text>')
    for i, (label, s, dashed) in enumerate(series):
        s = [p for p in s if p[1] is not None]
        if not s:
            continue
        cls = f"s{i % 6}"
        d = " ".join(f"{'M' if j == 0 else 'L'}{X(p[0]):.1f},{Y(p[1]):.1f}" for j, p in enumerate(s))
        out.append(f'<path d="{d}" class="ln {cls}{" dash" if dashed else ""}"/>')
        for p in s:
            out.append(f'<circle cx="{X(p[0]):.1f}" cy="{Y(p[1]):.1f}" r="3.2" class="pt {cls}"><title>{e(label)}: {p[0]:g}, {p[1]:.3f}</title></circle>')
        ly = T + 10 + i * 17
        out.append(f'<line x1="{L + W + 12}" x2="{L + W + 30}" y1="{ly}" y2="{ly}" class="ln {cls}{" dash" if dashed else ""}"/>')
        out.append(f'<text x="{L + W + 35}" y="{ly + 4}" class="leg">{e(label)}</text>')
    out.append("</svg>")
    return "".join(out) + (f'<p class="cap">{note}</p>' if note else "")


def bar_pairs(rows, labels, w=640, bar_h=16, vmax=None):
    """rows: [(name, [v1, v2])] horizontal grouped bars"""
    vals = [v for _, vs in rows for v in vs if v is not None]
    if not vals:
        return ""
    vmax = vmax or max(vals)
    L, Rr = 250, 60
    W = w - L - Rr
    h = len(rows) * (bar_h * len(labels) + 10) + 26
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="grouped bars">']
    y = 6
    for name, vs in rows:
        out.append(f'<text x="{L - 8}" y="{y + bar_h * len(labels) / 2 + 4}" class="tick" text-anchor="end">{e(name)}</text>')
        for i, v in enumerate(vs):
            if v is None:
                continue
            out.append(f'<rect x="{L}" y="{y + i * bar_h}" width="{max(1, v / vmax * W):.1f}" height="{bar_h - 3}" rx="2" class="bar s{i}"><title>{e(name)} · {e(labels[i])}: {v:.3f}</title></rect>')
            out.append(f'<text x="{L + v / vmax * W + 4:.1f}" y="{y + i * bar_h + bar_h - 5}" class="tick">{v:.3f}</text>')
        y += bar_h * len(labels) + 10
    for i, lab in enumerate(labels):
        out.append(f'<rect x="{L + i * 150}" y="{h - 14}" width="12" height="10" class="bar s{i}"/><text x="{L + i * 150 + 16}" y="{h - 5}" class="leg">{e(lab)}</text>')
    out.append("</svg>")
    return "".join(out)


def table(head, rows, num_cols=()):
    t = ['<div class="tbl"><table><thead><tr>' + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr></thead><tbody>"]
    for r in rows:
        t.append("<tr>" + "".join(f'<td class="{"num" if i in num_cols else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>")
    t.append("</tbody></table></div>")
    return "".join(t)


# ------------------------------------------------------------------------------------------------ sections
def sec_summary():
    ab = J("results_v11/engine_ab_summary.json") or []
    bench = J("results_v11/search/bench.json")
    first = ab[0] if ab else None
    final = ab[-1] if ab else None
    k = []
    if first and final:
        k.append(f"""<div class="kpis">
<div class="kpi"><div class="kv">{first['all_fixes']['wonders']} → {final['all_fixes']['wonders']}</div><div class="kl">Wonders in 50 games (all-fixes vector), v10 on the old maps → v15 on the corrected maps (v11: 26, v12: 24, v13: 25, v14: 25); start vector {first['start']['wonders']} → {final['start']['wonders']}</div></div>
<div class="kpi"><div class="kv">{pct(first['all_fixes']['refused'])} → {pct(final['all_fixes']['refused'])}</div><div class="kl">refused orders (all fixes); start vector {pct(first['start']['refused'])} → {pct(final['start']['refused'])}</div></div>
<div class="kpi"><div class="kv">{first['start']['fitness']:.3f} → {final['start']['fitness']:.3f}</div><div class="kl">mean fitness F, start vector (no learning), same 50 games</div></div>
</div>""")
    if bench:
        k.append(f"""<p>On the new split (maps held out by map; 12 training games, 30 test games, every civilization), the start vector scores
{bench['test']['start']['fitness']:.3f} on the 30 test games with {bench['test']['start']['wonders']} Wonders, and the all-fixes vector
{bench['test']['all_fixes']['fitness']:.3f} with {bench['test']['all_fixes']['wonders']} Wonders. That is the baseline every search below has to beat.</p>""")
    return f"""<section id="summary"><h2>Overnight summary</h2>
{''.join(k)}
<ul class="tight">
<li><b>The benchmark maps were the old ones.</b> Every run until today read <code>named_map_cache.json</code>, written before the forest fix
(Alpine Lakes 89 trees, Shipwreck 59, Dorothea Quarry 40). The fixed maps sat in a file the engine never read. v11 reads a regenerated cache:
forests, plus three new interpreter fixes below. On the old engine alone this raised Wonders from 16 to 20 of 50 (all fixes).</li>
<li><b>Refused orders: 10–12% → under 1%</b> (v11 5–6%, v12 0.24–0.48%). Building sites must touch a region holding a villager; gather,
boarding and help-build orders check the path first; standing room is checked before ordering; an empty node is forgotten after one refusal.</li>
<li><b>Gatherers per tree or mine now come from the room around it</b>, not from its type: two spots per open side, villagers 0.4 tile apart.
This was the largest single gain (all fixes 0.834 → 0.898).</li>
<li><b>Civilizations were incomplete.</b> Chinese had +3 villagers but not −200 food / −50 wood, nor their research discount, Town Center
population, line of sight or farm bonus; Goths, Aztecs, Khmer, Britons and Huns were each missing something. Numbers now come from the game's
own data file.</li>
<li><b>Things that did not help</b>, kept off: sending units to the closest reachable tile when a target is unreachable (fitness 0.739 → 0.712), and
the ferry rules that redefine "home" (0.739 → 0.681).</li>
{search_bullet()}
{v13_bullet()}
</ul></section>"""


def v13_bullet():
    d = J("results_v11/v13_ab.json")
    v = next((x for x in (d or {}).get("variants", []) if x["file"] == "v13_50.jsonl"), None)
    if not v:
        return ""
    s, f = v["start"], v["fixes"]
    t = f"""<li><b>Engine v13 fixes why games that reach Imperial miss the Wonder</b>: the Wonder site search gave up silently, and to make room
the policy deleted about 29 of its own buildings a game, the Mill included. Deleted farms also kept their food, which handed the AI free food. With
the four fixes the start vector finishes {s['W']} Wonders in 50 games instead of {s['W_v12']}; the all-fixes vector {f['W']} instead of {f['W_v12']}.</li>"""
    d15 = J("results_v11/v15_ab.json")
    if d15:
        t += f"""<li><b>Engine v15 ports the game's own AI's Wonder Race rules</b>: no farming while saving for the Wonder in Imperial, and every
villager builds it once it is placed. This is the largest gain of the day: the all-fixes vector finishes {d15['fixes']['W15']} Wonders in 50 games
instead of {d15['fixes']['W14']}, the start vector {d15['start']['W15']} instead of {d15['start']['W14']}, none lost, and Wonders finish about
{-d15['fixes']['wonder_dt'] / 60:.0f} minutes sooner. (v14 between them adds walking collision.)</li>"""
    P = J("results_v11/paired_v11.json") or {"vs_start": {}}
    b = P["vs_start"].get("hill_pool8_b4_v15")
    if b:
        sx = [P["vs_start"].get(n) for n in ("hill_pool8_b4_v15", "hill_pool8_b4_v15_s6", "hill_pool8_b4_v15_s7")]
        sx = [x["mean_diff"] for x in sx if x]
        seeds_txt = f" over {len(sx)} search seeds ({', '.join(sgn(x) for x in sx)})" if len(sx) > 1 else ""
        t += f"""<li><b>Search still helps on v15, and reliably.</b> Hill climbing on the top 8 parameters, run on v15, gains
{sgn(sum(sx) / len(sx)) if sx else sgn(b['mean_diff'])}{seeds_txt} on the 30 held-out games and finishes {b['wonders']} of them (v15's start vector
{b['wonders_ref']}, v11's start vector 10). Started from the all-fixes vector instead, it finishes 22–23 of 30.</li>"""
    d16 = J("results_v11/v16_ab.json")
    bum = (d16 or {}).get("best42", {}).get("v16d_best_UM_42.jsonl")
    if bum:
        t += f"""<li><b>Engine v16 (17 Nov, night)</b> adds a need-based market (buy what the goal needs when no villager can reach it) and frees
villagers sealed in beside the Town Center. With them, the best v15 vector finishes {bum['s6_test']['W_after']} of 30 held-out games (test F
{bum['s6_test']['F_after']:.3f}), the best result so far, including Graupel on both seeds; Chaos Pit now reaches Imperial. The same night found the
batch nondeterminism (N24): the first villager order of a game read spending floors left by the previous game on its thread. It is fixed from v16d.</li>"""
    return t


def search_bullet():
    P = J("results_v11/paired_v11.json")
    if not P:
        return ""
    w, pw = P["vs_start"].get("hill_weighted_b4"), P["pairs"].get("hill_weighted_b4 vs hill_uniform_b4")
    if not w or not pw:
        return ""
    seeds = [P["vs_start"].get(n) for n in ("hill_weighted_b4", "hill_weighted_b4_s6", "hill_weighted_b4_s7")]
    seeds = [x["mean_diff"] for x in seeds if x]
    seed_txt = (f" Over {len(seeds)} search seeds its gain was {', '.join(sgn(x) for x in seeds)} (mean {sgn(sum(seeds) / len(seeds))}): it helps on average,"
                " but a single run is not reliable.") if len(seeds) > 1 else ""
    return f"""<li><b>Search: only choosing which parameters to move by their importance beat the start vector on held-out games.</b>
Importance-weighted hill climbing (4 parameters per step, 288 training games) raised test F by {pfmt(w)} and Wonders from {w['wonders_ref']} to
{w['wonders']} of 30, and beat the same search with uniformly drawn parameters by {pfmt(pw)}.{seed_txt} With uniform drawing no block size from 1 to 119
helped on test, and every method started from a random point ended with 0–1 Wonders. Searching villager behaviour alone gave nothing on
test, with one set for the whole game or one per age (HRL-lite). Running the best search to 600 training games did not help: test fitness
peaked at 300. The actor-critic did not beat its checklist at any learning rate or schedule.</li>"""


def sec_engine():
    ab = J("results_v11/engine_ab_summary.json") or []
    rows = []
    for r in ab:
        rows.append([e(r["label"]), "old" if r["maps"] == "old" else "corrected", f3(r["start"]["fitness"]), str(r["start"]["wonders"]),
                     f3(r["all_fixes"]["fitness"]), str(r["all_fixes"]["wonders"]), str(r["all_fixes"]["castle"]),
                     pct(r["start"]["refused"]), pct(r["all_fixes"]["refused"])])
    civ = J("results_v10/civ_summary.json")
    civ_txt = ""
    if civ:
        civ_txt = (f"<p>Effect of the civilization fix alone on the 25 benchmark games (old maps): start vector {civ['start']['fit_old']:.3f} → "
                   f"{civ['start']['fit_new']:.3f} ({civ['start']['wonders_old']} → {civ['start']['wonders_new']} Wonders); all fixes "
                   f"{civ['all_fixes']['fit_old']:.3f} → {civ['all_fixes']['fit_new']:.3f} ({civ['all_fixes']['wonders_old']} → {civ['all_fixes']['wonders_new']}). "
                   "Chinese games lose 130–240 s to Castle and up to 209 s to the Wonder, as expected from 400 fewer starting resources.</p>")
    return f"""<section id="engine"><h2>Engine v11: what changed and what each change did</h2>
<p>Each row adds one change and plays the same 50 games (25 maps × 2 game seeds) with two vectors: the start vector (no learning) and the
start vector with the five stall fixes. F is mean fitness (a finished Wonder scores 1 + time saved / 3,600; unfinished games score below 1).</p>
{table(["Variant", "Maps", "F start", "W start", "F all fixes", "W all fixes", "Castle", "Refused start", "Refused all fixes"], rows, num_cols=(2, 3, 4, 5, 6, 7, 8))}
<p class="cap">W = Wonders out of 50. Rows on old maps compare engine changes only; rows on corrected maps include the map fixes. The search
experiments use the frozen v11 build (<code>build_v11x</code>, row "v11 final"); the per-age comparison uses v12 (<code>build_v12x</code>); v13 is the
newest engine (see "Engine v13").</p>
{civ_txt}</section>"""


def v13_replay_html():
    d = J("results_v11/v13_vectors.json")
    if not d:
        return ""
    lab = {"hill_pool8_b4": "top 8 only, B = 4", "hill_weighted_b8": "importance-weighted, B = 8", "hill_weighted_b4": "importance-weighted, B = 4",
           "hill_weighted_b4_long": "importance-weighted, B = 4, 600 games", "hill_topk_b4": "top-ranked, B = 4",
           "hill_weighted_b16": "importance-weighted, B = 16", "hill_uniform_b4": "uniform, B = 4"}
    rows = []
    g11, g13 = [], []
    for n, r in sorted(d["runs"].items(), key=lambda t: -(t[1]["v13"]["mean_diff"])):
        v11 = r.get("v11")
        rows.append([e(lab.get(n, n)), sgn(v11["mean_diff"]) if v11 else "–", pfmt(r["v13"]), f"{r['v13']['wonders_ref']} → {r['v13']['wonders']}"])
        if v11:
            g11.append(v11["mean_diff"])
            g13.append(r["v13"]["mean_diff"])
    st_ = d["start"]
    return f"""<h3>Do the search results survive v13?</h3>
<p>The searches ran on v11, with the farm bug. Their final vectors were replayed on the same 30 test games with v13 and compared with v13's start
vector, which itself scores {st_['fitness']:.3f} there with {st_['wonders']} Wonders (0.766 and 10 on v11).</p>
{table(["Vector found on v11", "Gain on v11", "Gain on v13 ± SE", "Wonders on v13"], rows, num_cols=(1, 2, 3))}
<p><b>Mostly yes.</b> Averaged over these {len(g13)} vectors the gain is {sgn(sum(g13) / len(g13))} on v13 against {sgn(sum(g11) / len(g11))} on v11. The
concentrated searches (top 8 only, importance weighting at B = 4 and 8) stay ahead. One change: the uniform vector, which gained nothing on v11,
gains {sgn(d['runs']['hill_uniform_b4']['v13']['mean_diff'])} on v13, so single-engine conclusions about weak methods are fragile.</p>"""


def sec_v13():
    d = J("results_v11/v13_ab.json")
    if not d:
        return ""
    rows = []
    for v in d["variants"]:
        s, f = v["start"], v["fixes"]
        dl = (s["deleted_total"] + f["deleted_total"]) / 100
        rows.append([e(v["label"]), f"{s['F']:.3f}", f"{sgn(s['dF'])} ± {s['se']:.3f}", f"{s['W_v12']} → {s['W']}", f"{f['F']:.3f}",
                     f"{sgn(f['dF'])} ± {f['se']:.3f}", f"{f['W_v12']} → {f['W']}",
                     e(", ".join(["+" + x.replace("_", " ") for x in f["gained"]] + ["−" + x.replace("_", " ") for x in f["lost"]]) or "–"),
                     "–" if v["file"] == "v13a_site_50.jsonl" else f"{dl:.1f}"])
    par = next((v for v in d["variants"] if v["file"] == "v13_parity_50.jsonl"), None)
    dele = ""
    if par:
        allk = {}
        for vec in ("start", "fixes"):
            for k, n in par[vec]["deleted"].items():
                allk[k] = allk.get(k, 0) + n
        top = sorted(allk.items(), key=lambda t: -t[1])[:5]
        dele = ("<p>What v12 deleted to make room, per game on average (deleted → placed): "
                + "; ".join(f"{e(k.replace('->', ' → ').replace('_', ' '))} {n / 100:.1f}" for k, n in top) + ".</p>")
    return f"""<section id="v13"><h2>Engine v13: games that reach Imperial and still miss the Wonder</h2>
<p>In the v12 benchmark, 20 games with the all-fixes vector reached Imperial without finishing the Wonder in the hour. Reading their end states and
order logs found three engine faults and one policy fault:</p>
<ol class="tight">
<li><b>The Wonder was never placed</b> (Bog Islands ×2, Crater Lake ×2, Enclosed) although the player held 1,000+ wood, gold and stone. The site
search wanted a 9×9 clear area (the 5×5 Wonder plus a 2-tile margin) within 18 tiles of the Town Center, deleted at most one building to find one,
then gave up without any order or refusal. <b>Rule 1:</b> margin 1, then 0, then up to 30 tiles and then anywhere on explored land, then clear
own farms and houses from the best 5×5 near the Town Center.</li>
<li><b>Making room deleted drop-off buildings.</b> When a building had no site, the policy deleted one of its own buildings (farms first, then the
oldest). In Mired and both Crater Lake games the Mill went, was never rebuilt, and 36–45 farmers stood idle for the last 10 minutes.
<b>Rule 2:</b> never delete a drop-off building or the market to make room.</li>
<li><b>Deleting came before looking farther.</b> v12 tried wider radii only after deleting failed, and replaced farms with farms.
<b>Rule 3:</b> buildings other than farms and drop-offs try twice the radius and then 32 tiles before deleting; a farm never replaces a farm.</li>
<li><b>A deleted farm kept its food.</b> A farm's food is a separate node at its centre, and deleting the farm left it, so a "deleted" farm
kept feeding villagers from an invisible plot, and a farm built on the same spot added a second plot. <b>Rule 4:</b> deleting a farm removes its
food, as in the game. This is a fidelity fix: it can only make the game harder.</li>
</ol>
{dele}
<p>Each rule can be switched off. Same 50 games as the engine table (25 maps × 2 seeds), each vector compared with v12 game by game.</p>
{table(["Variant", "F start", "Δ vs v12 ± SE", "Wonders", "F all fixes", "Δ vs v12 ± SE", "Wonders", "Wonders gained / lost (all fixes)", "Deleted per game"], rows, num_cols=(1, 2, 3, 4, 5, 6, 8))}
<p><b>With all four rules</b> the start vector finishes 25 Wonders instead of 17, losing none. The all-fixes vector finishes 25 instead of
24, gaining 3 and losing 2, with fitness within noise of v12. Rule 1 alone gains the two Bog Islands Wonders. The rest of the start vector's gain
arrives with Rule 3, which ends the churn: buildings deleted per game fall from 28.9 to 1.4. Rule 3 was not run alone; Rules 2 and 4 alone gain at
most one Wonder each. Rule 2 adds nothing measurable once Rule 3 is on, since almost nothing is deleted; it stays on as a safeguard.</p>
<p><b>A regression found and fixed on the way.</b> The first version of Rule 3 accepted any site some villager could reach. On Pilgrims, whose
Town Center stands on a small landing island, it put three houses and the Mill on the main landmass across the water. Builders and farmers then
shuttled by ship, the Mill was never finished, and both seeds stayed in the Dark Age (−0.27 each). Wider searches now keep to the Town Center's
own land, and Pilgrims reaches Feudal on both seeds, better than v12 (0.487 against 0.395). One loss beyond Rule 4 remains, Shipwreck 7001 (all
fixes). There v12 reached Imperial at 3,530 s, 70 s before the end; v13's slightly different build misses it, and F drops by one stage.
<b>Rule 4 alone costs</b> −0.010 (start) and −0.019 (all fixes) and loses the same two all-fixes games as the full set (City of Lakes 7001,
Pacific Islands 7001). Those games had relied on duplicated farm food, so their earlier Wonders were partly an engine artefact. Every search
result on this page was measured on v11 or v12, which both had this bug.</p>
{v13_replay_html()}
<p class="cap">Files: results_v11/v13_*.jsonl (one per variant), summary results_v11/v13_ab.json (analysis/v13_ab.py). Engine:
<code>build_v13</code>; switches AOE_V13_WONDER_SITE, AOE_V13_KEEP_DROPOFF, AOE_V13_WIDEN, AOE_V13_FARM_DELETE (1 = on, the default).</p>
</section>"""


def sec_v14():
    d = J("results_v11/v14_ab.json")
    if not d:
        return ""
    s, f = d["start"], d["fixes"]
    rows = [[nm, f"{x['F13']:.3f} → {x['F14']:.3f}", f"{sgn(x['dF'])} ± {x['se']:.3f}", f"{x['W13']} → {x['W14']}",
             e(", ".join(["+" + g.replace("_", " ") for g in x["gained"]] + ["−" + g.replace("_", " ") for g in x["lost"]])),
             f"{x['wonder_dt']:+.0f} s ({x['wonder_n']} games)", f"{x['crowd_s']:.1f} s"] for nm, x in (("start", s), ("all fixes", f))]
    return f"""<section id="v14"><h2>Engine v14: walking villagers make room for standing ones</h2>
<p>Villagers used to walk through each other. Standing room at a resource was already limited (v11: two spots per open side, 0.4 tile apart);
walking was not. In the game every unit has a collision radius (0.2 tile for a villager) and walkers steer around units that stand still.</p>
<p><b>Model.</b> A standing villager (gathering, building, idle or fighting) occupies a disc of radius 0.4 tile (two radii) that walkers must not
cross. A tile is 1 wide, so there is almost always room to pass; the cost is the extra length of a smooth detour. When a walker's straight step
enters such a disc, passing at closest distance h from its centre, the walker loses 2·(√((0.4 − h)² + 0.4²) − 0.4) tiles of that step (0.33 head-on,
0.09 at h = 0.2), charged once per pass. Walking villagers still pass each other, a simplification. Switch: AOE_V14_COLLIDE.</p>
<p><b>A first model was rejected.</b> Making walkers sidestep 45° or 90°, or wait up to 2 s, made them zig-zag. They walked 40–60% farther, and all
4 test games lost their Wonder. Real units curve smoothly, so that was an artefact of the model, not the cost of collision.</p>
{table(["Vector", "F (v13 → v14)", "Δ ± SE", "Wonders", "Gained / lost", "Wonder time, games finished in both", "Detour time per villager"], rows, num_cols=(1, 2, 3, 5, 6))}
<p>With collision off, v14 reproduces v13 on all {d['parity_identical']} games. With it on, each villager spends about 9 s an hour on detours,
and Wonders that finish in both versions finish {s['wonder_dt']:.0f} s (start) and {f['wonder_dt']:.0f} s (all fixes) later. Mean fitness is within noise.
The Wonder swaps (start vector −5/+2, all fixes −3/+3) are games tipping one way or the other on small timing changes. Running time did not change
(13.3 s per game against 13.4). Collision is on by default from v14.</p></section>"""


def v15_variants():
    """v15 against v14, game by game, for the full rule set and each part alone (files written by results_v11/run_v15*.sh)."""
    import math as _m
    def load(p):
        p = os.path.join(R, p)
        if not os.path.exists(p):
            return None
        return {(json.loads(l)["cand"], json.loads(l)["task"]): json.loads(l)["game"] for l in open(p)}
    base = load("v14_50.jsonl")
    out = []
    for f, lab in (("v15_50.jsonl", "both rules (v15)"), ("v15_allbuild_only_50.jsonl", "every villager builds the placed Wonder, only"),
                   ("v15_nofood_only_50.jsonl", "no farming while saving for the Wonder, only")):
        b = load(f)
        if not b or not base:
            continue
        row = {"label": lab}
        for c, nm in ((0, "start"), (1, "fixes")):
            ks = [k for k in base if k[0] == c]
            d = [b[k]["fitness"] - base[k]["fitness"] for k in ks]
            m = sum(d) / len(d)
            se = _m.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1)) / _m.sqrt(len(d))
            wt = [b[k]["wonder"] - base[k]["wonder"] for k in ks if b[k]["wonder"] and base[k]["wonder"]]
            row[nm] = (m, se, sum(base[k]["wonder"] is not None for k in ks), sum(b[k]["wonder"] is not None for k in ks),
                       sum(wt) / max(1, len(wt)), len(wt),
                       sum(1 for k in ks if b[k]["wonder"] and not base[k]["wonder"]), sum(1 for k in ks if base[k]["wonder"] and not b[k]["wonder"]))
        out.append(row)
    return out


def sec_v15():
    d = J("results_v11/v15_ab.json")
    if not d:
        return ""
    rows = []
    for v in v15_variants():
        cells = [e(v["label"])]
        for nm in ("start", "fixes"):
            m, se, w0, w1, dt, n, g, l = v[nm]
            cells += [f"{sgn(m)} ± {se:.3f}", f"{w0} → {w1} (+{g}/−{l})", f"{dt:+.0f} s ({n})".replace("-", "−")]
        rows.append(cells)
    s, f = d["start"], d["fixes"]
    return f"""<section id="v15"><h2>Engine v15: the game's own AI's Wonder Race rules</h2>
<p>The game ships its own AI, Promisory, as rule scripts in the install. Its Wonder Race logic does two things our policy did not. In Imperial it
stops gathering food and splits villagers about evenly across wood, gold and stone, the Wonder's three costs. And it puts every builder on the
Wonder once it is placed. Our policy kept sending spare villagers to farms in Imperial (several games ended with thousands of unused food; Bog
Islands 7,929), and built a placed Wonder with only 25 villagers. Each extra builder adds a third of one builder's speed: 25 builders take 389 s for
the 3,500-s Wonder, 70 take 145 s. 13 of the unfinished v13 games had placed their Wonder and run out of time.</p>
<p><b>Port.</b></p>
<ul class="tight">
<li><b>In Imperial while saving for the Wonder, once food is at least 300:</b> spare villagers go to wood, gold or stone, the one with the fewest
workers among those still short of 1,000. While food is at least 600, up to 4 food gatherers per decision are moved off food. The 300-food reserve
is ours, so villager training continues while food lasts.</li>
<li><b>Once the Wonder is placed:</b> every villager who can reach it builds it.</li>
</ul>
<p>Switch: AOE_V15_PROMISORY, with AOE_V15_ALLBUILD and AOE_V15_NOFOOD for the two parts.</p>
{table(["Variant", "Start: Δ F ± SE", "Start: Wonders", "Start: Wonder time", "All fixes: Δ F ± SE", "All fixes: Wonders", "All fixes: Wonder time"], rows, num_cols=(1, 2, 3, 4, 5, 6))}
<p class="cap">Same 50 games, each against v14 game by game. Wonder time: mean change on games that finish the Wonder in both (count in brackets).</p>
<p><b>The largest gain of the day, and no game lost a Wonder.</b> The start vector finishes {s['W15']} Wonders in 50 games instead of {s['W14']}
(F {sgn(s['dF'])} ± {s['se']:.3f}). The all-fixes vector finishes {f['W15']} instead of {f['W14']} (F {sgn(f['dF'])} ± {f['se']:.3f}), and Wonders that
finish in both versions finish {-f['wonder_dt']:.0f} s sooner. With the rules off, v15 reproduces v14 on all {d['parity_identical']} games.</p>
<p><b>Most of the gain comes from putting every villager on the Wonder.</b> Alone, that rule gives about two thirds of the gain and 8 of the 10
extra Wonders (all fixes). Stopping farming while saving gives the rest. The two add up: +0.051 and +0.025 alone, +0.072 together (all fixes).</p>
{n24_html()}
</section>"""


def n24_html():
    n = (J("results_v11/v16_ab.json") or {}).get("n24", {})
    changed = n.get("v15_vs_fixed_changed")
    t8 = n.get("threads4_vs_threads8_identical")
    effect = ""
    if changed is not None:
        st, fx = n.get("start"), n.get("fixes")
        def pretty(c):
            name, rest = c.split(" ", 1) if " " in c else (c, "")
            return e(name.replace("_", " ").title() + " " + rest.replace("->", "→"))
        lst = "; ".join(pretty(c) for c in changed) if changed else "none"
        effect = (f"<p><b>What the fix changes.</b> Against v15's own 50-game batch, the fixed build with the v16 rules off differs on {len(changed)} of 100 "
                  f"games: {lst}. The start vector, which has age_bank off, is untouched; the all-fixes mean changes by {sgn(fx['dF'])} ± {fx['se']:.3f}. "
                  + (f"The fixed build gives the same result on {t8} of 100 games at 4 and at 8 threads. " if t8 is not None else "")
                  + "Earlier results keep the leak. It can touch only vectors with the age-bank floor on: the all-fixes vector, and searched "
                  "vectors that switched it on. And only games that ran right after one ending with that floor set. It acts like a small random "
                  "perturbation of a few games per batch, so the comparisons stand but carry that extra noise.</p>")
    return f"""<p><b>A reproducibility problem, found and fixed (17 Nov, night).</b> Rebuilt with the two switches (both on, so no change in behaviour),
v15 reproduced its first run on 99 of 100 games. The exception was Shipwreck 7000 with the all-fixes vector. It scored 0.633 in some 100-game
batches, and 0.806 in others and when played alone. Sanitizer builds (AddressSanitizer, ThreadSanitizer) were clean, because it is not a race.</p>
<p><b>Cause.</b> The policy keeps its spending floors per thread. These are the reserves of the stall fixes, such as the next age's food under
age_bank. A game's first decision, training the first villager, ran before the floors were set. So it was checked against the floors the previous
game on the same thread ended with. When that game ended with the age-bank floor set, the new game's first villager waited one decision longer,
and the small early difference grew.</p>
<p><b>Reproduced on one thread.</b> Shipwreck 7000 scores 0.805523 alone or after Graupel 7000. It scores exactly 0.633291 after Pacific Islands
7000 or Chaos Pit 7000, both of which end with the floor set. Which game runs before which depends on how threads pick up games, which is why it
appeared only under load.</p>
<p><b>Fix (from build v16d).</b> Each game starts from zero floors, which is what a game played alone, or first on its thread, always had. Shipwreck
7000 then scores 0.805523 after every game.</p>
{effect}"""


def sec_search15():
    runs = search_runs()
    P = J("results_v11/paired_v11.json") or {"vs_start": {}}
    vs = P["vs_start"]
    names = [("hill_pool8_b4_v15", "hill climbing, top 8 only, B = 4"), ("random_weighted_b8_v15", "random search, importance-weighted, B = 8"),
             ("hill_weighted_b8_v15", "hill climbing, importance-weighted, B = 8")]
    have = [(n, lab) for n, lab in names if n in runs and vs.get(n)]
    if not have:
        return ""
    st = runs[have[0][0]]["curve"][0]["test"]
    rows = []
    for n, lab in have:
        r, p = runs[n], vs[n]
        rows.append([e(lab), str(r["accepted"]), f3(r["curve"][-1]["test"]["fitness"]), pfmt(p), f"{p['better']} / {p['worse']}", wfmt(p)])
    series = [(lab.split(",")[0] + ("" if "top 8" not in lab else ", top 8"), [(q["train_games"], q["test"]["fitness"]) for q in runs[n]["curve"]], False) for n, lab in have]
    best = max(have, key=lambda t: vs[t[0]]["mean_diff"])
    b = runs[best[0]]["curve"][-1]["test"]
    return f"""<section id="search15"><h2>Search on engine v15: does tuning still help?</h2>
<p>The three best searches from engine v11, rerun on v15 with the same split, seed and budget (288 training games). Against v15's start vector, which
scores {st['fitness']:.3f} on the 30 test games with {st['wonders']} Wonders (v11: 0.766 and 10).</p>
{line_chart(series, "training games played", "test fitness (30 held-out games)")}
{table(["Search", "Moves kept", "Test F", "Δ test F ± SE", "Games better / worse", "Test Wonders"], rows, num_cols=(1, 2, 3, 4))}
<p><b>Yes: all three gain on top of the game-AI rules</b>, by +0.13 to +0.19. Searching only the top 8 parameters did best: test F
{b['fitness']:.3f} with {b['wonders']} of 30 Wonders. For the 30 held-out games, the gains add up as follows:</p>
<ul class="tight">
<li>The hand-made start vector on v11: 10 Wonders.</li>
<li>The same vector on v15, with the engine fixes and the game-AI rules: {st['wonders']}.</li>
<li>Tuned on v15: {b['wonders']}.</li>
</ul>
{seeds15_html(vs)}</section>"""


def v16_rows(d, key, cols):
    rows = []
    for f, r in d.get(key, {}).items():
        if r["label"].startswith("parity"):
            continue
        cells = [e(r["label"])]
        for c in cols:
            x = r[c]
            cells += [f"{sgn(x['dF'])} ± {x['se']:.3f}", f"{x['W_before']} → {x['W_after']} (+{len(x['gained'])}/−{len(x['lost'])})"]
        rows.append(cells)
    return rows


def sec_v16():
    d = J("results_v11/v16_ab.json")
    if not d or not d.get("bench50"):
        return ""
    n24 = d.get("n24", {})
    par_txt = (f"{n24['v15_vs_fixed_identical']} of 100 benchmark games; the other {100 - n24['v15_vs_fixed_identical']} are the games the N24 fix "
               "changes (see the end of Engine v15)") if "v15_vs_fixed_identical" in n24 else "the benchmark games"
    rows50 = v16_rows(d, "bench50", ("start", "fixes"))
    rows42 = v16_rows(d, "best42", ("s5_test", "s6_test"))
    t42 = ""
    if rows42:
        t42 = f"""{table(["Rules on", "Best v15 vector, seed 5: Δ test F ± SE", "Seed 5: test Wonders", "Seed 6: Δ test F ± SE", "Seed 6: test Wonders"], rows42, num_cols=(1, 2, 3, 4))}
<p class="cap">The two best v15 vectors (top-8 hill climbing from all fixes) on the 30 held-out test games, each against the same vector with every v16 rule
off, game by game.</p>"""
    return f"""<section id="v16"><h2>Engine v16: need-based market and unstick (satellite camps tried)</h2>
<p>Shipwreck fails on every seed, so I replayed its two test games with the best v15 vector, with snapshots every 5 minutes. Three causes:</p>
<ul class="tight">
<li><b>Stone exists only across water.</b> Villagers see it, but every order to mine it is refused (786–1,354 "no path" refusals a game). The market
could buy it, but the vectors never buy stone: its threshold, buy_stone_below, is 0 in all of them.</li>
<li><b>The first Town Center seals 3 of the 7 starting villagers</b> on a 2-tile strip of shore between the Town Center and the sea. They stay idle
until the Feudal Age, and Feudal comes at 1,344–1,532 s instead of about 700 s.</li>
<li><b>Ferried villagers land with no drop-off.</b> The ferry rule ships villagers to a larger island, where nothing of ours accepts their
resources: 15 villagers stood idle there for 15 minutes, with 16,048 refused orders ("no drop-off path").</li>
</ul>
<p><b>Three rules, each behind its own switch (tested off by default; see below for what was adopted):</b></p>
<ul class="tight">
<li><b>M, need-based market</b> (AOE_V16_MARKET; the "market policy" of the to-do list). A resource is <i>unreachable</i> when no known node of it
borders the land around a Town Center (rechecked every 30 s). When the goal (the next age, or the Wonder in Imperial) needs an unreachable
resource, the market buys it with gold the goal does not need; from Castle on, spare gold already buys the Wonder's stone. When gold is short of the
goal plus those purchases, one lot of the largest surplus is sold. It never sells below the vector's own buy thresholds, which would buy the lot
straight back, and the old market rule never sells what this one is buying. Imperial's spare villagers skip the unreachable resource and gather
the gold to buy it.</li>
<li><b>U, unstick</b> (AOE_V16_UNSTICK; a first form of the "stuck detector"). A villager idle for 20 s in a pocket of under 40 tiles beside the
Town Center garrisons and leaves on the side of the large region, the way a player frees villagers sealed in by a building.</li>
<li><b>C, satellite camps</b> (AOE_V16_CAMPS; "satellite camps on other islands"). When 2 or more villagers stand on land beside none of our
drop-off buildings, one of them builds a mining camp (stone, then gold, in Castle and Imperial), lumber camp or Mill next to the nearest node.</li>
</ul>
<p>All runs below use build v16d, which also carries the fix for the batch nondeterminism (N24, see the end of "Engine v15"). With every v16
rule off it reproduces v15 on {par_txt}. Each variant is compared with that rules-off baseline, game by game.</p>
{table(["Rules on", "Start: Δ F ± SE", "Start: Wonders", "All fixes: Δ F ± SE", "All fixes: Wonders"], rows50, num_cols=(1, 2, 3, 4))}
<p class="cap">Same 50 benchmark games as for v13–v15, each against build v16d with every v16 rule off. Wonders: before → after (games gained / lost).</p>
{t42}
{v16_text(d)}
</section>"""


def v16_text(d):
    b, t = d.get("bench50", {}), d.get("best42", {})
    M, U, UM = b.get("v16d_M_50.jsonl"), b.get("v16d_U_50.jsonl"), b.get("v16d_UM_50.jsonl")
    C, UMC = b.get("v16d_C_50.jsonl"), b.get("v16d_UMC_50.jsonl")
    bM, bU, bUM, bUMC = (t.get(f"v16d_best_{k}_42.jsonl") for k in ("M", "U", "UM", "UMC"))

    def nm(s):
        return e(s.replace("_", " ").title())

    def w(x):
        g = ", ".join(nm(s) for s in x["gained"])
        l = ", ".join(nm(s) for s in x["lost"])
        return f"{x['W_before']} → {x['W_after']}" + (f", gained {g}" if g else "") + (f", lost {l}" if l else "")

    out = []
    if M:
        txt = (f"<p><b>Market (M): a small gain wherever a vector uses the market for the Wonder.</b> For the start vector it changes almost nothing "
               f"({sgn(M['start']['dF'])} ± {M['start']['se']:.3f}): its stalls come before an unreachable resource is needed. For the all-fixes vector: "
               f"{sgn(M['fixes']['dF'])} ± {M['fixes']['se']:.3f}, Wonders {w(M['fixes'])}, better on {M['fixes']['better']} games and worse on "
               f"{M['fixes']['worse']}.")
        if bM:
            txt += (f" On the 30 test games, for the two best v15 vectors: {sgn(bM['s5_test']['dF'])} ± {bM['s5_test']['se']:.3f} (Wonders "
                    f"{w(bM['s5_test'])}) and {sgn(bM['s6_test']['dF'])} ± {bM['s6_test']['se']:.3f} (Wonders {w(bM['s6_test'])}).")
        out.append(txt + "</p>")
    if U:
        out.append(f"<p><b>Unstick (U): large on Shipwreck, mixed elsewhere.</b> Start vector {sgn(U['start']['dF'])} ± {U['start']['se']:.3f}, all fixes "
                   f"{sgn(U['fixes']['dF'])} ± {U['fixes']['se']:.3f} (Wonders {w(U['fixes'])}). On Shipwreck it brings the Feudal Age forward by 200–400 s "
                   "on every seed (start vector 0.307 → 0.841 on both seeds). But it also fires on Crater Lake and Pacific Islands, where one or two "
                   "villagers stand in a 1–5-tile pocket between the Town Center and the map edge. Freeing them changes the early economy: on "
                   "Crater Lake 7000 they go to wood, food at 900 s falls from 222 to 63, the Town Center waits, and the game ends 8 villagers "
                   "behind and without its Wonder (1.019 → 0.593, all fixes). The rule frees villagers that really are sealed in; the loss is the "
                   "sensitivity of these economies to small early changes, which only many games average out.</p>")
    if UM:
        out.append(f"<p><b>U + M:</b> start vector {sgn(UM['start']['dF'])} ± {UM['start']['se']:.3f} (Wonders {w(UM['start'])}), all fixes "
                   f"{sgn(UM['fixes']['dF'])} ± {UM['fixes']['se']:.3f} (Wonders {w(UM['fixes'])}).</p>")
    if C:
        out.append(f"<p><b>Satellite camps (C): almost never triggered.</b> Alone they built {C['camps']} camps in 100 games and changed "
                   f"{100 - C['identical']}, each slightly for the worse (mean change under 0.001 for both vectors). Ferried "
                   "villagers stranded without a drop-off showed up on Shipwreck only after unstick had changed the game. On top of U + M, camps add "
                   "nothing (see the best-vector table).</p>")
    pending = [lab for lab, x in (("C alone", C), ("U + M + C", UMC), ("U on the best vectors", bU), ("U + M on the best vectors", bUM),
                                  ("U + M + C on the best vectors", bUMC)) if x is None]
    if pending:
        out.append(f"<p><i>Still running: {', '.join(pending)}. No rule is adopted until they finish.</i></p>")
        return "\n".join(out)
    out.append(f"""<p><b>Adopted: engine v16 = v15 + market + unstick</b> (both on by default from build_v16; camps stay off). U + M is
positive in all four comparisons: start vector {sgn(UM['start']['dF'])}, all fixes {sgn(UM['fixes']['dF'])}, best v15 vectors
{sgn(bUM['s5_test']['dF'])} and {sgn(bUM['s6_test']['dF'])} on test. Only the last is clearly beyond noise. The market alone never made a game worse on the
42 split games for either vector. Unstick alone is mixed, and is kept because it fixes a real defect (villagers sealed in by a building) and
is positive on average. With every v16 rule switched off, build_v16 reproduces build_v16d game by game. With its defaults it reproduces
the U + M runs.</p>
<p><b>Best result so far:</b> the seed-6 v15 vector on engine v16 finishes 25 of the 30 held-out games (test F 1.168; 22 and 1.087 on v15).</p>
<ul class="tight">
<li><b>Graupel</b> finishes on both seeds, from unstick.</li>
<li><b>Chaos Pit</b> no longer stalls in Feudal, from the market: its walled-in start makes gold and stone unreachable, and the market now
trades for them. It reaches Imperial on both seeds, without a Wonder.</li>
<li><b>Still failing:</b> Chaos Pit ×2 and Shipwreck ×2, all in Imperial, and Crater Lake 7201 in Castle.</li>
</ul>
<p>The searches have not been rerun on v16. Their vectors were tuned on v15 with these rules off.</p>""")
    return "\n".join(out)


def seeds15_html(vs):
    names = [("hill_pool8_b4_v15", 5), ("hill_pool8_b4_v15_s6", 6), ("hill_pool8_b4_v15_s7", 7)]
    have = [(s, vs[n]) for n, s in names if vs.get(n)]
    if len(have) < 2:
        return "<p>One seed per search; on v11 the seed-to-seed spread was about 0.08.</p>"
    rows = [[str(s), pfmt(p), f"{p['better']} / {p['worse']}", f"{p['wonders_ref']} → {p['wonders']}"] for s, p in have]
    g = [p["mean_diff"] for s, p in have]
    m = sum(g) / len(g)
    sd = (sum((x - m) ** 2 for x in g) / (len(g) - 1)) ** 0.5
    return f"""<h3>The top-8 search, three search seeds</h3>
{table(["Search seed", "Δ test F ± SE", "Games better / worse", "Test Wonders"], rows, num_cols=(0, 1, 2, 3))}
<p><b>The result holds across seeds:</b> gains of {", ".join(sgn(x) for x in g)} (mean {sgn(m)}, spread across seeds {sd:.3f}), and every seed
finishes {have[0][1]['wonders']} of the 30 held-out games. On v11, three seeds of importance-weighted B = 4 varied by 0.079. Restricting the search to
8 parameters keeps every run on the few that matter, which likely explains the much tighter spread. The other two v15 searches ran one seed each.</p>
{fixes15_html(vs)}"""


def fixes15_html(vs):
    runs = search_runs()
    names = [n for n in ("hill_pool8_b4_v15_fixes_s5", "hill_pool8_b4_v15_fixes_s6") if n in runs and vs.get(n)]
    if not names:
        return ""
    st = runs[names[0]]["curve"][0]["test"]
    rows = [[f"seed {n[-1]}", f3(runs[n]["curve"][-1]["test"]["fitness"]), pfmt(vs[n]), f"{vs[n]['wonders_ref']} → {vs[n]['wonders']}"] for n in names]
    return f"""<h3>Starting from the all-fixes vector</h3>
<p>The searches above start from the start vector, which has the five stall fixes switched off. Shipwreck is one example: with "farm when no
natural food is known" off, it mines gold instead of farming and stalls in Feudal on every seed. On v15 the all-fixes vector alone scores
{st['fitness']:.3f} on the 30 test games with {st['wonders']} Wonders. The same top-8 search started from it:</p>
{table(["Search seed", "Test F", "Δ test F ± SE (vs all fixes)", "Test Wonders"], rows, num_cols=(1, 2, 3))}
<p><b>The best combination so far</b> is the all-fixes vector with the game-AI rules, tuned on v15: 22–23 of the 30 held-out games finish the Wonder,
test F about 1.08. On the same 30 games:</p>
<ul class="tight">
<li>The hand-made start vector on v11: 10 Wonders.</li>
<li>The start vector on v15: 16.</li>
<li>The all-fixes vector on v15: 19.</li>
<li>Tuned from the start vector: 21.</li>
<li>Tuned from the all-fixes vector: 22–23.</li>
</ul>
<p>What still fails: Chaos Pit (walled in by forests the interpreter cannot place without elevation), Graupel, Shipwreck (now reaching Castle or
Imperial, but not the Wonder in time), and on some seeds Mired or Crater Lake.</p>"""


def sec_maps():
    pairs = ["pilgrims", "dorothea_quarry", "alpine_lakes", "shipwreck", "migration", "pacific_islands", "socotra", "graupel"]
    figs = []
    for k in pairs:
        a, b = os.path.join(R, "maps", f"{k}_old.png"), os.path.join(R, "maps", f"{k}_v12.png")
        if os.path.exists(a) and os.path.exists(b):
            shutil.copy(a, os.path.join(SITE, "img", f"{k}_old.png"))
            shutil.copy(b, os.path.join(SITE, "img", f"{k}_v12.png"))
            figs.append(f"""<figure class="pair"><div class="pimgs"><img src="img/{k}_old.png" alt="{e(k)} before" loading="lazy"><img src="img/{k}_v12.png" alt="{e(k)} after" loading="lazy"></div>
<figcaption>{e(k.replace('_', ' ').title())}: left, the map every benchmark used until 17 Nov; right, the corrected map (v12 cache).</figcaption></figure>""")
    return f"""<section id="maps"><h2>Maps before and after</h2>
<p>Four interpreter bugs, each checked against the game's own map scripts and the wiki's map descriptions (minimaps and starting resources saved
locally from the Age of Empires wiki, not published):</p>
<ol class="tight">
<li><b>Lands with no position were placed at the map centre.</b> In the game they start at a random point inside their borders. Pacific Islands'
two central islands started on the same tile, blocked each other and stopped at 49 tiles, so its distant gold and stone (which must sit on that
jungle grass) were never placed: 5 gold and 3 stone tiles before, 72 and 25 now. The wiki says gold and stone are on every island.</li>
<li><b>Tiles of one mine were spaced like separate mines.</b> <code>min_distance_group_placement</code> keeps a group away from other objects, not
its own tiles apart; a 4-tile stone mine came out as 2 tiles.</li>
<li><b>DE berry bushes were not recognised.</b> Socotra uses object 1059 (orange bush): 0 berries before, 6 now, matching the wiki's 6.</li>
<li><b>Objects not placed per player ignored their distance from players.</b> Graupel's gold landed on the resource-less starting ice cap, so the
AI settled there and stalled; in the game it keeps 22+ tiles away (v12).</li>
<li><b>Shipwreck's wreck was read as a working transport ship</b> (v12): the real map is a nomad start with no ship.</li>
</ol>
<p><b>A gap that remains: elevation.</b> Chaos Pit, Crater and Volcanic Island plant their main forests only on hilltops (<code>height_limits</code>:
height 7 on Chaos Pit and Volcanic Island, 6–7 on Crater). The interpreter has no elevation model, so it plants those forests over all raised land.
Chaos Pit gets 5,668 trees (39% of the map), and the bands left after thinning wall the start in; that is why its start region reaches only about a
quarter of the map. Skipping those blocks is no better: it leaves Crater with 78 trees instead of 1,026, Volcanic Island with 5 instead of 1,252,
and Chaos Pit with no gold. A real fix needs an elevation model checked against real generated maps, so these three maps are now on the Scenario
Editor checklist.</p>
<div class="pairs">{''.join(figs)}</div></section>"""


def sec_value():
    v = J("results_v11/value_v11.json")
    if not v:
        return '<section id="value"><h2>Value models</h2><p class="pending">Running.</p></section>'
    lt = v["leakage_threshold"]
    rows = []
    for name, res in lt.items():
        rows.append([e(name.replace("_", " ")), f3(res["by_game"]["auc"]), f3(res["by_map"]["auc"]), f"{res['by_map']['best_threshold']:.2f}",
                     f3(res["by_map"]["balanced_acc_at_0.5"]), f3(res["by_map"]["balanced_acc_at_best"])])
    rk = v["ranking"]
    series = [("pooled model", [(int(T), rk[T]["pooled"]["mean_within_task_spearman"]) for T in sorted(rk, key=int)], False),
              ("one model per age", [(int(T), rk[T]["per_age"]["mean_within_task_spearman"]) for T in sorted(rk, key=int)], False),
              ("current age only", [(int(T), rk[T]["stage_only"]["mean_within_task_spearman"]) for T in sorted(rk, key=int)], True)]
    imp = v["importance"]
    tbl = imp["table"]
    import numpy as np
    meas = ["lasso_abs_coef", "anova_F", "pca_weighted_loading", "rf_impurity", "rf_permutation", "gbm_impurity", "gbm_permutation", "knn_permutation"]
    for r in tbl:
        r["avg_all"] = float(np.mean([r["rank_" + m] for m in meas]))
    tbl = sorted(tbl, key=lambda r: r["avg_all"])
    irows = [[e(r["feature"]), f"{r['avg_all']:.1f}"] + [str(r["rank_" + m]) for m in meas] for r in tbl[:15]]
    sv = v["survival"]
    return f"""<section id="value"><h2>Value models: leakage, threshold, per-age models, survival, importance</h2>
<p>Data: {v['rows']:,} snapshots from {v['games']:,} logged games (older engines and maps, the only snapshot data available tonight).
Target: does the game finish the Wonder within the hour.</p>
<h3>Map recognition, not foresight</h3>
<p>Grouping cross-validation folds by game still puts the same maps in training and test, so a flexible model learns which map it is on. Holding
out whole maps is the honest test: AUC falls by 0.10–0.24, and the simplest model generalises best. The "near-perfect" forest was mostly leakage
(overfitting to map identity that the grouped-by-game split could not catch), not data snooping.</p>
{table(["Model", "AUC, folds by game", "AUC, folds by map", "Threshold chosen by CV", "Balanced acc. at 0.5", "at chosen threshold"], rows, num_cols=(1, 2, 3, 4, 5))}
<h3>Why rank correlation is poor when R² and AUC are high</h3>
<p>R² and AUC are dominated by differences between maps and between very different games. A surrogate reward has to order <i>similar</i> vectors on
the <i>same</i> map, where the differences are small and appear late. Measured on the 164 one-coordinate moves × 6 tasks (Spearman within each task,
averaged):</p>
{line_chart(series, "snapshot time T (game seconds)", "mean within-task Spearman", ylim=(-0.2, 0.6))}
<p>One model per age does not fix early ranking: before 30 minutes, neither model orders the candidates better than knowing the current age.</p>
<h3>Survival model</h3>
<p>A discrete-time hazard model (the chance the Wonder finishes in each later 5-minute window, given the snapshot) handles unfinished games as
censored at 3,600 s instead of dropping them or imputing a time. Held out by map: concordance index {sv['c_index_by_map']:.2f}; mean absolute error on
finished games {sv['mae_finished_games_s']:.0f} s.</p>
<h3>Feature importance by eight measures</h3>
<p>Rank 1 = most important. Average over all eight measures (LASSO coefficient, ANOVA F, PCA loading weighted by explained variance, random forest
impurity and permutation, gradient boosting impurity and permutation, kNN permutation).</p>
{table(["Feature", "Avg rank", "LASSO", "ANOVA", "PCA", "RF imp.", "RF perm.", "GBM imp.", "GBM perm.", "kNN perm."], irows, num_cols=tuple(range(1, 10)))}
<p class="cap">Held-out-by-map AUC of the models behind these scores: {', '.join(f"{k.replace('_', ' ')} {val:.3f}" for k, val in imp['auc_by_map'].items())}.
PCA: the first component explains {100 * imp['pca_explained_variance'][0]:.0f}% of the variance.</p></section>"""


def search_runs():
    runs = {}
    for p in glob.glob(os.path.join(R, "search", "*.json")):
        n = os.path.basename(p)[:-5]
        if n == "bench":
            continue
        runs[n] = json.load(open(p))
    return runs


def sgn(x):
    return f"{x:+.3f}".replace("-", "−")


def pfmt(r):
    return "–" if not r else f"{sgn(r['mean_diff'])} ± {r['se']:.3f}"


def pci(r):
    return "–" if not r else f"{sgn(r['ci95'][0])} to {sgn(r['ci95'][1])}"


def pval(p):
    return f"p = {p:.2f}" if p >= 0.01 else f"p = {p:.3f}"


def wfmt(r):
    return "–" if not r else f"{r['wonders_ref']} → {r['wonders']} (+{r['wonders_gained']} / −{r['wonders_lost']}; {pval(r['sign_p'])})"


def sec_blocks():
    runs = search_runs()
    P = J("results_v11/paired_v11.json") or {"vs_start": {}, "pairs": {}}
    vs, pairs = P["vs_start"], P["pairs"]
    bench = J("results_v11/search/bench.json")
    base_test = bench["test"]["start"]["fitness"] if bench else None
    base_train = bench["train"]["start"]["fitness"] if bench else None
    uni = sorted([(r["block"], n, r) for n, r in runs.items() if re.fullmatch(r"hill_uniform_b\d+", n)])
    wsw = sorted([(r["block"], n, r) for n, r in runs.items() if re.fullmatch(r"hill_weighted_b\d+", n)])
    sel = [(n, runs[n]) for n in ("hill_topk_b4", "hill_weighted_b4", "hill_thompson_b4") if n in runs]
    seeds = [(n, runs[n]) for n in ("hill_weighted_b4", "hill_weighted_b4_s6", "hill_weighted_b4_s7") if n in runs]
    long_ = runs.get("hill_weighted_b4_long")
    out = ['<section id="blocks"><h2>How many parameters to move at a time, and which</h2>',
           f"""<p>Hill climbing on B coordinates per step: each generation draws the coordinates, makes 4 Gaussian moves of them (sd 0.08 of each range),
plays the incumbent and the 4 moves on the same 6 of the 12 training games, and keeps the best move if it beats the incumbent there. Budget 288
training games per run. Test = the 30 held-out games, scored at 25/50/75/100% of the budget and never used for choices.
Start vector: training {f3(base_train)}, test {f3(base_test)} with 10 of 30 Wonders.</p>
<p>The engine is deterministic, so every vector is scored on the very same 30 test games and two vectors can be compared game by game.
"Δ test F" below is the mean of the 30 per-game differences from the start vector ± its standard error; a difference whose 95% interval
(± 1.96 SE) excludes 0 is beyond the noise of which games were drawn. Wonders: start → final, with the games that gained and lost a Wonder and an
exact sign test on those. Neither measure covers the randomness of the search itself (one search seed per setting unless listed).</p>"""]
    if uni:
        out.append("<h3>Coordinates drawn uniformly at random: block size B = 1 to 119</h3>")
        pts_tr = [(B, r["curve"][-1]["train"]["fitness"] - (base_train or 0)) for B, n, r in uni]
        pts_te = [(B, r["curve"][-1]["test"]["fitness"] - (base_test or 0)) for B, n, r in uni]
        series = [("training gain, uniform", pts_tr, False), ("test gain, uniform", pts_te, True)]
        if len(wsw) >= 2:
            series.append(("test gain, weighted", [(B, r["curve"][-1]["test"]["fitness"] - (base_test or 0)) for B, n, r in wsw], False))
        out.append(line_chart(series, "coordinates moved per step (B, log scale)", "fitness gain over the start vector", xlog=True))
        rows = [[str(B), str(r["accepted"]), f"{r['generations']}", f3(r["curve"][-1]["train"]["fitness"]), f3(r["curve"][-1]["test"]["fitness"]),
                 pfmt(vs.get(n)), wfmt(vs.get(n))] for B, n, r in uni]
        out.append(table(["B", "Moves kept", "Generations", "Train F (12 games)", "Test F (30)", "Δ test F ± SE", "Test Wonders"], rows,
                         num_cols=(0, 1, 2, 3, 4, 5)))
        out.append("""<p>Training fitness rises at B = 4, 8 and 32 (to 0.92–0.99 from 0.82), but test fitness does not follow: with coordinates drawn
uniformly, no block size improves held-out F beyond its standard error, B = 8 is worse (−0.061 ± 0.027), and moving all 119 at once loses every
Wonder. A move is kept because it won on 6 training games; most such moves fit those games and do not carry over to new maps. So with uniform
drawing there is no best number of coordinates: the gain comes from <i>which</i> coordinates are moved (next).</p>""")
    else:
        out.append('<p class="pending">Block-size runs still running.</p>')
    if sel:
        series = [(r["select"], [(p["train_games"], p["test"]["fitness"]) for p in r["curve"]], False) for n, r in sel]
        u4 = next((r for B, n, r in uni if B == 4), None)
        if u4:
            series.append(("uniform", [(p["train_games"], p["test"]["fitness"]) for p in u4["curve"]], True))
        out.append("<h3>Choosing the 4 coordinates: top-ranked vs importance-weighted vs Thompson sampling vs uniform</h3>")
        out.append(line_chart(series, "training games played", "test fitness (30 held-out games)"))
        lab = {"hill_topk_b4": "top-ranked (cycle through the ranking)", "hill_weighted_b4": "importance-weighted (draw ∝ sensitivity)",
               "hill_pool8_b4": "uniform within the top 8 only", "hill_pool32_b4": "uniform within the top 32 only",
               "hill_thompson_b4": "Thompson sampling (Beta prior from sensitivity)",
               "hill_thompson_b4_p2": "Thompson sampling, informative prior", "hill_uniform_b4": "uniform over all 119"}
        rows = []
        for n in ("hill_weighted_b4", "hill_topk_b4", "hill_pool8_b4", "hill_pool32_b4", "hill_thompson_b4", "hill_thompson_b4_p2", "hill_uniform_b4"):
            if n in runs:
                r, pr = runs[n], vs.get(n)
                rows.append([e(lab[n]), str(r["accepted"]), f3(r["curve"][-1]["test"]["fitness"]), pfmt(pr), pci(pr),
                             f"{pr['better']} / {pr['worse']}" if pr else "–", wfmt(pr)])
        out.append(table(["Rule", "Moves kept", "Test F", "Δ test F ± SE", "95% interval", "Games better / worse", "Test Wonders"], rows,
                         num_cols=(1, 2, 3, 4, 5)))
        pw, pt_, tu = pairs.get("hill_weighted_b4 vs hill_uniform_b4"), pairs.get("hill_weighted_b4 vs hill_topk_b4"), pairs.get("hill_topk_b4 vs hill_uniform_b4")
        if pw and pt_ and tu:
            out.append(f"""<p>Compared directly, game by game: importance-weighted beats uniform by {pfmt(pw)} (Wonders {pw['wonders_ref']} → {pw['wonders']};
{pw['wonders_gained']} games gained a Wonder and {pw['wonders_lost']} lost one, p = {pw['sign_p']:.2f}), and top-ranked beats uniform by {pfmt(tu)}
(Wonders {tu['wonders_ref']} → {tu['wonders']}, p = {tu['sign_p']:.2f}). Importance-weighted against top-ranked: {pfmt(pt_)}, within noise. Choosing
coordinates by importance helps; these 30 games cannot separate the two ways of doing it.</p>
<p>Thompson sampling did not help because its prior was too weak, which made it close to uniform drawing. Each coordinate's success chance is
drawn from Beta(1 + 4·s/s<sub>max</sub>, 1), s its sensitivity, and the 4 highest draws are moved. Out of 119 draws, flat Beta(1, 1) draws of
unimportant coordinates often beat the Beta(5, 1) draw of the most important one. In its 10 steps it moved 34 different coordinates: 15 ranked below
50th by sensitivity, 4 with no measured effect at all.</p>""")
        tp = vs.get("hill_thompson_b4_p2")
        tw = pairs.get("hill_thompson_b4_p2 vs hill_weighted_b4")
        if tp and tw:
            out.append(f"""<p><b>A fairer Thompson run, with an informative prior, did no better.</b> The prior was Beta(1 + 2s, 1 + 2(1 − s)), s the
normalised sensitivity, so unimportant coordinates start with prior failures. Simulated, it spreads draws much like the importance-weighted rule:
45% from the top 10 and 73% from the top 30. It drew all of the top 8. On test it changed F by {pfmt(tp)} (Wonders {tp['wonders_ref']} → {tp['wonders']}),
{pfmt(tw)} against importance weighting on the same seed. The adaptive part seems to hurt. Each step's success or failure on a noisy 6-game
minibatch is credited to all 4 moved coordinates, so 10 steps add noise to a good prior rather than information. The same prior used as fixed
weights, without updates, does better. One seed.</p>""")
    if len(wsw) >= 3:
        out.append("<h3>Block size with importance weighting</h3>")
        rows = [[str(B), str(r["accepted"]), f3(r["curve"][-1]["train"]["fitness"]), f3(r["curve"][-1]["test"]["fitness"]), pfmt(vs.get(n)),
                 f"{vs[n]['better']} / {vs[n]['worse']}" if vs.get(n) else "–", wfmt(vs.get(n))] for B, n, r in wsw]
        out.append(table(["B", "Moves kept", "Train F (12 games)", "Test F (30)", "Δ test F ± SE", "Games better / worse", "Test Wonders"], rows,
                         num_cols=(0, 1, 2, 3, 4, 5)))
        small = [vs[n]["mean_diff"] for B, n, r in wsw if B <= 3 and vs.get(n)]
        big = [vs[n]["mean_diff"] for B, n, r in wsw if B >= 4 and vs.get(n)] + [vs[n]["mean_diff"] for n in ("hill_weighted_b4_s6", "hill_weighted_b4_s7") if vs.get(n)]
        if small and big:
            out.append(f"""<p><b>With importance weighting, moving 4 to 16 parameters per step did better than moving 1 to 3</b>, unlike uniform
drawing, where no block size helped. B = 1, 2, 3 change test F by {", ".join(sgn(x) for x in small)} (mean {sgn(sum(small) / len(small))});
B = 4, 8, 16, including the two extra seeds of B = 4, by {", ".join(sgn(x) for x in big)} (mean {sgn(sum(big) / len(big))}). B = 8 was the best single
run: better than the start vector on 26 of the 30 test games. The likely reason: with weighting, most drawn parameters matter, so a larger block
explores more useful directions per step, while 1 to 3 parameters per step cover too little in 10 steps. With uniform drawing a larger block
mostly adds parameters that do nothing. But this rests on 8 runs, one seed per B except B = 4, and seeds vary by about 0.08 (below). The
difference of +0.071 between the two groups is suggestive, not established: Welch's t = 2.25, p = 0.07; a rank test, p = 0.25. B = 4, 8 and 16
cannot be ranked against each other.</p>""")
    out.append("<h3>Same run, other search seeds</h3>")
    if len(seeds) > 1:
        rows = [[e(n.replace("hill_weighted_b4", "seed 5").replace("_s", "seed ").replace("seed 5seed ", "seed ")), str(r["accepted"]),
                 f3(r["curve"][-1]["test"]["fitness"]), pfmt(vs.get(n)), wfmt(vs.get(n))] for n, r in seeds]
        out.append(table(["Search seed", "Moves kept", "Test F", "Δ test F ± SE", "Test Wonders"], rows, num_cols=(1, 2, 3)))
        g = [vs[n]["mean_diff"] for n, r in seeds if vs.get(n)]
        if len(g) >= 2:
            mg = sum(g) / len(g)
            sdg = (sum((x - mg) ** 2 for x in g) / (len(g) - 1)) ** 0.5
            out.append(f"""<p><b>The gain depends on the search seed.</b> Over {len(g)} seeds the importance-weighted run changed test F by
{", ".join(sgn(x) for x in g)} (mean {sgn(mg)}, standard deviation across seeds {sdg:.3f}). {(lambda k: f"{k} of the {len(g)} runs improve beyond test-game noise; " + ("the other does not" if len(g) - k == 1 else f"the other {len(g) - k} do not"))(sum(x - 1.96 * vs[n]['se'] > 0 for x, (n, r) in zip(g, seeds)))}.
So the method helps on average, but one run is not a reliable estimate: the
comparisons above use seed 5 only, and each other setting ran with one seed.</p>""")
    else:
        out.append('<p class="pending">Importance-weighted B = 4 with search seeds 6 and 7 is queued (seed 5 above). It tests whether the gain is one lucky search.</p>')
    if len(wsw) < 2:
        out.append('<p class="pending">Importance-weighted with B = 1, 2, 3, 8 and 16 is running now; it will be added to the block-size chart above.</p>')
    if "hill_pool8_b4" not in runs:
        out.append('<p class="pending">Queued last: searching only the top 8 or the top 32 parameters (4 of them per step, drawn uniformly from that pool). '
                   'Top-ranked mode above cycles through the whole ranking instead, so it does not answer "top 8 or 32" literally.</p>')
    else:
        p8, p32 = vs.get("hill_pool8_b4"), vs.get("hill_pool32_b4")
        q = pairs.get("hill_pool8_b4 vs hill_pool32_b4")
        qw = pairs.get("hill_pool8_b4 vs hill_weighted_b4")
        if p8 and p32 and q and qw:
            out.append(f"""<h3>Top 8 or top 32?</h3>
<p>Searching only the 8 most important parameters, 4 of them per step, changed test F by {pfmt(p8)} (Wonders {wfmt(p8)}; better on
{p8['better']} of 30 games). Searching the top 32 the same way changed it by {pfmt(p32)}, no gain, like uniform drawing over all 119. Top 8 against
top 32 directly: {pfmt(q)}. Top 8 against importance weighting: {pfmt(qw)}, within noise. So the useful search space is small: concentrating on
the handful of parameters that matter works, whether by restricting to them or by drawing in proportion to importance; spreading the same budget
evenly over 32 does not. One seed each.</p>""")
    out.append("<h3>Longer run: 600 training games</h3>")
    if long_:
        r288 = runs.get("hill_weighted_b4")
        series = [("600-game run", [(p["train_games"], p["test"]["fitness"]) for p in long_["curve"]], False)]
        if r288:
            series.append(("288-game run", [(p["train_games"], p["test"]["fitness"]) for p in r288["curve"]], True))
        for n, lab in (("hill_weighted_b4_m02_600", "margin 0.02"), ("hill_weighted_b4_val4_600", "early stopping")):
            if n in runs:
                series.append((lab, [(p["train_games"], p["test"]["fitness"]) for p in runs[n]["curve"]], False))
        out.append(line_chart(series, "training games played", "test fitness (30 held-out games)"))
        pl = pairs.get("hill_weighted_b4_long vs hill_weighted_b4")
        vl = vs.get("hill_weighted_b4_long")
        c = {p["train_games"]: p for p in long_["curve"]}
        tr = max(long_["curve"], key=lambda p: p["train"]["fitness"])
        out.append(f"""<p>Same seed and settings, so the first 300 games repeat the 288-game run exactly. Test fitness peaked there
({f3(c[300]['test']['fitness']) if 300 in c else '–'}, {c[300]['test']['wonders'] if 300 in c else '–'} Wonders) and drifted down after:
{f3(c[450]['test']['fitness']) if 450 in c else '–'} at 450 games and {f3(long_['curve'][-1]['test']['fitness'])} with
{long_['curve'][-1]['test']['wonders']} Wonders at 600. Training fitness rose to {tr['train']['fitness']:.3f} at {tr['train_games']} games, then fell to
{long_['curve'][-1]['train']['fitness']:.3f}: a move is kept when it wins on 6 of the 12 training games, so it can lose on the other 6. The 600-game
vector is still better than the start vector ({pfmt(vl)}) and within noise of the 300-game one ({pfmt(pl)}; Wonders {pl['wonders_ref']} → {pl['wonders']}).
So past about 300 games this search adds fit to the 12 training games, not skill on new maps. It changed 17 parameters by the end instead of 11, the
new ones mostly macro (at most 3 stone miners per Mining Camp, up to 7 farms when food for the next age is short, a larger wood share while
saving for an age).</p>""")
        m2, v4 = runs.get("hill_weighted_b4_m02_600"), runs.get("hill_weighted_b4_val4_600")
        pm, pv = pairs.get("hill_weighted_b4_m02_600 vs hill_weighted_b4_long"), pairs.get("hill_weighted_b4_val4_600 vs hill_weighted_b4_long")
        if m2 and v4 and pm and pv:
            rows = [["plain (above)", str(long_["accepted"]), f3(long_["curve"][-1]["test"]["fitness"]), pfmt(vl), "–"],
                    ["keep a move only if it wins by 0.02 on its minibatch", str(m2["accepted"]), f3(m2["curve"][-1]["test"]["fitness"]),
                     pfmt(vs.get("hill_weighted_b4_m02_600")), pfmt(pm)],
                    ["early stopping: 4 of the 12 training games held out, best-on-validation vector kept", str(v4["accepted"]),
                     f3(v4["curve"][-1]["test"]["fitness"]), pfmt(vs.get("hill_weighted_b4_val4_600")), pfmt(pv)]]
            out.append("<h3>Two remedies for the drift after 300 games</h3>")
            out.append(table(["600-game run, seed 5", "Moves kept", "Final test F", "Δ vs start vector ± SE", "Δ vs plain run ± SE"], rows, num_cols=(1, 2, 3, 4)))
            out.append(f"""<p><b>Neither changed the result.</b> Both end within noise of the plain run. Half the moves the plain run kept had won their
minibatch by less than 0.02 (median 0.025); the margin rule rejects such moves, and its run kept 8 instead of 12. Early stopping kept the vector it had at
about 166 games, because the validation score never improved after that. Its validation set is only 4 games, too few to rank close vectors. The
plain run's drop after 300 games ({pfmt(pl)}) is itself within noise. So what the evidence shows is a plateau, not clear overfitting: after about
150–300 games on 12 training games, more search stops improving play on new maps. More or more varied training games are the likely lever, not a
different acceptance rule.</p>""")
    else:
        out.append('<p class="pending">Running after the per-age comparison: importance-weighted B = 4 for 600 training games, same seed and settings.</p>')
    out.append("</section>")
    return "".join(out)


def sec_methods():
    runs = search_runs()
    P = J("results_v11/paired_v11.json") or {"vs_start": {}}
    vs = P["vs_start"]
    rows_spec = [("hill climbing", "hill_uniform_b8", "hill_weighted_b8"), ("random search", "random_uniform_b8", "random_weighted_b8"),
                 ("CEM", "cem_uniform_b8", "cem_weighted_b8"), ("CEM, elitist", "cem_elitist_uniform_b8", "cem_elitist_weighted_b8"),
                 ("SPSA", "spsa_uniform_b8", "spsa_weighted_b8")]
    if not any(n in runs for _, a, b in rows_spec for n in (a, b) if n != "hill_uniform_b8"):
        return ""
    rows = []
    for lab, a, b in rows_spec:
        ra, rb = vs.get(a), vs.get(b)
        if not ra and not rb:
            continue
        cell = lambda r: f"{pfmt(r)} ({r['wonders']} W)" if r else "running"  # noqa: E731
        rows.append([e(lab), cell(ra), cell(rb)])
    return f"""<section id="methods"><h2>Does importance weighting help other search methods?</h2>
<p>Each method from the start vector, 8 coordinates per step drawn uniformly or by importance, 288 training games, seed 5, engine v11, compared
game by game with the start vector on the 30 test games (10 Wonders). Hill climbing and random search keep a candidate only if it beats the incumbent on
the same games. CEM always moves to the best of its new population; the elitist variant lets the incumbent compete. SPSA steps along a two-point
gradient estimate, at most 3% of a range per step.</p>
{table(["Method", "Uniform drawing: Δ test F ± SE", "Importance weighting: Δ test F ± SE"], rows, num_cols=(1, 2))}
<p><b>Weighting helps the methods that change a vector only when a candidate beats it on the same games:</b></p>
<ul class="tight">
<li><b>Hill climbing:</b> from a loss to a gain (−0.061 → +0.152).</li>
<li><b>Random search:</b> twice the gain (+0.076 → +0.159), the best single run on v11.</li>
</ul>
<p><b>It does nothing for SPSA</b>: its two-point gradient on a noisy 6-game minibatch, with small steps, gains nothing either way.</p>
<p><b>It hurts CEM.</b> CEM draws each population around a running mean with a wide spread (20% of a range at first) and moves the mean
toward the best candidates. Drawn by importance, those candidates keep making large changes to the parameters with the biggest effect, in
either direction, and on 6 games a harmful one can win by luck. Plain CEM collapsed in its first 72 games. The elitist version, where the
incumbent competes, limits the damage but still ends with every Wonder lost: it capped houses at 5 and farms at 5, about 30 population. With
uniform drawing, CEM gains a little either way (+0.041, +0.058).</p>
<p>So importance weighting is not a free improvement for every method. It suits search that keeps its incumbent unless a candidate beats it,
which in these runs means hill climbing and random search. One seed per cell; the seed-to-seed spread of about 0.08 applies.</p>
</section>"""


def sec_surrogate():
    rep = J("results_v11/surrogate/report.json")
    P = J("results_v11/paired_v11.json") or {"vs_start": {}, "pairs": {}}
    vs, pairs = P["vs_start"], P.get("pairs", {})
    if not rep:
        return ""
    fit_rows = []
    for T in ("600", "1200", "1800", "2400", "3000"):
        r = rep["by_T"].get(T)
        if not r:
            continue
        nm, g, f = r["no_model_partial_credit"], r["gbr"], r["random_forest"]
        fit_rows.append([f"{int(T):,} s", f"{nm['spearman_candidate_mean']:.2f}", f"{g['spearman_candidate_mean']:.2f}", f"{f['spearman_candidate_mean']:.2f}",
                         f"{g['spearman_within_game_mean']:.2f}", f"{g['agreement']:.2f} ({g['agreement_gap_002']:.2f})", f"{f['agreement']:.2f} ({f['agreement_gap_002']:.2f})"])
    T = rep.get("T_star") or 2400
    grid = []
    for lab, m in (("hill climbing", "hill"), ("random search", "random"), ("CEM", "cem"), ("SPSA", "spsa")):
        for s in ("uniform", "weighted"):
            full, sur = vs.get(f"{m}_{s}_b8"), vs.get(f"{m}_{s}_b8_sur{T}")
            pr = pairs.get(f"{m}_{s}_b8_sur{T} vs {m}_{s}_b8")
            cell = lambda r: f"{pfmt(r)} ({r['wonders']} W)" if r else "running"  # noqa: E731
            grid.append([e(f"{lab}, {s}"), cell(full), cell(sur), (f"{pfmt(pr)}, better on {pr['better']} / worse on {pr['worse']}" if pr else "running")])
    blocks = []
    for lab, a, b in (("hill climbing", "hill_uniform_b119", "hill_uniform_b8"), ("random search", "random_all", "random_uniform_b8"),
                      ("CEM", "cem_all", "cem_uniform_b8"), ("SPSA", "spsa_all", "spsa_uniform_b8")):
        ra, pr = vs.get(a), pairs.get(f"{a} vs {b}")
        blocks.append([e(lab), f"{pfmt(vs[b])} ({vs[b]['wonders']} W)" if vs.get(b) else "–", f"{pfmt(ra)} ({ra['wonders']} W)" if ra else "running",
                       pfmt(pr) if pr else "running"])
    return f"""<section id="surrogate"><h2>Surrogate rewards, per search method (Q6)</h2>
<p>A surrogate reward stops each training game early, at T seconds, and scores it with a model's prediction of the full-hour fitness F from the
game's state at T. A game stopped at T costs T/3,600 of a full game, so at the same simulated budget a search plays more training games, and
takes more steps, with a noisier score. The earlier test of this (engine v5, 12 test games) found it hurt hill climbing and the block
gradient. Here it is redone on engine v11 for every method.</p>
<p><b>The model.</b> 144 vectors (the start vector, one-step and multi-step moves of the kinds the searches make, and the final vectors of the
v11 searches) were each played on the 12 training games for the full hour, 1,728 games. Features are the state at T: age, villagers,
stock, gathered totals, buildings, techs, workers per resource, idle and walking time, and which training game it is. Target: full-hour F.
Gradient boosting and a random forest were scored by 5-fold cross-validation grouped by vector, on what a search needs:</p>
<ul class="tight">
<li>ranking vectors by their 12-game mean;</li>
<li>ranking them within one game;</li>
<li>agreeing with the keep/reject decision a full game would give for a one-step move against the start vector, on 4,000 random 6-game
minibatches (in brackets: only when the true gap is at least 0.02).</li>
</ul>
{table(["Cut-off T", "No model (F at T): 12-game mean ρ", "Boosting: mean ρ", "Forest: mean ρ", "Boosting: within-game ρ", "Boosting: same decision", "Forest: same decision"], fit_rows, num_cols=(1, 2, 3, 4, 5, 6))}
<p class="cap">Spearman rank correlations with the full-hour F, cross-validated by vector. Without a model, the partial-credit F at T ranks
vectors badly before 1,800 s; at 600 s it is anti-correlated.</p>
<p><b>Cut-off: T = {T:,} s</b>, the earliest T whose 12-game-mean correlation reaches 0.8 (the rule used on v5, where it gave 2,400 s). A game
stopped there costs {T/3600:.2f} of a full game, so the surrogate searches below play {int(round(288 * 3600 / T))} training games for the budget of 288
full ones. The boosting model is used. It makes the same keep/reject call as full games on about four decisions in five.</p>
{table(["Method, drawing", "Full games: Δ test F ± SE vs start", f"Surrogate (T = {T:,} s): Δ test F ± SE vs start", "Surrogate − full games, paired"], grid, num_cols=(1, 2, 3))}
<p class="cap">Seed 5, 8 coordinates per step, same simulated budget, engine v11, 30 held-out test games (start vector: 10 Wonders). The full-game
column is the weighting grid of the previous section.</p>
<h3>Blocks: 8 coordinates per step vs all 119</h3>
{table(["Method", "8 per step (uniform): Δ test F ± SE", "All 119: Δ test F ± SE", "All − 8, paired"], blocks, num_cols=(1, 2, 3))}
<p class="cap">Full games, same budget and seed. Block SGD itself was not rerun on v11 (central differences on 8 coordinates cost 96 games per
step, so 288 games allow 3 steps); its v5 result stands: blocks gained on test, the surrogate did not.</p>
{surrogate_text(vs, pairs, T)}
</section>"""


def surrogate_text(vs, pairs, T):
    cells = [(f"{lab}, {s}", pairs.get(f"{m}_{s}_b8_sur{T} vs {m}_{s}_b8")) for lab, m in (("hill climbing", "hill"), ("random search", "random"),
                                                                                         ("CEM", "cem"), ("SPSA", "spsa")) for s in ("uniform", "weighted")]
    done = [(lab, r) for lab, r in cells if r]
    if not done:
        return ""
    helped = [(lab, r) for lab, r in done if r["mean_diff"] - 2 * r["se"] > 0]
    hurt = [(lab, r) for lab, r in done if r["mean_diff"] + 2 * r["se"] < 0]
    def note(lab):
        m = {"hill climbing": "hill", "random search": "random", "CEM": "cem", "SPSA": "spsa"}[lab.split(", ")[0]]
        full = vs.get(f"{m}_{lab.split(', ')[1]}_b8")
        return " (both runs collapsed; the surrogate's lost less)" if full and full["mean_diff"] < -0.3 else ""

    fmt = lambda lst: "; ".join(f"{e(lab)} {pfmt(r)}{note(lab)}" for lab, r in lst) or "none"  # noqa: E731
    pending = [lab for lab, r in cells if not r]
    out = [f"""<p><b>Results ({len(done)} of 8 cells).</b> Beyond two standard errors, the surrogate helped in {len(helped)}: {fmt(helped)}. It hurt
in {len(hurt)}: {fmt(hurt)}. The rest are within noise.</p>
<p><b>Why it can hurt.</b> The searches optimise the model's prediction, so they find the moves the model overrates. Those are moves that look good
at 30 minutes and lose the Wonder later. Three cases show it directly:</p>
<ul class="tight">
<li><b>Importance-weighted hill climbing</b> was level with its full-game counterpart halfway (test 0.925, 15 Wonders at 300 games). Its last
moves then lowered the full-hour score on the training games themselves (0.998 → 0.856) and on test (to 0.675, 7 Wonders).</li>
<li><b>Uniform random search</b>, whose steps are three times larger, fell to 0.540 on test within its first 150 games and lost every Wonder.</li>
<li><b>CEM</b> has no incumbent to fall back on: it always moves to the candidates the model scores best. With uniform drawing, which was a
small gain with full games, it collapsed to no Wonders, worse on all 30 test games. With importance weighting it had already collapsed with full
games, and stays there.</li>
</ul>
<p>Where the moves are small and spread over unimportant parameters (uniform hill climbing), the doubled number of steps wins instead.
Importance-weighted random search with the surrogate gave the best single v11 run of any method,
{pfmt(vs[f"random_weighted_b8_sur{T}"]) if vs.get(f"random_weighted_b8_sur{T}") else ""} over the start vector. But its gain over the same search with
full games is within noise. One seed
per cell. On v11 the seed-to-seed spread of one search was about 0.08, so only the large effects are clear.</p>"""]
    if pending:
        out.append(f"<p><i>Still running: {'; '.join(e(p) for p in pending)}; then the all-coordinate runs.</i></p>")
        return "\n".join(out)
    md = sum(r["mean_diff"] for _, r in done) / len(done)
    out.append(f"""<p><b>Verdict.</b> At equal simulated time, the surrogate reward is not an improvement in general. Averaged over the 8 cells it
changes test F by {sgn(md)}. It clearly pays off only for uniform hill climbing, which takes many small steps on mostly unimportant parameters. It
clearly costs the searches that make large or high-impact moves, and CEM, which has no incumbent. This agrees in direction with the v5 test (12
test games, block SGD and hill climbing), now for every method. A safer use would keep the surrogate as a screen and confirm a move with full
games before accepting it. That was not tried.</p>""")
    return "\n".join(out)


def sec_random_starts():
    runs = search_runs()
    rs = [(n, r) for n, r in runs.items() if n.endswith("_rs1")]
    bench = J("results_v11/search/bench.json")
    if not rs:
        return '<section id="randstart"><h2>Random starting points, every method</h2><p class="pending">Queued after the actor-critic runs.</p></section>'
    P = J("results_v11/paired_v11.json") or {"vs_start": {}, "vs_own_start": {}}
    series = [(r["method"], [(p["train_games"], p["test"]["fitness"]) for p in r["curve"]], False) for n, r in sorted(rs)]
    if bench:
        series.append(("start vector (no search)", [(0, bench["test"]["start"]["fitness"]), (300, bench["test"]["start"]["fitness"])], True))
    names = {"hill": "hill climbing", "random": "random search", "cem": "cross-entropy method", "spsa": "SPSA"}
    rows = []
    for n, r in sorted(rs):
        own, vs = P["vs_own_start"].get(n), P["vs_start"].get(n)
        rows.append([e(names.get(r["method"], r["method"])), f3(r["curve"][0]["test"]["fitness"]), f3(r["curve"][-1]["test"]["fitness"]), pfmt(own),
                     f"{own['better']} / {own['worse']}" if own else "–", pfmt(vs), f"{r['curve'][-1]['test']['wonders']}/30"])
    return f"""<section id="randstart"><h2>Random starting points, every method</h2>
<p>Each method starts from the same uniform random point of the box (all 119 coordinates) and searches all coordinates for 288 training games.
The start vector scores {f3(bench['test']['start']['fitness'] if bench else None)} on test with 10 Wonders. Search settings as in the block-size runs
(hill climbing and random search: 4 candidates per generation; CEM: 4 per generation, the mean and spread moved 70% of the way toward the best 2;
SPSA: 2 per generation, steps at most 3%
of a range).</p>
{line_chart(series, "training games played", "test fitness (30 held-out games)")}
{table(["Method", "Random point, test F", "Final test F", "Gain from the random point ± SE", "Games better / worse", "Δ vs start vector ± SE", "Test Wonders"], rows, num_cols=(1, 2, 3, 4, 5, 6))}
<p><b>Every method improves on the random point</b> (+0.12 to +0.18 test F, beyond noise; better on 23–25 of 30 games). <b>None reaches the
hand-made start vector:</b> they finish 0–1 Wonders against its 10. Their mean F is not different from the start vector's because they get
partial credit in other games: they reach Imperial in 23–25 of 30 test games (the start vector: 14), but late (mean 2,730–3,110 s), with too little of
the hour left to build a Wonder. The start vector's build order carries knowledge that 288 games of any of these searches do not recover from scratch.
One random point was tried, the same for all four methods.</p>
<p><b>Is the stockpile credit in F what makes them tie with the start vector?</b> No. I re-scored the games with each age step weighted by its
typical share of game time and no stockpile term (Dark → Feudal 23%, Feudal → Castle 38%, Castle → Imperial 16%, a finished Wonder as before). The
random-start vectors still tie with the start vector (−0.044 to −0.013, SE about 0.07), and the importance-weighted vector still gains (+0.145 ± 0.051).
The tie comes from where each one ends up. The start vector finishes 10 Wonders but stops in Feudal or Castle in 16 games; the random-start vectors
reach Imperial in 24 of 30 games but almost never finish. Any score that pays for reaching Imperial balances the two; only a Wonders-only objective
(10 against 0–1) separates them. How much a late Imperial should count is a choice about the objective.</p></section>"""


def sec_ac():
    files = sorted(glob.glob(os.path.join(R, "rl", "rl_ac_*.json")))
    prior = J("results_v11/rl/rl_prior_split11.json")
    pr = ((prior or {}).get("evals") or [{}])[0]
    pr = pr.get("result") or pr
    if not files:
        return '<section id="ac"><h2>Actor-critic learning rates</h2><p class="pending">Queued.</p></section>'
    rows, series = [], []
    for p in files:
        if "prior" in os.path.basename(p):
            continue
        d = json.load(open(p))
        evs = d.get("evals", [])
        pts = [(ev.get("episodes", 0), (ev.get("result") or ev).get("fitness")) for ev in evs]
        label = os.path.basename(p)[6:-5]
        series.append((label, pts, "decay" in label))
        last = (evs[-1].get("result") or evs[-1]) if evs else {}
        rows.append([e(label), str(d.get("lr")), f"{d.get('beta_end', 0):.3f}", f"{d.get('w_norm', 0):.2f}", f3(last.get("fitness")),
                     f"{round((last.get('wonder_rate') or 0) * 30)}/30"])
    base_txt = (f"<p>The checklist planner the actor starts from scores {pr['fitness']:.3f} on the same 30 test games with {round(pr['wonder_rate'] * 30)} Wonders. "
                "At 20× the learned weights grow (‖W‖ 0.69, from about 0.02 at the default) and the greedy policy changes a few choices: 14 Wonders, a gain "
                "within noise. At 50× and 100× the policy does leave the checklist, and it gets much worse (2–4 Wonders): with 96 episodes and about 4 rewarded "
                "events per game, the large steps follow noise.</p>"
                "<p><b>Large, then decaying:</b> 100× (3.0) multiplied by 0.9 after every 8 episodes, ending at 0.85–0.94 (28–31×) and averaging 1.8 (59×). "
                "It ended at test F 0.716 with 6 Wonders: no different from constant 100× (0.715, 4 Wonders) and still below the checklist alone "
                "(0.821, 12). ‖W‖ ended at 2.70 against 7.88 at constant 100×, so the decay did hold the weights back, but the early large steps had "
                "already moved the policy off the checklist in the wrong direction. No schedule tried beats the checklist by more than noise. Larger or "
                "decaying steps do not fix the actor-critic; it needs a denser, more reliable signal or many more episodes.</p>") if pr else ""
    return f"""<section id="ac"><h2>Actor-critic: larger learning rates and a decaying schedule</h2>
<p>Softmax policy over 67 macro actions with logits W·φ(s) + β·[action = the checklist's choice]; β starts at 2 (in logits: the checklist's action
is e² ≈ 7.4 times as likely as any other at the start). Default learning rate 0.03. Runs: 20×, 50×, 100× (0.6, 1.5, 3.0) and 100× decaying by 10%
every 8 episodes; 96 episodes on the 12 training games; greedy policy scored on the 30 test games.</p>
{line_chart(series, "training episodes", "test fitness (greedy policy)")}
{table(["Run", "Learning rate", "β at end", "‖W‖ at end", "Test F", "Test Wonders"], rows, num_cols=(1, 2, 3, 4, 5))}
{base_txt}</section>"""


def ab_rows(o, parts):
    """Rows of a game-by-game A/B block from v17_v18_ab.json: Wonders first, then Wonder minutes, stuck time, ΔF."""
    rows = []
    for part, nm, lab in parts:
        r = o.get(part, {}).get(nm)
        if not r:
            continue
        dt = "–" if r["wonder_dt"] is None else f"{r['wonder_dt'] / 60:+.1f} min ({r['wonder_n']} games)".replace("-", "−")
        lost = ", ".join(x.replace("_", " ") for x in r["lost"]) or "–"
        gained = ", ".join(x.replace("_", " ") for x in r["gained"]) or "–"
        rows.append([e(lab), f"{r['W_before']} → {r['W_after']}", e(gained), e(lost), dt,
                     f"{r['mech_before']['stuck']:.1f} → {r['mech_after']['stuck']:.1f}", f"{sgn(r['dF'])} ± {r['se']:.3f}"])
    return rows


AB_HEAD = ["Games", "Wonders", "Gained", "Lost", "Wonder time change (both finish)", "Stuck s / villager", "Δ F ± SE"]
AB_PARTS = [("bench50", "start", "50 benchmark games, start vector"), ("bench50", "fixes", "50 benchmark games, all fixes"),
            ("best42_test", "s5", "30 test games, best v15 vector (seed 5)"), ("best42_test", "s6", "30 test games, best v15 vector (seed 6)")]


def v16b_search_html():
    runs = search_runs()
    out = []
    for s in (5, 6):
        r = runs.get(f"hill_pool8_b4_v16b_fixes_s{s}")
        if r:
            c = r["curve"]
            out.append(f"seed {s}: {c[0]['test']['wonders']} → {c[-1]['test']['wonders']} of 30 test Wonders (test F {c[0]['test']['fitness']:.3f} → "
                       f"{c[-1]['test']['fitness']:.3f}) after {r['train_games']} training games")
    log = os.path.join(R, "more.log")
    if os.path.exists(log) and "hill_pool8_b4_v16b_fixes_s6" not in runs:
        lines = open(log).read().splitlines()
        i = max((k for k, ln in enumerate(lines) if "v16b pool8 from fixes seed 5 done" in ln), default=None)
        if i is not None:
            pts = [ln for ln in lines[i + 1:] if ln.startswith("[")]
            if pts:
                m = re.search(r"\[(.*?)\].*test ([\d.]+) W (\d+)/30", pts[-1])
                if m:
                    out.append(f"seed 6 (still running): {m.group(3)} of 30 test Wonders at {m.group(1)} (test F {m.group(2)})")
    return "; ".join(out)


def minibatch_html():
    """Queue B (18 Nov): larger minibatches. Returns (table html, sentence about minibatch 6 on v18, CEM progress or '')."""
    runs = search_runs()
    head = ["Run (top-8, from all fixes, seed 5, 288 training games)", "Games per step", "Steps", "Kept", "Training F", "Test F", "Test Wonders / 30"]
    spec = [("hill_pool8_b4_v16b_fixes_s5", "hill climbing, minibatch 6 (engine v16b)"),
            ("hill_pool8_b4_mb12_v18_fixes_s5", "hill climbing, minibatch 12 (v18)"),
            ("hill_pool8_b4_mb24_v18_fixes_s5", "hill climbing, minibatch 24 (v18)"),
            ("cem_pool8_mb12_v18_fixes_s5", "CEM, minibatch 12 (v18)")]
    rows = []
    for n, label in spec:
        r = runs.get(n)
        if not r:
            continue
        c = r["curve"]
        rows.append([e(label), str(min(r["minibatch"], 12)), str(r["generations"]), str(r["accepted"]),
                     f"{c[0]['train']['fitness']:.3f} → {c[-1]['train']['fitness']:.3f}", f"{c[0]['test']['fitness']:.3f} → {c[-1]['test']['fitness']:.3f}",
                     f"{c[0]['test']['wonders']} → {c[-1]['test']['wonders']}"])
    cem = ""
    log = os.path.join(R, "queue18b.log")
    if "cem_pool8_mb12_v18_fixes_s5" not in runs and os.path.exists(log):
        lines = open(log).read().splitlines()
        i = max((k for k, ln in enumerate(lines) if "minibatch 24 done" in ln), default=None)
        pts = [ln for ln in lines[i + 1:] if ln.startswith("[")] if i is not None else []
        m = re.search(r"\[(.*?)\].*test ([\d.]+) W (\d+)/30", pts[-1]) if pts else None
        if m:
            cem = f"CEM with minibatch 12 is still running: {m.group(3)} of 30 test Wonders at {m.group(1)} (test F {m.group(2)})."
    v18 = ""
    p = os.path.join(R, "v16bsearch_best_on_42_v18.jsonl")
    gp = os.path.join(R, "search", "hill_pool8_b4_v16b_fixes_s5", "games.jsonl")
    if os.path.exists(p) and os.path.exists(gp):
        ev = [json.loads(ln) for ln in open(p)]
        s5 = [x for x in ev if x["cand"] == 0]
        if len(s5) == 42:
            test = [x["game"] for x in s5 if x["task"] < 30]
            train = {(x["game"]["map"], x["game"]["seed"]): x["game"]["fitness"] for x in s5 if x["task"] >= 30}
            ref = {(g["map"], g["seed"]): g["fitness"] for g in (json.loads(ln) for ln in open(gp)) if g["tag"] == "trainfull:final"}
            same = sum(1 for k in ref if k in train and abs(train[k] - ref[k]) < 1e-9)
            w = sum(1 for g in test if g.get("wonder") is not None and g["wonder"] >= 0)
            v18 = (f"Played on engine v18, the minibatch-6 final scores the same on {same} of {len(ref)} training games as on v16b, so the shallows rule does "
                   f"not touch the training maps and its search would have taken the same steps on v18; on the 30 test games it finishes {w} Wonders "
                   f"(test F {sum(g['fitness'] for g in test) / 30:.3f}).")
    return table(head, rows, num_cols=(1, 2, 3, 4, 5, 6)) if rows else "", v18, cem


def samples_html():
    d = J("results_v11/scenario_samples.json")
    if not d:
        return ("Seed 0 of every map in the editor's random-map list (143 maps, including Golden Stream) is saved in the game's scenario folder as "
                "\"&lt;map&gt; 1v1 seed 0\" (tiny 2-player map). Seeds 1–9 come next.")
    full = ", ".join(m.title() for m in d["complete"])
    return (f"Every map in the editor's random-map list ({d['maps']} maps, including Golden Stream) has seed 0 saved in the game's scenario folder "
            f"as \"&lt;map&gt; 1v1 seed N\" (tiny 2-player map, the editor's Seed box set to N). <b>{len(d['complete'])} maps have all ten seeds "
            f"0–9</b>: {e(full)}. Where you had already saved seeds 1–3 (Alpine Lakes, Arabia, Border Dispute, Dorothea Quarry, Graupel), "
            f"yours count and I saved 4–9. The other {len(d['seed0_only'])} maps have seed 0 only; I paused there "
            f"(status {d['updated']}). " + content_check_html(d))


def content_check_html(d):
    checked, dup = d.get("content_checked") or [], d.get("duplicates") or {}
    if not checked:
        return ""
    ok = [m for m in checked if m not in dup]
    s = (f"I hashed the content of the saved maps (terrain, elevation, and every unit's type and position; the raw files differ even when the map "
         f"is the same): in {len(ok)} of the {len(checked)} maps checked all ten seeds are different maps.")
    for m, why in dup.items():
        s += f" {e(m.title())}: {e(why)}."
    return s


def sec_nov18():
    d = J("results_v11/v17_v18_ab.json")
    if not d:
        return ""
    col, jc, jn, sh = d["collisions"], d["jiggle_vs_collisions"], d["jiggle_vs_none"], d["shallows"]
    s50 = col["bench50"]["fixes"]
    two = d.get("twohour", {})
    names = {"start": "start", "all fixes": "all fixes", "hill_all_rs1": "hill climbing, random start", "random_all_rs1": "random search, random start",
             "cem_all_rs1": "CEM, random start", "spsa_all_rs1": "SPSA, random start", "hill_weighted_b4": "hill climbing, importance-weighted, B = 4",
             "random_weighted_b8": "random search, importance-weighted, B = 8"}
    trows = []
    for i, r in enumerate(two.get("build_v16") or []):
        o = (two.get("build_v11x") or [None] * 8)[i]
        med = lambda x: "–" if not x or x["median_min_120"] is None else f"{x['median_min_120']:.0f}"
        trows.append([e(names.get(r["vector"], r["vector"])), f"{o['W60']} → {o['W120']}" if o else "–", med(o), f"{r['W60']} → {r['W120']}", med(r)])
    af = next((r for r in two.get("build_v16") or [] if r["vector"] == "all fixes"), None)
    late = ", ".join(x.replace("_", " ") for x in af["second_hour"]) if af else ""
    ac = {os.path.basename(p)[6:-5]: json.load(open(p)) for p in glob.glob(os.path.join(R, "rl", "rl_ac_lr3.0_pergame*.json"))}
    acrow = lambda k: " → ".join(str(round(ev["wonder_rate"] * 30)) for ev in ac[k]["evals"]) if k in ac else "running"
    snr = [round(v.get("episodes_for_snr1") or 0) for v in ac.values()]
    v18_42 = sh.get("best42_test")
    mb_table, mb_v18, mb_cem = minibatch_html()
    return f"""<section id="nov18"><h2>18 Nov: walking collisions, jiggle, shallows, two-hour games, learning-rate schedules, search on v16b</h2>
<h3>Walking collisions (v17, switch AOE_V17_WALK)</h3>
<p>Until now villagers walked through each other. With the switch on, each villager takes up space: a walker that meets another steps aside
(a push vector to the side of its path), waits, and after 3 s of waiting walks through; an idle villager in the way is pushed off the path; walkers
going the same direction do not block each other; and no more villagers build at once than fit around the footprint (44 around a 5×5 Wonder).
With the switch off the build replays engine v16b exactly ({col.get('parity_identical', '?')} of 100 games identical).</p>
{table(AB_HEAD, ab_rows(col, AB_PARTS), num_cols=(1, 4, 5, 6))}
<p class="cap">Each game against engine v16b (no collisions), same vector, same seed. Stuck = seconds per villager spent wanting to move and not moving.</p>
<p><b>What it costs:</b> {s50['W_before'] - s50['W_after']} Wonders of 50 with all fixes ({s50['W_before']} → {s50['W_after']}), and Wonders that still
finish come {s50['wonder_dt'] / 60:.1f} minutes later. Stuck time goes from {s50['mech_before']['stuck']:.1f} to
{s50['mech_after']['stuck']:.1f} s per villager. That is probably more jamming than the real game has, where villagers usually get around each
other quickly, but I have not measured it in the game yet.</p>
<h3>Jiggle (switch AOE_V17_JIGGLE, on top of collisions)</h3>
<p>Your suggestion: when 4 or more villagers are within one tile of a villager, it steps 0.3–0.5 tiles to a free spot in one of 8 directions
(chosen by a fixed hash, so games stay deterministic), then resumes its path.</p>
{table(AB_HEAD, ab_rows(jc, AB_PARTS), num_cols=(1, 4, 5, 6))}
<p class="cap">Collisions + jiggle against collisions alone, game by game.</p>
<p><b>Jiggle cuts stuck time by 60–70% but does not win the Wonders back.</b> Against no collisions at all, all fixes goes
{jn['bench50']['fixes']['W_before']} → {jn['bench50']['fixes']['W_after']} with jiggle, against {s50['W_after']} without it. The jams break, but
the villagers still spend the time walking around each other. Neither switch is on by default yet; the next step is to measure crowd and stuck time
in a real game and set the push rules to match.</p>
<h3>Shallows (engine v18 = v16b on map cache v13)</h3>
<p>Your note: a Town Center can stand on the shallows of Frigid Lake, but farms cannot. The map interpreter treated ordinary shallows as water on 7 maps
(Salt Marsh 4,168 tiles, Mired 1,040, Volcanic Island, Dorothea Quarry, Shipwreck, Water Nomad, Border Dispute). Now they are land that can be walked
and built on, except farms; boats cannot sail them.</p>
{table(AB_HEAD, ab_rows(sh, AB_PARTS), num_cols=(1, 4, 5, 6))}
<p class="cap">Engine v18 against v16b, game by game. {'' if v18_42 else 'The best-vector run on the 30 test games is still running.'}</p>
<p>A correctness fix with a small gain (all fixes {sh['bench50']['fixes']['W_before']} → {sh['bench50']['fixes']['W_after']}: Mired 7000 now
finishes). Adopted: the engine source now reads map cache v13 by default.</p>
<h3>Scenario Editor samples</h3>
<p>{samples_html()} These are the real game's own terrain, elevation and resource placement, to check the map interpreter against and to fit the
elevation model (N21).</p>
<h3>Two-hour games</h3>
{table(["Vector", "build v11x: Wonders by 60 → 120 min", "v11x median minute", "build v16: Wonders by 60 → 120 min", "v16 median minute"], trows, num_cols=(1, 2, 3, 4))}
<p class="cap">The same 30 test games played to 7,200 s. "Wonders by 60 → 120 min" counts Wonders finished in the first hour and in both hours.</p>
<p><b>Given two hours, the all-fixes vector on engine v16 finishes {af['W120'] if af else '?'} of 30</b> ({af['W60'] if af else '?'} within the hour).
The failures in an hour are about speed, not about the Wonder being impossible. Second-hour Wonders: {e(late)}. Three of the four
random-start finals (hill climbing, CEM, SPSA) finish 0–1 Wonders in an hour and 3–10 in two: slow economies rather than broken ones. The
random-search final is the exception on engine v16 (14 in an hour, 28 in two).</p>
<h3>Actor-critic: 100× learning rate decayed after every game</h3>
<p>Test Wonders (of 30) of the greedy policy every 32 episodes: decayed 10% per game: {acrow('lr3.0_pergame0.9')}; decayed 2% per game:
{acrow('lr3.0_pergame0.98')}; decayed 0.5% per game (512 episodes): {acrow('lr3.0_pergame0.995')}. The checklist the actor starts from: 12.</p>
<p><b>Why the curves are flat from the start:</b> the gradient noise. One update averages 8 episodes, but a gradient estimate needs
{min(snr) if snr else '?'}–{max(snr) if snr else '?'} episodes to reach a signal-to-noise ratio of 1 (measured from the per-episode gradients). So every
update is mostly noise. A large step moves the policy in a random direction, and the decay then freezes it there: at 10% per game the rate is
about 4% of its start after 30 games. A plateau here means the learning stopped, not that it converged. To learn, an update needs about
{(min(snr) // 8) if snr else '?'}–{(max(snr) // 8) if snr else '?'}× more episodes, or a less noisy signal (a baseline per state, or common random
seeds across the episodes compared).</p>
<h3>Search on engine v16b</h3>
<p>Top-8 hill climbing from all fixes (same split, budget and settings as the v15 runs): {v16b_search_html()}. On v15 the same searches ended at
23 and 22.</p>
<h3>Larger minibatch</h3>
<p>Your point that the steps need a larger batch: the same top-8 hill climbing with 12 and 24 games per step instead of 6, and CEM with 12
(engine v18, same seed and budget).</p>
{mb_table}
<p class="cap">"Games per step" is what each step actually used. Kept = steps accepted. Training F is on all 12 training games.</p>
<p><b>Minibatch 24 was not a larger batch.</b> The training split has only 12 games (8 maps at one seed and 4 generator seeds), and a minibatch
cannot be larger than the set it is drawn from, so 24 became 12. The two runs are the same game for game. With the whole training set in every step,
a step costs 60 games (the incumbent and 4 candidates, 12 games each), so the budget buys 5 steps instead of 10. One was kept: training F rose,
test F did not move. {mb_v18} {mb_cem}</p>
<p>So with 12 training games the limit is the training set, not the noise of the minibatch: the full-batch numbers are exact on those 12 games
(the engine is deterministic) and still say little about the 30 test games. A fair test of larger batches needs a larger training set, for example
8 maps × 4 seeds + 16 generator seeds = 48 games, with minibatches 6, 12, 24 and 48. I have not run that yet.</p>
</section>"""


def sec_elo():
    d = J("results_v11/elo_v11.json")
    if not d:
        return ""

    def rows(pool, keep=None):
        rs = d[pool]["rows"]
        if keep:
            rs = rs[:keep[0]] + [r for r in rs if r["player"] == "start" and r not in rs[:keep[0]]] + rs[-keep[1]:]
        return [[e(r["player"].replace("_", " ")), f"{r['elo']:.0f}", f"{r['lo']:.0f} – {r['hi']:.0f}", f"{100 * r['score']:.0f}%", str(r["wonders"]),
                 "–" if r["mean_wonder_min"] is None else f"{r['mean_wonder_min']:.1f}"] for r in rs]
    head = ["Vector (final of a search run)", "Elo", "90% interval", "Score", "Wonders / 30", "Mean Wonder minute"]
    v11 = d["v11x"]
    return f"""<section id="elo"><h2>1v1 round robin (Elo)</h2>
<p>Every pair of vectors races on each of the 30 held-out test games: same map, seed and civilization. The side whose Wonder finishes first wins;
a finished Wonder beats an unfinished one; if neither finishes, the higher fitness (age reached plus progress) wins. The two sides do not
interact in this Wonder-race model, so these are the games already played, compared pairwise; no new games were needed. Ratings: Bradley–Terry
fit, Elo scale (+400 = 10:1 odds), the start vector (or all fixes) at 1000; intervals from 400 resamples of the 30 games.</p>
<h3>Engine v16b</h3>
{table(head, rows("v16b"), num_cols=(1, 2, 3, 4, 5))}
<h3>Engine v15</h3>
{table(head, rows("v15"), num_cols=(1, 2, 3, 4, 5))}
<h3>Build v11x ({v11['players']} vectors; top 12, the start vector and bottom 5)</h3>
{table(head, rows("v11x", (12, 5)), num_cols=(1, 2, 3, 4, 5))}
<p><b>What the ratings add to the Wonder counts:</b> they also count how fast a Wonder comes and how far a failing game got. The seed-5
v16b search has one Wonder fewer than seed 6 (27 against 28) but beats it 16–13 with one draw: of the 26 games both finish, its Wonder comes
first in 14 and seed 6's in 11 (one tie). The two are within each other's interval. On v11x, the best searches (importance-weighted hill
climbing with B = 8, top-8 hill climbing, importance-weighted random search) sit 200–260 points above the start vector, odds of about 3:1 to
4.5:1 per race. Random search over all coordinates never kept a move, so it rates exactly 1000 like the start vector it
returned. The collapsed CEM runs sit at 370–690. Random-start vectors finish 0–1 Wonders yet rate near 1000: they lose the races the start
vector finishes but win many of the unfinished ones on progress, which the win rule rewards.</p>
</section>"""


def sec_real():
    runs = {n: r for n, r in search_runs().items() if n.startswith("real_")}
    if not runs:
        return ""
    rows = []
    for n, r in sorted(runs.items()):
        c = r["curve"]
        rows.append([e(n[5:].replace("_", " ")), str(r["generations"]), f"{c[0]['test']['wonders']} → {c[-1]['test']['wonders']} of {c[-1]['test']['games']}",
                     f"{c[0]['test']['fitness']:.3f} → {c[-1]['test']['fitness']:.3f}", f"{c[0]['train']['fitness']:.3f} → {c[-1]['train']['fitness']:.3f}"])
    return f"""<section id="real"><h2>Real maps (saved Scenario Editor samples)</h2>
<p>Every search method again, on the {len(runs)} runs finished so far, trained and tested on the real saved maps: 13 training games (8 maps, real seeds 0–1), 48 test games
(12 other maps, seeds 2–5), 288 training games each, one hour per game, start = all fixes (30 of 48 test Wonders before any search). Runs named f1–f3 use other random train/test map folds (40–44 test games). Maps and seeds are the
editor's own; the one-player version is the 1v1 file with player 2 removed (terrain elevation and cliffs are not modelled).</p>
{table(["Run", "Steps", "Test Wonders", "Test F", "Training F"], rows, num_cols=(1, 2, 3, 4))}
<p class="cap">Log: results_v11/master_real.log; more runs are still being added.</p></section>"""


def sec_f2():
    d = J("results_v11/fitness_f2.json")
    if not d:
        return ""
    rows = [[e(k.split(": ", 1)[1]), f"{v['auc']:.2f}", f"{100 * v['within_game']:.0f}%", f"{v['brier']:.3f}"] for k, v in d["models"].items()]
    b = d["models"]["B: log resources + explored + techs"]
    a = d["models"]["A: age only"]
    v = d["models"]["D: villagers only"]
    m = d.get("F2_villagers_model")
    pv = lambda n: 1 / (1 + math.exp(-((n - m["mean"][0]) / m["scale"][0] * m["coef"][0] + m["intercept"])))
    coef = dict(zip(d["F2_model"]["features"], d["F2_model"]["coef"]))
    return f"""<section id="f2"><h2>Fitness F2: what in an unfinished game predicts a Wonder later?</h2>
<p>Your proposal: late Imperial does not help much; what matters is resources (log scale), map explored and technologies researched. To test it
I used the two-hour games: {d['games']} of them had no Wonder at 60 minutes, and {d['finish_in_second_hour']} of those finished one by 120
minutes. Logistic models on the state at 60 minutes, each scored on maps it never saw (one map held out at a time):</p>
{table(["Features at 60 minutes", "AUC across maps", "Ranks the later finisher first (same game)", "Brier"], rows, num_cols=(1, 2, 3))}
<p class="cap">AUC: chance that a game that later finishes scores above one that does not (0.5 = coin flip). "Same game": two vectors on
the same map and seed where exactly one finishes in the second hour ({d['models']['A: age only']['within_pairs']} pairs). This second
column is what matters when F compares search candidates.</p>
<p><b>You were right about age:</b> the age reached, which F's partial credit uses, predicts almost nothing across maps (AUC {a['auc']:.2f})
and picks the later finisher in only {100 * a['within_game']:.0f}% of same-game pairs. Your three features do better ({b['auc']:.2f};
{100 * b['within_game']:.0f}%), almost all of it from resources: the weights are {coef['log_res']:.2f} for log resources,
{coef['techs']:.2f} for techs and {coef['explored']:.2f} for exploration, which adds nothing once resources are known. <b>The best single
predictor is the number of villagers</b> ({v['auc']:.2f}; {100 * v['within_game']:.0f}%): with 40 villagers at 60 minutes a game finishes
in the next hour {100 * pv(40):.0f}% of the time, with 60 {100 * pv(60):.0f}%, with 100 {100 * pv(100):.0f}%. Adding the other features to
villagers makes held-out predictions slightly worse.</p>
<p><b>Proposed F2:</b> unchanged when the Wonder finishes within the hour (1 + time saved / 3,600); otherwise 0.999 × the predicted chance
of a Wonder within the next hour, from the villager count (or from your three features, if you prefer them). Next step: rerun the top-8
search on engine v18 with F2 as its training reward and compare test Wonders against the same search on F.</p>
</section>"""


def moved_table(rows, k=12):
    out = []
    for t in rows[:k]:
        fmt = (lambda v: f"{v:g}") if t["int"] else (lambda v: f"{v:.2f}")
        name = t["name"] + (f" ({t['age']})" if t.get("age") else "")
        out.append([f"<code>{e(name)}</code>", e(t["desc"]), f"{fmt(t['start'])} → {fmt(t['final'])}", f"{t['pct_range']:+.1f}%".replace("-", "−"),
                    "micro" if t["micro"] else "macro"])
    return table(["Parameter", "What it does", "Start → final", "Move (share of range)", "Kind"], out, num_cols=(2, 3))


def sec_phase():
    runs = search_runs()
    p1, p4 = runs.get("phase1_weighted_b4"), runs.get("phase4_weighted_b4")
    if not p1 or not p4:
        return '<section id="phase"><h2>Per-age villager behaviour (HRL-lite)</h2><p class="pending">Running.</p></section>'
    P = J("results_v11/paired_v11.json") or {"vs_start": {}, "pairs": {}}
    M = J("results_v11/moved_v11.json") or {}
    A = J("results_v11/ablate_v11.json")
    v1, v4, pr = P["vs_start"].get("phase1_weighted_b4"), P["vs_start"].get("phase4_weighted_b4"), P["pairs"].get("phase4_weighted_b4 vs phase1_weighted_b4")
    series = [("one set, test", [(p["train_games"], p["test"]["fitness"]) for p in p1["curve"]], False),
              ("one set per age, test", [(p["train_games"], p["test"]["fitness"]) for p in p4["curve"]], False),
              ("one set, training", [(p["train_games"], p["train"]["fitness"]) for p in p1["curve"]], True),
              ("one set per age, training", [(p["train_games"], p["train"]["fitness"]) for p in p4["curve"]], True)]
    rows = []
    for lab, r, v, n in (("one set for the whole game", p1, v1, "31"), ("one set per age", p4, v4, "124 (4 × 31)")):
        c0, c1 = r["curve"][0], r["curve"][-1]
        rows.append([e(lab), n, f"{r['accepted']} of {r['generations']}", f"{c0['train']['fitness']:.3f} → {c1['train']['fitness']:.3f}",
                     f"{c0['test']['fitness']:.3f} → {c1['test']['fitness']:.3f}", pfmt(v), wfmt(v)])
    w = M.get("hill_weighted_b4", [])
    n_macro = sum(not t["micro"] for t in w)
    abl = ""
    if A:
        ma, mi = A["macro_only"], A["micro_only"]
        abl = f"""<p><b>Ablation, on the same 30 test games</b> (analysis of an already chosen vector, nothing selected with it): the start vector with only
the run's {n_macro} macro changes scores {ma['fitness']:.3f} with {ma['wonders']} Wonders ({pfmt(ma['vs_start'])} against the start vector,
{pfmt(ma['vs_full'])} against the full vector); with only its {len(w) - n_macro} micro changes, {mi['fitness']:.3f} with {mi['wonders']} Wonders
({pfmt(mi['vs_start'])} against the start vector). So the macro changes carry about four fifths of the gain and the micro changes alone carry none.
The gap between macro-only and the full vector is within noise, so these games cannot say whether the micro changes add anything on top.</p>"""
    else:
        abl = '<p class="pending">Ablation running: the start vector with only the macro changes, and with only the micro changes, on the 30 test games.</p>'
    return f"""<section id="phase"><h2>Per-age villager behaviour (HRL-lite): one set, or one per age?</h2>
<p>The matched comparison from the HRL note. Both arms search only the 31 villager-behaviour (micro) parameters; the macro parameters (build order,
how many villagers on each resource, when to age up) stay at the start vector's values. The search rule is the one that worked above:
importance-weighted hill climbing, 4 parameters per step, 288 training games, same seed. Engine v12, whose start vector scores 0.767 on test with 11 of
30 Wonders. <b>One set:</b> 31 numbers for the whole game. <b>One per age:</b> 4 × 31 numbers; the engine switches to the next age's set at each
age-up, which makes each age an option with a fixed end. The per-age sets start equal to the start vector's, so both arms start from the same play.</p>
{line_chart(series, "training games played", "fitness")}
{table(["Arm", "Numbers searched", "Moves kept", "Train F (12 games)", "Test F (30)", "Δ test F ± SE", "Test Wonders"], rows, num_cols=(1, 2, 3, 4, 5))}
<p><b>Neither arm improved on the start vector on held-out games, and one set per age was no better than one set</b>: {pfmt(pr)} game by game,
{pr['wonders_ref']} and {pr['wonders']} Wonders ({pr['wonders_gained']} games gained a Wonder, {pr['wonders_lost']} lost one). Training fitness rose in
both, so the kept moves again fit the 6-game minibatches without carrying over. With 4 times as many numbers and the same 10 steps, each per-age
number was tried less often; that arm kept 4 moves against 6. A larger budget might separate them; at this budget there is nothing to separate.</p>
<h3>Where the gains are: macro, not micro</h3>
<p>The search that did help, importance-weighted over all 119 parameters (+0.126 on test), changed {len(w)} parameters as the engine reads them
(whole numbers rounded); {n_macro} of them are macro:</p>
{moved_table(w)}
{abl}
<p>The two micro-only arms changed hunting and scouting details instead: with one set, the scout pushes deer to 3.7 tiles of the Town Center
instead of 5.5 and boar lurers turn back sooner; with one set per age, the Feudal scouting route is cut from 150 to 111 s.
Value-model subgoal rewards were not tried: before 30 minutes the value models order similar vectors on the same map no better than knowing the
current age (see Value models), so as a reward they would mostly add noise.</p></section>"""


def sec_difficulty():
    d = J("results_v11/difficulty.json")
    if not d:
        return ""
    rows = [[e(x["map"].replace("_", " ")), f"{x['difficulty']:.2f}", f"{100 * x['wonder_share']:.0f}%", str(x["games"]),
             e(x["best_method"].replace("_", " ")), f3(x["best_F"])] for x in d]
    return f"""<section id="difficulty"><h2>How hard is each map? A rating from every method</h2>
<p>Every method's final vector (start vector, all fixes, and the seven hill-climbing runs) on every game of the new split: test maps have 2 seeds,
training maps 1, the generator 10. Difficulty = 1 − mean of min(F, 1), so 0 means every method finished the Wonder and 1 means nothing was done.
Wonder share = finished games out of all (method, game) pairs. Engine v11.</p>
{table(["Map", "Difficulty", "Wonder share", "Games", "Best method", "Its F"], rows, num_cols=(1, 2, 3, 5))}
<p>Graupel, Chaos Pit and Pilgrims are hard for every method (no Wonder in any game): their problems are in the map or the engine (a resource-less
start, a cut-off start region, ship starts), not in the parameters. v12 fixes part of Graupel and Shipwreck.</p></section>"""


def civ_sens_html():
    d = J("results_v11/civ_sensitivity.json")
    if not d:
        return ""
    civs = list(d["base"].keys())
    rows = [[e(k)] + [f"{v[c]:+.3f}" for c in civs] for k, v in d["effects"].items()]
    return f"""<h3>Do parameters stop mattering when a civilization makes them irrelevant?</h3>
<p>Each parameter moved up and down by 10% of its range from the start vector, on the same 6 generator test seeds, under each civilization. Cells are
the larger change in mean fitness. Start vector: {', '.join(f"{c} {d['base'][c]:.3f}" for c in civs)}.</p>
{table(["Parameter"] + [c.title() for c in civs], rows, num_cols=tuple(range(1, len(civs) + 1)))}
<p><b>Yes for the Huns:</b> all three house parameters change nothing (exactly 0), as they should with no houses. <b>Partly for the Khmer:</b> the
distance a farm may be from a drop site matters little for them (+0.06, against −0.40 for the Britons), since Khmer farmers drop food where they
stand; parameters that keep space free for farms and set how many farms to build still matter, and so do houses (Khmer need them).</p>"""


def sec_civ():
    b = J("results_v11/search/bench.json")
    if not b:
        return ""
    rows = [[e(c), f3(d["start"]["fitness"]), f"{d['start']['wonders']}/6", f3(d["all_fixes"]["fitness"]), f"{d['all_fixes']['wonders']}/6"] for c, d in b["civ"].items()]
    return f"""<section id="civs"><h2>Every civilization on the 6 generator test seeds</h2>
{table(["Civilization", "F start", "Wonders start", "F all fixes", "Wonders all fixes"], rows, num_cols=(1, 2, 3, 4))}
<p>Huns (no houses, −100 wood) and Khmer (no age buildings needed, farmers ×0.95 but drop food in place) are the weakest with the start vector
(4/6 and 3/6 Wonders). The start vector's build order was tuned for a house-and-mill economy: it still builds houses and age buildings these
civilizations do not need. With the five stall fixes every civilization finishes 6/6. Huns and Khmer are now in both the training and the test
games of the new split.</p>{civ_sens_html()}</section>"""


def sec_landings():
    t = J("results_v11/landing_table.json")
    if not t:
        return ""
    rows = []
    for m, d in sorted(t.items()):
        st_ = d["start"]
        cell0 = f"{st_.get('trees', 0)} / {st_.get('gold', 0)} / {st_.get('stone', 0)} / {st_.get('food', 0)}"
        ls = d["landings"]
        cells = [f"{int(x['t'])} s: {x['trees']} / {x['gold']} / {x['stone']} / {x['food']}" for x in ls[:3]]
        cells += [""] * (3 - len(cells))
        rows.append([e(m.replace("_", " ")), cell0] + cells + [str(len(ls)), str(d["ferry_checks"]), f3(d["fitness"])])
    return f"""<section id="landings"><h2>Landings per map</h2>
<p>Engine v11, all-fixes vector, game seed 7000. Each cell is trees / gold tiles / stone tiles / food sources reachable on foot (trees only at a forest
edge). Landing 0 is the start; landings 1–3 are the first three unloads, with the game time. "Checks" counts ferry checks that looked for a destination.</p>
{table(["Map", "Landing 0 (start)", "Landing 1", "Landing 2", "Landing 3", "Landings", "Checks", "F"], rows, num_cols=(5, 6, 7))}
<p>Two problems stand out. When no drop point passes the landing check, the policy falls back to the engine's choice, and those landings are often nearly
empty: Pilgrims' first landing reaches 0 trees and its third 655; Migration's one trip reaches 4 gold tiles and nothing else. And ferry checks run every
120 s on land maps too (20–27 per game), which costs time without effect. Fixing both is next on the ship-start list.</p>
<p><b>Ferry checks.</b> They run on maps with lakes or sea where the AI owns a ship. When nothing passes, they cost only computing time.</p>
<p><b>Empty landings: one fix tried and not adopted (17 Nov evening).</b></p>
<ul class="tight">
<li><b>The problem on Pilgrims (v15).</b> The party settles 54 s in, on a 219-tile landing island with 48 trees and no gold or stone. That
landing failed the resource check, but a mine had already been seen somewhere, which is enough for the policy to settle. The island cannot hold
enough houses, so the player stays at 10 villagers for the hour.</li>
<li><b>Rule tried (v16).</b> Do not settle on land with fewer than 400 walkable tiles while the transport can still look elsewhere, for up to 4
landings.</li>
<li><b>Result.</b> It moved the Town Center to 76 s after three landings, but on seed 7001 the player then stayed in the Dark Age (all fixes 0.487
→ 0.075). Kept in the code, off by default (AOE_V16_LANDING).</li>
</ul>
<p>The policy also has a tunable alternative, <code>landing_explore_s</code>: seconds to explore after a landing before settling, 0 in the start
vector. Set to 120 or 240 s with the all-fixes vector, it only delays the Town Center (174 s, 294 s) on the same island, which has enough trees to
pass, and both seeds score lower (0.28–0.37). So Pilgrims needs a landing chooser that aims for the mainland. Our map may also differ from the real
one; Pilgrims is on the Scenario Editor list.</p></section>"""


def sec_clips():
    src = os.path.join(R, "clips")
    vids = sorted(glob.glob(os.path.join(src, "*.mp4")))
    vids = [v for v in vids if os.path.getsize(v) > 50000 and os.path.exists(v[:-4] + ".json")]
    if not vids:
        return '<section id="clips"><h2>Clips</h2><p class="pending">Rendering.</p></section>'
    os.makedirs(os.path.join(SITE, "clips"), exist_ok=True)
    groups = {"v12": {}, "v15": {}}
    for v in vids:
        base = os.path.basename(v)[:-4]
        method, tag = base.split("__")
        meta = json.load(open(v[:-4] + ".json"))
        shutil.copy(v, os.path.join(SITE, "clips", base + ".mp4"))
        g = "v15" if method.startswith("v15_") else "v12"
        groups[g].setdefault(tag, []).append((method.replace("_", " ").replace("v15 ", ""), base, meta))
    order = ["start vector", "all fixes", "best search", "hill importance-weighted", "hill top-ranked", "checklist planner", "MCTS planner"]
    out = []
    for g, title in (("v15", "Engine v15 (now): game-AI Wonder rules, collision, Wonder-site and farm fixes"),
                     ("v12", "Engine v12 (earlier this morning)")):
        if groups[g]:
            out.append(f"<h3>{e(title)}</h3>" + clip_blocks(groups[g], order))
    return f"""<section id="clips"><h2>Clips: every method on the same maps</h2>
<p>2-hour games at 240×, camera on the player's base (its Town Center, or its villagers before there is one), then on the Wonder. Each clip
ends with a card giving the result and the age times. The v15 clips use the newest engine; compare them with the v12 clips of the same vector
and map below.</p>{''.join(out)}</section>"""


def clip_blocks(by_map, order):
    blocks = []
    for tag, items in by_map.items():
        items.sort(key=lambda t: order.index(t[0]) if t[0] in order else 99)
        cells = []
        for method, base, meta in items:
            mmss = lambda t: f"{int(t) // 60}:{int(t) % 60:02d}"  # noqa: E731
            ages = meta.get("age_at") or {}
            at = ", ".join(f"{k.title()} {mmss(v)}" for k, v in ages.items() if v is not None)
            if meta.get("wonder_done") is not None:
                res = f"Wonder at {mmss(meta['wonder_done'])}" + (f" ({at})" if at else "")
            else:
                res = f"no Wonder in 2 h, reached {meta.get('age', '?').title()}" + (f" ({at})" if at else "")
            cells.append(f"""<figure class="clip"><video controls preload="none" src="clips/{base}.mp4"></video>
<figcaption><b>{e(method)}</b> {e(res)}</figcaption></figure>""")
        name = items[0][2].get("map", tag)
        blocks.append(f"<h4>{e(name)}</h4><div class=\"clips\">{''.join(cells)}</div>")
    return "".join(blocks)


def read_answers():
    p = os.path.join(R, "answers_sections.html")
    return open(p).read() if os.path.exists(p) else '<section id="answers"><h2>Answers</h2><p class="pending">Being written.</p></section>'


CSS = """
:root { --bg:#f6f7f9; --panel:#ffffff; --ink:#1b2127; --muted:#5d6873; --line:#dde2e7; --accent:#2a5bd7; --accent2:#c2410c; --good:#15803d;
  --s0:#2a5bd7; --s1:#c2410c; --s2:#15803d; --s3:#7c3aed; --s4:#a16207; --s5:#0e7490;
  --display:"Space Grotesk", system-ui, sans-serif; --body:"Inter", system-ui, -apple-system, "Segoe UI", sans-serif; --mono:"JetBrains Mono", ui-monospace, Menlo, monospace; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#111418; --panel:#181d22; --ink:#e7ebef; --muted:#9aa5b1; --line:#2a3139; --accent:#7aa2ff; --accent2:#fb923c; --good:#4ade80;
  --s0:#7aa2ff; --s1:#fb923c; --s2:#4ade80; --s3:#c4a1ff; --s4:#facc15; --s5:#5eead4; color-scheme: dark; } }
:root[data-theme="dark"] { --bg:#111418; --panel:#181d22; --ink:#e7ebef; --muted:#9aa5b1; --line:#2a3139; --accent:#7aa2ff; --accent2:#fb923c; --good:#4ade80;
  --s0:#7aa2ff; --s1:#fb923c; --s2:#4ade80; --s3:#c4a1ff; --s4:#facc15; --s5:#5eead4; color-scheme: dark; }
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--ink); font-family: var(--body); font-size: 15px; line-height: 1.6; }
.wrap { max-width: 980px; margin: 0 auto; padding-block: 26px 70px; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); display: grid; gap: 26px; }
header h1 { font-family: var(--display); font-size: clamp(28px, 5vw, 40px); margin: 0 0 6px; line-height: 1.1; }
header p { margin: 0; color: var(--muted); max-width: 70ch; }
nav.toc { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 14px; }
nav.toc a { color: var(--accent); text-decoration: none; }
section { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 18px 20px 22px; display: grid; gap: 12px; min-width: 0; }
h2 { font-family: var(--display); font-size: 23px; margin: 0; text-wrap: balance; }
h3 { font-size: 15.5px; margin: 8px 0 0; }
h4 { font-size: 14px; margin: 4px 0 0; color: var(--muted); font-weight: 600; }
p, li { max-width: 78ch; }
p { margin: 0; }
ul.tight, ol.tight { margin: 0; padding-left: 20px; display: grid; gap: 6px; }
code { font-family: var(--mono); font-size: 13px; background: var(--bg); border: 1px solid var(--line); border-radius: 4px; padding: 0 4px; overflow-wrap: anywhere; }
.tbl { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); font-weight: 600; }
td.num { font-variant-numeric: tabular-nums; white-space: nowrap; }
.chart { width: 100%; max-width: 760px; height: auto; }
.chart .grid { stroke: var(--line); stroke-width: 1; }
.chart .tick, .chart .leg { fill: var(--muted); font-size: 11px; font-family: var(--body); }
.chart .axis { fill: var(--ink); font-size: 12px; font-family: var(--body); }
.chart .ln { fill: none; stroke-width: 2; }
.chart .ln.dash { stroke-dasharray: 5 4; }
.chart .s0 { stroke: var(--s0); fill: var(--s0); } .chart .s1 { stroke: var(--s1); fill: var(--s1); } .chart .s2 { stroke: var(--s2); fill: var(--s2); }
.chart .s3 { stroke: var(--s3); fill: var(--s3); } .chart .s4 { stroke: var(--s4); fill: var(--s4); } .chart .s5 { stroke: var(--s5); fill: var(--s5); }
.chart path.ln { fill: none; }
.chart .pt { stroke: var(--panel); stroke-width: 1.5; }
.cap { font-size: 13px; color: var(--muted); }
.pending { color: var(--accent2); font-style: italic; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
.kpi { border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
.kv { font-family: var(--display); font-size: 24px; font-variant-numeric: tabular-nums; }
.kl { font-size: 13px; color: var(--muted); }
.pairs { display: grid; gap: 16px; }
figure.pair { margin: 0; display: grid; gap: 6px; }
.pimgs { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.pimgs img { width: 100%; border: 1px solid var(--line); border-radius: 6px; background: #fff; }
figcaption { font-size: 13px; color: var(--muted); }
.qa { display: grid; gap: 10px; }
.q { border-left: 3px solid var(--accent); padding: 2px 0 2px 12px; display: grid; gap: 6px; }
.q > .ask { font-weight: 600; }
.q > .ask .quote { font-weight: 400; color: var(--muted); }
.status { display: inline-block; font-size: 11.5px; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; border-radius: 999px; padding: 1px 8px; margin-left: 6px; }
.st-done { background: color-mix(in srgb, var(--good) 18%, transparent); color: var(--good); }
.st-part { background: color-mix(in srgb, var(--accent2) 18%, transparent); color: var(--accent2); }
.st-todo { background: var(--bg); color: var(--muted); border: 1px solid var(--line); }
.clips { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 12px; }
figure.clip { margin: 0; display: grid; gap: 4px; min-width: 0; }
figure.clip video { width: 100%; border-radius: 6px; border: 1px solid var(--line); background: #000; }
@media (max-width: 560px) { .pimgs { grid-template-columns: 1fr; } }
"""


def main():
    body = [sec_summary(), sec_engine(), sec_v13(), sec_v14(), sec_v15(), sec_search15(), sec_v16(), sec_nov18(), sec_elo(), sec_f2(), sec_real(), sec_maps(), sec_landings(), sec_difficulty(), sec_civ(), sec_blocks(), sec_methods(), sec_surrogate(), sec_random_starts(), sec_ac(), sec_phase(),
            sec_value(), sec_clips(), read_answers()]
    toc = "".join(f'<a href="#{i}">{t}</a>' for i, t in [("summary", "Summary"), ("engine", "Engine v11"), ("v13", "Engine v13"), ("v14", "Engine v14"), ("v15", "Engine v15"), ("search15", "Search on v15"), ("v16", "Engine v16"), ("nov18", "18 Nov results"), ("elo", "1v1 Elo"), ("f2", "Fitness F2"), ("real", "Real maps"), ("maps", "Maps"), ("landings", "Landings"), ("difficulty", "Difficulty"), ("civs", "Civilizations"),
                                                          ("blocks", "Block size"), ("methods", "Other methods"), ("surrogate", "Surrogate rewards"), ("randstart", "Random starts"), ("ac", "Actor-critic"), ("phase", "Per-age micro"),
                                                          ("value", "Value models"), ("clips", "Clips"), ("answers", "Answers")])
    page = f"""<title>Wonder Race v11 Report</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@500;700&family=JetBrains+Mono&display=swap">
<style>{CSS}</style>
<div class="wrap">
<header><h1>Wonder Race v11 Report</h1>
<p>Engine and map fixes from the night of 17 Nov 2026, the overnight experiments, and an answer to every question from 17 Nov. Game seconds
unless marked; F = fitness of one 1-hour Wonder-race game.</p></header>
<nav class="toc" aria-label="Sections">{toc}</nav>
{''.join(body)}
</div>"""
    open(os.path.join(SITE, "index.html"), "w").write(page)
    print("wrote", os.path.join(SITE, "index.html"), f"{len(page) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
