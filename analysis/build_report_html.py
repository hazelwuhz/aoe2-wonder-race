"""Build results_v4/site/index.html from the JSON outputs (15 Nov 2026). Re-run after any job finishes."""
from __future__ import annotations

import csv
import html
import json
import os
import shutil
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results_v4")
SITE = os.path.join(R, "site")


def load(name, default=None):
    p = os.path.join(R, name)
    try:
        return json.load(open(p))
    except Exception:
        return default


def f(x, d=0, pct=False):
    if x is None:
        return "–"
    if pct:
        return f"{100 * x:.0f}%"
    return f"{x:,.{d}f}"


E = html.escape

LABEL = {
    "start vector [rand:1]": "Start vector (no learning)",
    "start vector [rand:2]": "Start vector (no learning)",
    "rand_1_all_random_mean": "Random search · all 103",
    "rand_1_all_hill_mean": "Hill climb · all 103",
    "rand_1_all_cem_mean": "CEM · all 103",
    "rand_1_all_spsa_mean": "SPSA · all 103",
    "rand_1_all_reinforce_mean": "REINFORCE (parameter space) · all 103",
    "rand_1_all_cem_cvar25": "CEM · all 103 · worst-quarter training",
    "rand_1_macro_hill_mean": "Hill climb · macro 72",
    "rand_1_micro_random_mean": "Random search · micro 31",
    "rand_1_micro_hill_mean": "Hill climb · micro 31",
    "rand_1_micro_cem_mean": "CEM · micro 31",
    "rand_1_micro_spsa_mean": "SPSA · micro 31",
    "rand_1_micro_reinforce_mean": "REINFORCE · micro 31",
    "rand_1_micro_random_mean_after_macrohill": "Hill macro → random micro",
    "rand_1_micro_hill_mean_after_macrohill": "Hill macro → hill micro",
    "rand_1_micro_cem_mean_after_macrohill": "Hill macro → CEM micro",
    "rand_2_all_hill_mean": "Hill climb · all 103",
    "rand_2_all_cem_mean": "CEM · all 103",
    "rand_2_all_reinforce_mean": "REINFORCE · all 103",
}


def label(name):
    if name in LABEL:
        return LABEL[name]
    n = name.replace(" [rand:1]", "").replace(" [rand:2]", "")
    return {"prior": "Prior checklist (macro actions)", "mcts": "MCTS, 4 sims", "ac": "Actor-critic (trained on train maps)",
            "acmcts": "Actor-critic + MCTS", "prior+micro": "Prior checklist + searched micro", "mcts+micro": "MCTS + searched micro",
            "ac+micro": "Actor-critic + searched micro", "acmcts+micro": "Actor-critic + MCTS + searched micro"}.get(n, n)


def bar_chart(rows, key, title, fmt=lambda v: f(v, pct=True), maxv=None, ref=None):
    """Horizontal bars, one per method. rows: list of (label, value, group). ref: start-vector value line."""
    rows = [r for r in rows if r[1] is not None]
    if not rows:
        return ""
    W, lh, left, right = 760, 26, 290, 70
    H = lh * len(rows) + 34
    mx = maxv or max(r[1] for r in rows) or 1
    sx = lambda v: left + (W - left - right) * (v / mx)
    out = [f'<figure class="chart"><figcaption>{E(title)}</figcaption><div class="scroll"><svg viewBox="0 0 {W} {H}" role="img" aria-label="{E(title)}">']
    for t in range(0, 5):
        v = mx * t / 4
        x = sx(v)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="6" y2="{H - 24}" class="grid"/>'
                   f'<text x="{x:.1f}" y="{H - 8}" class="tick" text-anchor="middle">{E(fmt(v))}</text>')
    for i, (lab, v, grp) in enumerate(rows):
        y = 10 + i * lh
        x0 = sx(0)
        w = max(0.0, sx(v) - x0)
        out.append(f'<text x="{left - 10}" y="{y + 13}" class="lab" text-anchor="end">{E(lab)}</text>'
                   f'<g class="mark"><title>{E(lab)}: {E(fmt(v))}</title>'
                   f'<rect x="{x0:.1f}" y="{y + 2}" width="{w:.1f}" height="{lh - 10}" rx="3" class="s-{grp}"/>'
                   f'<rect x="0" y="{y}" width="{W}" height="{lh}" fill="transparent"/></g>'
                   f'<text x="{x0 + w + 6:.1f}" y="{y + 13}" class="val">{E(fmt(v))}</text>')
    if ref is not None:
        xr = sx(ref)
        out.append(f'<line x1="{xr:.1f}" x2="{xr:.1f}" y1="4" y2="{H - 24}" class="ref"/>')
    out.append("</svg></div></figure>")
    return "".join(out)


def curve_chart(series, title):
    """Best-so-far training fitness vs candidates; series: list of (label, [values], cls)."""
    W, H, l, r, t, b = 760, 300, 54, 170, 14, 40
    allv = [v for _, vals, _ in series for v in vals]
    if not allv:
        return ""
    lo, hi = min(allv) - 0.01, max(allv) + 0.01
    n = max(len(v) for _, v, _ in series)
    sx = lambda i: l + (W - l - r) * (i / max(1, n - 1))
    sy = lambda v: t + (H - t - b) * (1 - (v - lo) / (hi - lo))
    out = [f'<figure class="chart"><figcaption>{E(title)}</figcaption><div class="scroll"><svg viewBox="0 0 {W} {H}" role="img" aria-label="{E(title)}">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        out.append(f'<line x1="{l}" x2="{W - r}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" class="grid"/><text x="{l - 6}" y="{sy(v) + 4:.1f}" class="tick" text-anchor="end">{v:.2f}</text>')
    for i in range(n):
        out.append(f'<text x="{sx(i):.1f}" y="{H - 20}" class="tick" text-anchor="middle">{8 * i}</text>')
    out.append(f'<text x="{(l + W - r) / 2:.0f}" y="{H - 4}" class="tick" text-anchor="middle">candidates evaluated (each on 6 training maps)</text>')
    ends = []
    for lab, vals, cls in series:
        pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(vals))
        out.append(f'<polyline points="{pts}" class="line {cls}"><title>{E(lab)}</title></polyline>')
        for i, v in enumerate(vals):
            out.append(f'<circle cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="3.5" class="dot {cls}"><title>{E(lab)}: {v:.3f} after {8 * i} candidates</title></circle>')
        ends.append([sy(vals[-1]), lab, cls])
    ends.sort()
    for k in range(1, len(ends)):  # keep end labels apart
        if ends[k][0] - ends[k - 1][0] < 13:
            ends[k][0] = ends[k - 1][0] + 13
    for y, lab, cls in ends:
        out.append(f'<text x="{W - r + 8}" y="{y + 4:.1f}" class="lab">{E(lab)}</text>')
    out.append("</svg></div></figure>")
    return "".join(out)


GROUPS = [("gather wood", ["gather wood"]), ("gather gold", ["gather gold"]), ("gather stone", ["gather stone"]),
          ("gather farm", ["gather farm"]), ("hunt, berries, fish", ["gather hunt/berries", "gather fish", "herd sheep"]),
          ("build", ["build", "help build"]), ("train, research, market", ["train unit", "research", "market"]),
          ("ships, scout, other", ["ship board/unload", "scout/hunt move", "scout", "flee/fight", "other"])]


def stacked_commands(cmds, order):
    names = [n for n in order if n in cmds]
    if not names:
        return ""
    W, lh, left, right = 760, 30, 230, 40
    H = lh * len(names) + 30
    mx = max(cmds[n]["apm"] for n in names)
    sx = lambda v: (W - left - right) * v / mx
    out = ['<figure class="chart"><figcaption>Commands per game minute, by type. Solid = accepted by the engine, pale = rejected (retries on full or unreachable targets). Split 1 test maps.</figcaption><div class="scroll"><svg viewBox="0 0 %d %d">' % (W, H)]
    for r_, n in enumerate(names):
        y = 8 + r_ * lh
        x = left
        out.append(f'<text x="{left - 10}" y="{y + 15}" class="lab" text-anchor="end">{E(n)}</text>')
        for gi, (gname, members) in enumerate(GROUPS, start=1):
            apm = sum(cmds[n]["by_category"].get(c, {}).get("apm", 0) for c in members)
            eapm = sum(cmds[n]["by_category"].get(c, {}).get("eapm", 0) for c in members)
            if apm <= 0:
                continue
            w_ok, w_bad = sx(eapm), sx(apm - eapm)
            tip = f"{n} · {gname}: {apm:.1f}/min attempted, {eapm:.1f}/min accepted"
            out.append(f'<g class="mark"><title>{E(tip)}</title><rect x="{x:.1f}" y="{y}" width="{max(w_ok, 0):.1f}" height="{lh - 10}" class="c{gi}"/>'
                       f'<rect x="{x + w_ok:.1f}" y="{y}" width="{max(w_bad, 0):.1f}" height="{lh - 10}" class="c{gi} pale"/></g>')
            x += w_ok + w_bad
        out.append(f'<text x="{x + 4:.1f}" y="{y + 15}" class="val">{cmds[n]["apm"]:.0f}</text>')
    out.append("</svg></div>")
    leg = "".join(f'<span><i class="sw c{gi}"></i>{E(g)}</span>' for gi, (g, _) in enumerate(GROUPS, start=1))
    out.append(f'<div class="legend">{leg}</div></figure>')
    return "".join(out)


def table(headers, rows, cls=""):
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


def main():
    os.makedirs(SITE, exist_ok=True)
    rep = load("report.json", {"methods": {}})
    M = rep["methods"]
    cmds = load("commands_report.json", {})
    vm = load("value_models_report.json")
    reach = load("reachability.json", {})

    def obj(name):
        return M.get(name, {}).get("objectives")

    split1 = ["start vector [rand:1]", "rand_1_all_random_mean", "rand_1_all_hill_mean", "rand_1_all_cem_mean", "rand_1_all_spsa_mean",
              "rand_1_all_reinforce_mean", "rand_1_all_cem_cvar25", "rand_1_macro_hill_mean", "rand_1_micro_random_mean",
              "rand_1_micro_hill_mean", "rand_1_micro_cem_mean", "rand_1_micro_spsa_mean", "rand_1_micro_reinforce_mean",
              "rand_1_micro_random_mean_after_macrohill", "rand_1_micro_hill_mean_after_macrohill", "rand_1_micro_cem_mean_after_macrohill"]
    split2 = ["start vector [rand:2]", "rand_2_all_hill_mean", "rand_2_all_cem_mean", "rand_2_all_reinforce_mean"]
    macro_names = [n for n in M if M[n].get("kind") == "macro"]
    macro_order = sorted(macro_names, key=lambda n: (("+micro" in n), ["prior", "ac", "mcts", "acmcts"].index(n.split()[0].replace("+micro", "")) if n.split()[0].replace("+micro", "") in ["prior", "ac", "mcts", "acmcts"] else 9))

    def grp(name):
        if name.startswith("start"):
            return 0
        if "after_macrohill" in name:
            return 5
        if "_macro_" in name:
            return 4
        if "_micro_" in name:
            return 3
        if M.get(name, {}).get("kind") == "macro":
            return 6
        return 1

    def obj_row(name):
        o = obj(name)
        if not o:
            return None
        e = M[name]
        train = ""
        if e.get("kind") == "search":
            train = f'{e["train_start"]:.3f} → {e["train_best"]:.3f}'
        d = o.get("paired_delta")
        return [E(label(name)), train, f(o["wonder_rate"], pct=True), f(o["wonder_time"]), f(o["norm_score"], 3), f(o["fitness"], 3),
                f(o["J_age"], 3), f(o["feudal_rate"], pct=True), f(o["castle_rate"], pct=True), f(o["imperial_rate"], pct=True),
                f(o["gathered"]), f(o["game_score"]), f(o.get("apm")), f(o.get("eapm")),
                ("+" if d and d > 0 else "") + f(d, 3) + (f' <span class="muted">({o["paired_better"]}↑ {o["paired_worse"]}↓)</span>' if d is not None else "")]

    H_OBJ = ["Method", "Training fitness", "Wonder done", "Wonder time (s)", "Norm. score", "Fitness", "J (ages)", "Feudal", "Castle",
             "Imperial", "Gathered", "Game score", "APM", "eAPM", "Δ fitness vs start"]

    rows1 = [r for r in (obj_row(n) for n in split1) if r]
    rows2 = [r for r in (obj_row(n) for n in split2) if r]
    rowsm = [r for r in (obj_row(n) for n in macro_order) if r]

    bars = [(label(n), obj(n)["norm_score"], grp(n)) for n in split1 if obj(n)]
    bars += [(label(n), obj(n)["norm_score"], grp(n)) for n in macro_order if obj(n)]
    start_norm = obj("start vector [rand:1]")["norm_score"] if obj("start vector [rand:1]") else None
    chart_norm = bar_chart(bars, "norm_score", "Normalized Wonder score on held-out maps (best known time ÷ method's time, 0 if no Wonder; mean over 19 test games, split 1)",
                           fmt=lambda v: f"{v:.2f}", ref=start_norm)
    bars_w = [(label(n), obj(n)["wonder_rate"], grp(n)) for n in split1 + macro_order if obj(n)]

    # training curves
    cur = []
    cls_cycle = ["s1", "s2", "s3", "s4", "s5"]
    for i, m in enumerate(["random", "hill", "cem", "spsa", "reinforce"]):
        e = M.get(f"rand_1_micro_{m}_mean")
        if e:
            cur.append((label(f"rand_1_micro_{m}_mean").split(" · ")[0] + " (micro)", e["curve"], cls_cycle[i]))
    e = M.get("rand_1_all_hill_mean")
    if e:
        cur.append(("Any learner (all 103)", e["curve"], "s0"))
    chart_curves = curve_chart(cur, "Training fitness, best so far (split 1). All five learners on all 103 parameters stayed flat at the start vector's 0.764")

    # split-2 overfitting chart: train gain vs test gain
    over_rows = []
    for n in split2[1:] + ["rand_1_macro_hill_mean", "rand_1_micro_random_mean", "rand_1_micro_hill_mean", "rand_1_micro_hill_mean_after_macrohill"]:
        e = M.get(n)
        if not e or e.get("kind") != "search":
            continue
        o = e["objectives"]
        over_rows.append([E(label(n) + (" [split 2]" if n.startswith("rand_2") else " [split 1]")), f'{e["train_best"] - e["train_start"]:+.3f}',
                          f'{o["paired_delta"]:+.3f}', f(o["wonder_rate"], pct=True)])

    # per-class
    cls_rows = []
    for n in split1:
        o = obj(n)
        if not o:
            continue
        bc = o["by_class"]
        cells = [E(label(n))]
        for c in ["gen", "land", "water", "mixed", "nomad"]:
            v = bc.get(c)
            cells.append("–" if not v else f'{v["fitness"]:.2f} <span class="muted">({v["n"]}, {round(100 * v["wonder_rate"])}% W)</span>')
        cls_rows.append(cells)

    # civ robustness
    civ_rows = []
    civs = ["generic", "britons", "franks", "mongols", "chinese", "celts", "goths", "aztecs"]
    for n in split1:
        e = M.get(n)
        if not e or e.get("kind") != "search" or not e.get("civ"):
            continue
        cells = [E(label(n))]
        for c in civs:
            v = e["civ"].get(c)
            cells.append("–" if not v or v["wonder_time"] is None else f'{v["wonder_time"]:.0f}' + ("" if v["wonder_rate"] == 1 else f' <span class="muted">({round(100 * v["wonder_rate"])}%)</span>'))
        cells.append(f(e.get("civ_wonder_sd")))
        civ_rows.append(cells)

    # value models
    vm_html = '<p class="pending">Still fitting. This section fills in when the run finishes.</p>'
    if vm:
        key = "no_map_class__cv_by_game"
        blocks = []
        for cfg, cfgname in [("no_map_class__cv_by_game", "held-out games"), ("no_map_class__cv_by_map", "held-out maps"),
                             ("with_map_class__cv_by_game", "held-out games, + map class"), ("with_map_class__cv_by_map", "held-out maps, + map class")]:
            res = vm["results"].get(cfg)
            if not res:
                continue
            cl = res["classification"]
            models = ["logistic", "random_forest", "gbm", "svm_rbf", "mlp", "knn"]
            rows = []
            for tgt, tname in [("y_feudal", "Reaches Feudal"), ("y_castle", "Reaches Castle"), ("y_imperial", "Reaches Imperial"), ("y_wonder", "Completes Wonder")]:
                c = cl.get(tgt, {})
                if "skipped" in c:
                    continue
                rows.append([tname, f'{c.get("rows", 0):,}', f(c.get("positive_rate"), pct=True)] + [f(c.get(m, {}).get("auc"), 3) for m in models])
            rg = res["regression"]
            rrows = []
            if isinstance(rg, dict) and "skipped" not in rg:
                for v, vname in [("A_drop_unfinished", "A: unfinished games dropped"), ("B_impute_unfinished", "B: unfinished imputed")]:
                    x = rg.get(v)
                    if not x:
                        continue
                    extra = f' (imputed {x["imputed_value"]:.0f} s)' if x.get("imputed_value") else ""
                    rrows.append([vname + extra, f'{x["rows"]:,}', f(x["baseline_mae_predict_mean"])] +
                                 [f'{x[m]["mae_s"]:.0f} / {x[m]["r2"]:.2f}' for m in ["gbr", "linear_pca", "random_forest", "knn", "svr"]])
            blocks.append(f'<h3>Cross-validation by {cfgname}</h3>' +
                          table(["Target", "Rows", "Positive", "Logistic", "Random forest", "Gradient boosting", "SVM (RBF)", "MLP", "kNN"], rows, "num") +
                          table(["Wonder time", "Rows", "MAE, predict mean (s)", "Gradient boosting", "Linear on PCA", "Random forest", "kNN", "SVR"], rrows, "num"))
        vm_html = (f'<p>{vm["games"]:,} games, {vm["rows"]:,} snapshots (one every 600 s). Classification cells are ROC AUC (1.0 perfect, 0.5 chance). '
                   'Regression cells are mean absolute error in seconds / R².</p>' + "".join(blocks))

    # reachability
    rr = []
    for k, v in reach.items():
        ks = v["kinds"]

        def cell(kind):
            c = ks[kind]
            s = f'{c["on_foot"]}/{c["total"]}'
            if c["by_ship_only"]:
                s += f' <span class="muted">+{c["by_ship_only"]} ship</span>'
            return s
        fish = ks["fish"]["on_foot"] + ks["deep_fish"]["on_foot"], ks["fish"]["total"] + ks["deep_fish"]["total"]
        wood_amt = ks["wood"]["on_foot"] * 100
        flag = ' <span class="chip warn">too little wood</span>' if wood_amt < 7000 and v["town_center"] else ""
        rr.append([E(k.replace("_", " ").title()) + flag, f'{v["home_tiles"]:,}' + ("" if v["town_center"] else ' <span class="muted">no TC</span>'),
                   cell("wood"), cell("gold"), cell("stone"), cell("berries"), cell("sheep"), cell("deer"), cell("boar"), f"{fish[0]}/{fish[1]}"])

    # presets
    pre_rows = []
    pre_path = os.path.join(R, "..", "results_v3", "presets_fixed.tsv")
    guides = {"scouts_20pop": ("425", "1145 (click)"), "fast_castle_28": ("575", "945 (done)"), "boom_30": ("675", "1015 (done)")}
    if os.path.exists(pre_path):
        rows = list(csv.DictReader(open(pre_path), delimiter="\t"))
        for p in ["scouts_20pop", "fast_castle_28", "boom_30"]:
            r = [x for x in rows if x["preset"] == p]

            def mean(k):
                v = [float(x[k]) for x in r if float(x[k]) >= 0]
                return st.mean(v) if v else None
            nv = st.mean(int(x["villagers_at_click"]) for x in r)
            per = lambda k: st.mean(float(x[k]) / max(1, int(x["villagers_at_click"])) for x in r)
            pre_rows.append([p, f(mean("feudal_click")), guides[p][0], f(mean("castle_click")), f(mean("castle_done")), guides[p][1],
                             f(mean("tc_idle_before_click")), f(per("vill_work_s")), f(per("vill_walk_s")), f(per("vill_idle_s"), 1), f(per("vill_stuck_s"), 1)])

    # clips
    clips_dir = os.path.join(R, "clips")
    picks = [("start_vector__gen7003.mp4", "Start vector, generator seed 7003"),
             ("prior_checklist__gen7003.mp4", "Prior checklist (macro actions), seed 7003"),
             ("hill_on_macro_params__gen7003.mp4", "Hill climb on macro parameters, seed 7003"),
             ("random_search_on_micro_params__gen7003.mp4", "Random search on micro parameters, seed 7003"),
             ("hill_macro_then_hill_micro__alpine_lakes.mp4", "Hill macro → hill micro, Alpine Lakes"),
             ("hill_all_params_(split_2,_overfit)__gen7003.mp4", "Hill climb on all 103 (split 2, overfit), seed 7003"),
             ("actor-critic_(macro_actions)__gen7003.mp4", "Actor-critic (macro actions), seed 7003"),
             ("start_vector__gen7000_1v1.mp4", "Start vector, 1v1 on seed 7000"),
             ("prior_checklist__crater_lake.mp4", "Prior checklist, Crater Lake"),
             ("start_vector__bog_islands.mp4", "Start vector, Bog Islands"),
             ("random_search_on_micro_params__crater_lake.mp4", "Random search on micro parameters, Crater Lake"),
             ("hill_on_macro_params__alpine_lakes.mp4", "Hill climb on macro parameters, Alpine Lakes")]
    vids = []
    os.makedirs(os.path.join(SITE, "clips"), exist_ok=True)
    for fn, cap in picks:
        src = os.path.join(clips_dir, fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(SITE, "clips", fn))
            vids.append(f'<figure class="clip"><video src="clips/{E(fn)}" controls muted playsinline preload="metadata"></video><figcaption>{E(cap)}</figcaption></figure>')
    clips_html = "".join(vids) or '<p class="pending">Clips are still rendering.</p>'

    cmd_order = ["start vector", "micro_random", "micro_hill", "micro_cem", "micro_spsa", "micro_reinforce",
                 "macro_hill", "micro_hill_after_macrohill", "prior (macro)", "mcts (macro)", "prior+micro (macro)", "mcts+micro (macro)"]
    cmd_chart = stacked_commands(cmds, cmd_order)
    cmd_rows = [[E(n), f'{cmds[n]["apm"]:.0f}', f'{cmds[n]["eapm"]:.0f}', f(cmds[n]["accept_rate"], pct=True),
                 E(", ".join(f'{t["command"]} {t["apm"]:.0f}' for t in cmds[n]["top"][:3]))] for n in cmd_order if n in cmds]

    # Same 12 fast test games for everything in the macro section
    import importlib.util
    spec = importlib.util.spec_from_file_location("rep4", os.path.join(HERE, "report_v4.py"))
    rep4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep4)
    fast_rows = []
    if macro_names:
        mkeys = {(g["map"], g["seed"]) for g in M[macro_names[0]]["games"]}
        for n in ["start vector [rand:1]", "rand_1_macro_hill_mean", "rand_1_micro_random_mean", "rand_1_micro_hill_mean_after_macrohill"] + macro_order:
            e = M.get(n)
            if not e:
                continue
            gs = [g for g in e["games"] if (g["map"], g["seed"]) in mkeys]
            o = rep4.objectives(gs)
            if not o:
                continue
            fast_rows.append([E(label(n)), f(o["wonder_rate"], pct=True), f(o["wonder_time"]), f(o["fitness"], 3), f(o["J_age"], 3),
                              f(o["feudal_rate"], pct=True), f(o["castle_rate"], pct=True), f(o["imperial_rate"], pct=True),
                              f(o["gathered"]), f(o["game_score"])])
    pending_macro = "" if macro_names else '<p class="pending">MCTS and actor-critic + MCTS runs are still going; this table fills in when they finish.</p>'
    css = open(os.path.join(HERE, "report_style.css")).read()
    page = f"""<title>AoE2 Wonder Race Results</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@400;500&family=Fraunces:opsz,wght@9..144,600&display=swap">
<style>{css}</style>
<main>
<header>
<p class="eyebrow">CS 238 · C++ engine · 15 Nov 2026</p>
<h1>Wonder Race results</h1>
<p class="lede">Every learner, the macro-action planners and the value models, trained on some maps and scored on maps they never saw. Everything here ran on the C++ engine (<code>build_final</code>) with named maps regenerated from the AoE2 DE scripts. Times are game-clock seconds; one game is 3,600 s.</p>
</header>

<section class="keys">
<div><b>No learner improved the full 103-parameter policy.</b> On split 1 every candidate scored below the start vector, so all five learners returned it unchanged. On split 2 they improved training and lost on new maps: Wonders fell from 21% to 0–5%.</div>
<div><b>Smaller searches transfer.</b> Hill climbing on the 72 macro parameters and two-stage macro→micro hill climbing both raised Wonder completion on held-out maps from 21% to 32%. Random search on the 31 micro parameters gave the largest fitness gain (+0.093).</div>
<div><b>The policy wastes most of its commands.</b> About 1,000 commands per game minute are attempted and 22% accepted; most are gather orders retried on full or unreachable nodes.</div>
<div><b>Value models work within a map, not across maps.</b> Held out by game, a random forest predicts Wonder completion with AUC 0.998 and the Wonder time within 27 s. Held out by map, AUC falls to 0.66–0.92 and the time predictions are worse than guessing the mean.</div>
<div><b>The planners barely move off the prior; micro settings help them.</b> MCTS reached Castle and Imperial more often than the prior checklist but finished the same 3 of 12 Wonders, and the trained actor-critic never departed from the prior's choices. Pairing any planner with the searched micro settings raised fitness by about 0.05–0.07.</div>
</section>

<section><h2>Held-out maps, split 1</h2>
<p>Training: 1 land, 1 water, 1 nomad, 1 mixed map and 2 generator seeds, drawn at random (seed 1) with a random civilization per game. Test: the other 16 named maps and 3 generator seeds. Each learner had 32 candidates; the micro search changes only villager-, hunt- and scout-level settings. Wonder time is averaged over games that finished, so compare it alongside the completion rate and the normalized score.</p>
{chart_norm}
{table(H_OBJ, rows1, "num wide")}
</section>

<section><h2>Training curves</h2>{chart_curves}</section>

<section><h2>Overfitting: split 2</h2>
<p>A second random split (seed 2) with the full 103 parameters. The learners found better vectors for their 6 training maps and every one did worse on the 19 held-out games, losing all three generator-seed Wonders the start vector finished.</p>
{table(H_OBJ, rows2, "num wide")}
{table(["Run", "Training gain", "Test change (fitness)", "Test Wonders"], over_rows, "num")}
</section>

<section><h2>Macro-action planners</h2>
<p>Same split, the 9 fast test maps only (MCTS costs about 17 minutes of CPU per game). The actor-critic was trained for 48 episodes on the training maps, then played greedily; actor-critic + MCTS uses the trained actor to order MCTS expansions and to play the rollouts. "+ searched micro" swaps in the micro settings found by hill climbing.</p>
{pending_macro}
{table(H_OBJ, rowsm, "num wide") if rowsm else ""}
<h3>Same 12 test games for every method</h3>
{table(["Method", "Wonder done", "Wonder time (s)", "Fitness", "J (ages)", "Feudal", "Castle", "Imperial", "Gathered", "Game score"], fast_rows, "num") if fast_rows else ""}
<p>The trained actor-critic chose the same action as the prior checklist at every decision: after 48 episodes its learned weights were still small next to its starting bias toward the prior, so it and the prior play identical games, and actor-critic + MCTS plays the same games as MCTS. MCTS (4 simulations, 240 s rollouts) beat the prior on Castle and Imperial and matched it on Wonders. Adding the searched micro settings raised every planner's fitness (prior 0.684 → 0.753, MCTS 0.705 → 0.756) and Castle rate, and finished the same Wonders sooner; Wonder count stayed at 3 of 12.</p>
</section>

<section><h2>By map class</h2><p>Mean fitness per class on split 1 (games, Wonder rate).</p>{table(["Method", "Generator", "Land", "Water", "Mixed", "Nomad"], cls_rows, "num")}</section>

<section><h2>Civilizations</h2><p>Each method's vector on the 3 generator test seeds under every civ: mean Wonder time in seconds (completion rate if below 100%), and the spread across civs.</p>{table(["Method"] + [c.title() for c in civs] + ["SD"], civ_rows, "num wide")}</section>

<section><h2>Command breakdown</h2>{cmd_chart}{table(["Method", "APM", "eAPM", "Accepted", "Most frequent"], cmd_rows, "num")}
<p>For reference, the crossbow-micro REINFORCE project capped its agent at 120 APM, and AlphaStar's action rate was capped so it stayed within human ranges. Here eAPM is already human-scale; the attempted rate is not, because the scripted layer retries every tick.</p></section>

<section><h2>Value models</h2>
<p>Classification: from a snapshot, will the game reach each age, and will it complete the Wonder? For an age target only snapshots taken before that age are used. Regression: the Wonder completion time, (A) on finished games only and (B) with unfinished games imputed at the worst finished time plus the top-order-statistic spacing (k = 5), floored at the 3,600 s horizon.</p>
{vm_html}
</section>

<section><h2>Reachable resources</h2><p>Solved on the cached maps with the engine's walking rule: nodes reachable on foot from the start / total, plus nodes reachable only by ship. Fish counts are reachable from a dock on the home coast. A generator-map Wonder game gathers about 7,000 wood.</p>
{table(["Map", "Home tiles", "Trees", "Gold", "Stone", "Berries", "Sheep", "Deer", "Boar", "Fish"], rr, "num")}</section>

<section><h2>Guide build orders in C++</h2><p>20 generator seeds, fixed gather reach. Per-villager seconds are totals at the Feudal click divided by villagers then. "Stuck" is time with a path but no movement; it stays 0 because units in this engine pass through each other.</p>
{table(["Build order", "Feudal click", "Guide", "Castle click", "Castle done", "Guide", "TC idle before click", "Work s/vill", "Walk s/vill", "Idle s/vill", "Stuck s/vill"], pre_rows, "num")}</section>

<section><h2>Clips</h2><p>Rendered from the C++ engine with the viewer's renderer, 120× speed, one full 3,600 s game each.</p><div class="clips">{clips_html}</div></section>
</main>"""
    open(os.path.join(SITE, "index.html"), "w").write(page)
    print("wrote", os.path.join(SITE, "index.html"), "clips", len(vids))
    return page


if __name__ == "__main__":
    main()
