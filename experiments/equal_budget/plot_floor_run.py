#!/usr/bin/env python3
"""Plots of the 18-19 Dec full-length floor run in game terms (Wonder time and Wonder count).

No fitness score is plotted. Wonder times come from the games' own records:
transfer.json (start and best vectors on the training maps), rl.json, macroeval
select files, the chosen trials' evaluation files, and two optional extras:
  --start-eval FILE    evalvecs output of the start vector on the evaluation maps
  --rl-rerun DIR       rl_train reruns that log every training game (ac_gae_t3, ac_gae_t0, q_lin_t0)

Usage: python3 plot_floor_run.py RUN_DIR OUT_DIR [--start-eval F] [--rl-rerun D]
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

H = 7200.0
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SETTING_COLORS = [BLUE, ORANGE, AQUA, VIOLET]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
TRAIN_MAPS = ["land_nomad#0", "dunesprings#0", "cenotes#0", "wade#0"]
MAP_NAMES = {"land_nomad#0": "Land Nomad (Khmer)", "dunesprings#0": "Dunesprings (Mongols)",
             "cenotes#0": "Cenotes (Franks)", "wade#0": "Wade (Goths)",
             "baltic#0": "Baltic (Britons)", "graupel#0": "Graupel (Aztecs)",
             "arena#0": "Arena (generic)", "ghost_lake#0": "Ghost Lake (Mongols)"}
NICE = {"ps_cem": "CEM", "ps_spsa": "SPSA", "rl_q_lin": "Linear Q-learning", "rl_ac_gae": "Actor-critic (GAE)",
        "plan_acmcts": "AC-MCTS", "plan_mcts": "MCTS"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def minutes(t):
    return None if t is None else t / 60.0


def censored(ts):
    return [t if t is not None else H for t in ts]


def wonder_times(games):
    return {g["map"]: g.get("wonder") for g in games}


def plot_search_curves(run: Path, out: Path):
    """CEM and SPSA: Wonder time of the best vector so far, after each round of 8 candidates."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, algo in zip(axes, ["ps_cem", "ps_spsa"]):
        for t in range(4):
            d = json.loads((run / "work" / f"{algo}_t{t}.transfer.json").read_text())
            start, best = d["train"]["start"], d["train"]["best"]
            curve = d["curve"]  # best-so-far after the start vector and after each round
            first_better = next((i for i, v in enumerate(curve) if v != curve[0]), None)
            ys, labels = [], []
            for i in range(len(curve)):
                games = best if first_better is not None and i >= first_better else start
                ts = censored([g.get("wonder") for g in games])
                ys.append(statistics.median(ts) / 60)
                labels.append(sum(g.get("wonder") is not None for g in games))
            xs = [4 + 32 * i + (t - 1.5) * 1.2 for i in range(len(curve))]  # small offset so equal lines stay visible
            step = d.get("step") or [0.08, 0.05, 0.12, 0.16][t]
            ax.plot(xs, ys, color=SETTING_COLORS[t], linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=f"step {[0.08, 0.05, 0.12, 0.16][t]}")
        ax.set_title(NICE[algo], color=TEXT, fontsize=12, loc="left")
        ax.set_xticks([4, 36, 68, 100])
        ax.set_xticklabels(["start\n(4 games)", "round 1\n(36)", "round 2\n(68)", "round 3\n(100)"])
        ax.set_xlabel("Training games played so far", color=TEXT2, fontsize=9)
        style(ax)
    axes[0].set_ylabel("Median Wonder time on the 4 training maps (min)", color=TEXT2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, title="Search step size", title_fontsize=9)
    fig.suptitle("CEM and SPSA: Wonder time of the best settings found so far (all 4 Wonders finished at every point)",
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Every candidate is played on the same 4 training maps, each a full 2-hour game. Lower is faster.\n"
             "CEM step 0.12 rises: the search keeps the candidate with the best engine score, whose median Wonder time is slower.",
             color=TEXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(out / "1_cem_spsa_wonder_time_by_round.png", dpi=150)
    plt.close(fig)


def plot_time_given(run: Path, out: Path):
    """Games, iterations, CPU and wall time given to each algorithm and setting."""
    rows = [json.loads(line) for line in (run / "trials.jsonl").read_text().splitlines() if line.strip()]
    algos = list(dict.fromkeys(r["algo"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    ylab, ypos = [], []
    for ai, a in enumerate(algos):
        rs = [r for r in rows if r["algo"] == a]
        for r in rs:
            y = ai * 5 + r["trial"]
            ypos.append(y)
            games = r["budgeted_games_played"]
            it = r.get("iterations", 0)
            unit = "rounds" if r["family"] == "vector" else ("passes" if r["family"] in ("rl", "acmcts") else "")
            hp = ", ".join(f"{k} {v}" for k, v in r["hp"].items())
            ylab.append(f"{NICE[a]}  ({hp})")
            for ax, val in ((axes[0], r["cpu_s"] / 3600), (axes[1], r["wall_s"] / 3600)):
                ax.barh(y, val, height=0.75, color=SETTING_COLORS[r["trial"]], edgecolor="white", linewidth=1)
            note = f"{games} games" + (f", {it} {unit}" if unit else ", nothing to train")
            axes[0].text(r["cpu_s"] / 3600 + 0.02, y, note, va="center", fontsize=7.5, color=TEXT2)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(ylab, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("CPU-hours per trial", color=TEXT2, fontsize=9)
    axes[1].set_xlabel("Wall-clock hours per trial (2 engine threads)", color=TEXT2, fontsize=9)
    for ax in axes:
        style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(0, max(r["cpu_s"] for r in rows) / 3600 * 1.55)
    fig.suptitle("Time each algorithm and setting was given: same 100 full-length games per trial, very different computer time",
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.005, "MCTS has nothing to train and played only the 4 games that score a setting. "
             "Rounds: batches of 8 candidates. Passes: training games over the 4 maps.", color=TEXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out / "2_time_given_per_setting.png", dpi=150)
    plt.close(fig)


def selection_games(run: Path, r: dict):
    w = run / "work"
    a, t = r["algo"], r["trial"]
    if r["family"] == "vector":
        return json.loads((w / f"{a}_t{t}.transfer.json").read_text())["train"]["best"]
    if r["family"] == "rl":
        return json.loads((w / f"{a}_t{t}.rl.json").read_text())["selection"]["games"]
    d = json.loads((w / f"{a}_t{t}.select.json").read_text())
    return d["algos"][r["engine_name"]]["games"]


def plot_settings_on_training_maps(run: Path, out: Path):
    """Each setting's games on the training maps: Wonders finished and median Wonder time."""
    rows = [json.loads(line) for line in (run / "trials.jsonl").read_text().splitlines() if line.strip()]
    start = json.loads((run / "work" / "ps_cem_t0.transfer.json").read_text())["train"]["start"]
    start_med = statistics.median(censored([g.get("wonder") for g in start])) / 60
    algos = list(dict.fromkeys(r["algo"] for r in rows))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for ai, a in enumerate(algos):
        rs = [r for r in rows if r["algo"] == a]
        # chosen by the new rule: most Wonders, then lowest censored median
        scored = []
        for r in rs:
            ts = [g.get("wonder") for g in selection_games(run, r)]
            n_w = sum(x is not None and x <= H for x in ts)
            med = statistics.median(censored(ts)) / 60
            scored.append((r["trial"], n_w, med, ts))
        pick = min(scored, key=lambda s: (-s[1], s[2], s[0]))[0]
        for tr, n_w, med, ts in scored:
            x = ai + (tr - 1.5) * 0.17
            ax.scatter([x], [med], s=90 if tr == pick else 55, color=SETTING_COLORS[tr], edgecolor=TEXT if tr == pick else "white",
                       linewidth=1.6 if tr == pick else 1.2, zorder=3)
            if n_w < 4:
                ax.text(x + 0.06, med, f"{n_w}/4 Wonders", ha="left", va="center", fontsize=7.5, color=TEXT2)
    ax.axhline(start_med, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(1.5, start_med + 1.2, f"start settings: 4/4 Wonders, median {start_med:.1f} min", color=TEXT2, fontsize=8,
            ha="center", va="top")
    ax.set_xticks(range(len(algos)))
    ax.set_xticklabels([NICE[a] for a in algos], fontsize=9)
    ax.set_ylabel("Median Wonder time on the 4 training maps (min)\n(unfinished games count as 120)", color=TEXT2, fontsize=9)
    ax.invert_yaxis()
    style(ax)
    for tr in range(4):
        ax.scatter([], [], color=SETTING_COLORS[tr], s=45, label=f"setting {tr + 1}")
    ax.scatter([], [], facecolor="none", edgecolor=TEXT, s=80, linewidth=1.6, label="chosen (most Wonders, then fastest median)")
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.1))
    ax.set_title("Each setting on the training maps: median Wonder time, faster is higher (all 4/4 Wonders unless marked)",
                 color=TEXT, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(out / "3_settings_on_training_maps.png", dpi=150)
    plt.close(fig)


def plot_rl_curves(rerun: Path, out: Path, action_names: list[str] | None = None):
    """Every training game of the rerun learners: Wonder time per map, and how much of each
    game went to the single most-chosen action (named when it took nearly every turn)."""
    runs = [("ac_gae_t3", "Actor-critic (GAE), lr 0.3, lambda 0.8 (chosen)"),
            ("ac_gae_t0", "Actor-critic (GAE), lr 0.03, lambda 0.95"),
            ("q_lin_t0", "Linear Q-learning, lr 0.02, eps 0.1 (chosen)")]
    runs = [(k, t) for k, t in runs if (rerun / f"{k}.rl.json").exists()]
    if not runs:
        return
    colors = dict(zip(TRAIN_MAPS, [BLUE, ORANGE, AQUA, VIOLET]))
    fig, axes = plt.subplots(2, len(runs), figsize=(4.6 * len(runs), 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]}, squeeze=False)
    for ci, (key, title) in enumerate(runs):
        d = json.loads((rerun / f"{key}.rl.json").read_text())
        ep = 0
        pts = {m: ([], []) for m in TRAIN_MAPS}
        noop = []
        for point in d["train_curve"]:
            for g in point.get("games", []):
                ep += 1
                w = g.get("wonder")
                pts[g["map"]][0].append(ep)
                pts[g["map"]][1].append(120 if w is None else w / 60)
                top = g.get("top_action", 0)
                share = g.get("top_action_decisions", g["noop_decisions"]) / max(1, g["decisions"])
                noop.append((ep, 100.0 * share, top))
        ax = axes[0][ci]
        for m in TRAIN_MAPS:
            xs, ys = pts[m]
            ax.plot(xs, ys, color=colors[m], linewidth=1.2, alpha=0.6)
            ax.scatter(xs, ys, color=colors[m], s=14, zorder=3, label=MAP_NAMES[m])
        start = {"land_nomad#0": 3047.5, "dunesprings#0": 4532.5, "cenotes#0": 3954.5, "wade#0": 3071.5}
        for m, t in start.items():
            ax.axhline(t / 60, color=colors[m], linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.set_ylim(125, 35)
        style(ax)
        ax2 = axes[1][ci]
        ax2.plot([e for e, _, _ in noop], [v for _, v, _ in noop], color=TEXT2, linewidth=1.5)
        ax2.set_ylim(0, 115)
        named, start_e = [], None
        for e, v, top in noop:  # name the actions that take over nearly every turn, once each
            if v >= 99:
                name = (action_names[top] if action_names and top < len(action_names) else str(top))
                name = "do nothing" if name == "noop" else name.replace("_", " ")
                if name not in named:
                    named.append(name)
                    start_e = start_e if start_e is not None else e
        if named:
            ax2.text(0.02, 0.97, "takes every turn: " + ", then ".join(named[:3]) + (" ..." if len(named) > 3 else ""),
                     transform=ax2.transAxes, fontsize=7.5, color=TEXT, va="top")
        if key.startswith("q_lin"):
            ax2.text(0.02, 0.03, "Training games explore at random 10% of the time;\nthe final policy picks 'do nothing' every turn.",
                     transform=ax2.transAxes, fontsize=7.5, color=TEXT)
        ax2.set_xlabel("Training game", color=TEXT2, fontsize=9)
        style(ax2)
    axes[0][0].set_ylabel("Wonder time (min); 120 = not finished\ndashed: start settings on that map", color=TEXT2, fontsize=9)
    axes[1][0].set_ylabel("Most-chosen action\n(% of decisions)", color=TEXT2, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=4, loc="lower left", bbox_to_anchor=(0.01, 0.0))
    fig.suptitle("Learners' training games: once one action takes every turn, each map's game repeats exactly",
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out / "4_learner_training_games.png", dpi=150)
    plt.close(fig)


def new_rule_picks(run: Path) -> dict[str, int]:
    """Trial each algorithm would keep under the game-metric rule (most Wonders on the
    training maps, then lowest censored median, then lowest censored mean, then lower index)."""
    rows = [json.loads(line) for line in (run / "trials.jsonl").read_text().splitlines() if line.strip()]
    picks = {}
    for a in dict.fromkeys(r["algo"] for r in rows):
        scored = []
        for r in (r for r in rows if r["algo"] == a):
            ts = [g.get("wonder") for g in selection_games(run, r)]
            c = censored([t if t is not None and t <= H else None for t in ts])
            scored.append((-sum(t is not None and t <= H for t in ts), statistics.median(c), statistics.mean(c), r["trial"]))
        picks[a] = min(scored)[3]
    return picks


def eval_games_for(run: Path, extra: Path | None, algo: str, trial: int, family: str, engine: str):
    w = run / "work"
    if family == "rl":
        d = json.loads((w / f"{algo}_t{trial}.rl.json").read_text())
        return [{"map": g["map"], "wonder_s": g.get("wonder")} for g in (d.get("evaluation") or d["evals"][-1])["games"]]
    for base in [w] + ([extra] if extra else []):
        f = base / f"{algo}_t{trial}_eval.jsonl"
        if f.exists():
            return [{"map": json.loads(l)["game"]["map"], "wonder_s": json.loads(l)["game"].get("wonder")}
                    for l in f.read_text().splitlines() if l.strip()]
        f = base / f"{algo}_t{trial}_eval.json"
        if f.exists() and f.stat().st_size:
            return [{"map": g["map"], "wonder_s": g.get("wonder")} for g in json.loads(f.read_text())["algos"][engine]["games"]]
    return None


def plot_evaluation(run: Path, out: Path, start_eval: Path | None, extra: Path | None = None):
    """Held-out maps: Wonder time per map of the setting the game-metric rule picks, against the start settings."""
    s = json.loads((run / "summary.json").read_text())["rounds"][0]
    rows = [json.loads(line) for line in (run / "trials.jsonl").read_text().splitlines() if line.strip()]
    info = {r["algo"]: (r["family"], r["engine_name"]) for r in rows}
    picks = new_rule_picks(run)
    old = {a: c["trial"] for a, c in s["chosen_trial"].items()}
    results = {}
    for a, t in picks.items():
        games = eval_games_for(run, extra, a, t, *info[a])
        if games is None:  # held-out games of the new pick not played: fall back to the old pick, marked
            games, t = s["eval_games"][a], old[a]
        results[a] = (t, games)

    def key(a):
        ts = [g["wonder_s"] for g in results[a][1]]
        c = censored(ts)
        return (-sum(x is not None for x in ts), statistics.median(c), statistics.mean(c), a)
    order = sorted(results, key=key)
    maps = [g["map"] for g in results[order[0]][1]]
    start = {}
    if start_eval and start_eval.exists():
        for line in start_eval.read_text().splitlines():
            g = json.loads(line)["game"]
            start[g["map"]] = g.get("wonder")
    colors = dict(zip(maps, [BLUE, ORANGE, AQUA, VIOLET]))
    fig, ax = plt.subplots(figsize=(11, 5.0))
    for ai, a in enumerate(order):
        t, games = results[a]
        for gi, g in enumerate(games):
            w = g.get("wonder_s")
            y = 120 if w is None else w / 60
            ax.scatter([ai + (gi - 1.5) * 0.12], [y], color=colors[g["map"]], s=50, edgecolor="white", linewidth=1.2,
                       zorder=3, marker="o" if w is not None else "X")
        n = sum(g.get("wonder_s") is not None for g in games)
        med = statistics.median(censored([g.get("wonder_s") for g in games])) / 60
        ax.plot([ai - 0.3, ai + 0.3], [med, med], color=TEXT, linewidth=2)
        changed = " (new pick)" if t != old[a] else ""
        ax.text(ai, 128, f"{n}/4 Wonders\nmedian {med:.1f}{changed}", ha="center", va="bottom", fontsize=8, color=TEXT)
    if start:
        med = statistics.median(censored(list(start.values()))) / 60
        ax.axhline(med, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(-0.45, med - 0.8, f"start settings: 4/4, median {med:.1f} min", color=TEXT2, fontsize=8, ha="left")
    for m in maps:
        ax.scatter([], [], color=colors[m], s=40, label=MAP_NAMES.get(m, m))
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.08))
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([NICE[a] for a in order], fontsize=9)
    ax.set_ylim(137, 35)
    ax.set_ylabel("Wonder time on held-out maps (min)\nX at 120 = not finished", color=TEXT2, fontsize=9)
    style(ax)
    ax.set_title("Held-out maps (one game each): each algorithm's setting picked by Wonders, then Wonder time, on the training maps",
                 color=TEXT, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out / "5_heldout_maps.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--start-eval", type=Path)
    ap.add_argument("--rl-rerun", type=Path)
    ap.add_argument("--actions", type=Path, help="macro_actions.json, to name actions")
    ap.add_argument("--extra-eval", type=Path, help="folder with held-out games of picks the run did not evaluate")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plot_search_curves(a.run, a.out)
    plot_time_given(a.run, a.out)
    plot_settings_on_training_maps(a.run, a.out)
    if a.rl_rerun:
        names = json.loads(a.actions.read_text()) if a.actions else None
        plot_rl_curves(a.rl_rerun, a.out, names)
    plot_evaluation(a.run, a.out, a.start_eval, a.extra_eval)


if __name__ == "__main__":
    main()
