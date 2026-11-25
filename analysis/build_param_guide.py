#!/usr/bin/env python3
"""Parameter guide page (17 Nov 2026): every search parameter, what it does, and what moving it does to each metric.
Data: results_v11/param_guide_data.json (descriptions from analysis/param_guide.py; effects from results_v11/rank_v11.json,
the one-at-a-time run on engine v11: each parameter moved up and down by 10% of its range, at least one step for integers,
from the start vector, each move played on the 6-game screen subset of the v11 training games).
Writes results_v11/param_site/index.html. Usage: python3 analysis/build_param_guide.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = json.load(open(os.path.join(ROOT, "results_v11", "param_guide_data.json")))
OUT = os.path.join(ROOT, "results_v11", "param_site")
os.makedirs(OUT, exist_ok=True)
tasks = ", ".join(f"{t['map'].replace('_', ' ')} ({t['civ']})" for t in D["tasks"])
base = D["base"]

page = """<title>Wonder Race Parameter Guide</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@600;700&family=JetBrains+Mono&display=swap">
<style>
/* Layout: header + controls, then one wide scrollable table; effects are coloured by sign of the change in fitness terms. */
:root { --bg:#f5f6f8; --panel:#fff; --ink:#1b2127; --muted:#5f6a75; --line:#dde2e7; --accent:#2457c5; --pos:#15803d; --neg:#b91c1c; --posbg:#e8f5ec; --negbg:#fbeaea;
  --display:"Space Grotesk", system-ui, sans-serif; --body:"Inter", system-ui, -apple-system, sans-serif; --mono:"JetBrains Mono", ui-monospace, Menlo, monospace; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#111418; --panel:#181d22; --ink:#e7ebef; --muted:#9aa5b1; --line:#2a3139; --accent:#7aa2ff; --pos:#4ade80; --neg:#f87171; --posbg:#14301e; --negbg:#3a1717; color-scheme:dark; } }
:root[data-theme="dark"] { --bg:#111418; --panel:#181d22; --ink:#e7ebef; --muted:#9aa5b1; --line:#2a3139; --accent:#7aa2ff; --pos:#4ade80; --neg:#f87171; --posbg:#14301e; --negbg:#3a1717; color-scheme:dark; }
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--ink); font-family: var(--body); font-size: 14px; line-height: 1.5; }
.wrap { max-width: 1400px; margin: 0 auto; padding-block: 24px 60px; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); display: grid; gap: 16px; }
h1 { font-family: var(--display); font-size: clamp(26px, 4.5vw, 36px); margin: 0; }
p { margin: 0; max-width: 90ch; }
.muted { color: var(--muted); }
.controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.controls input, .controls select { font: inherit; padding: 6px 9px; border: 1px solid var(--line); border-radius: 6px; background: var(--panel); color: var(--ink); }
.controls label { font-size: 13px; color: var(--muted); display: flex; gap: 6px; align-items: center; }
.tbl { overflow-x: auto; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; }
table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
th, td { padding: 6px 8px; border-bottom: 1px solid var(--line); vertical-align: top; text-align: left; }
th { position: sticky; top: 0; background: var(--panel); font-size: 11.5px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); cursor: pointer; white-space: nowrap; }
th:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
th[aria-sort="ascending"]::after { content: " ▲"; } th[aria-sort="descending"]::after { content: " ▼"; }
td.num { font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; text-align: right; }
td.name { font-family: var(--mono); white-space: nowrap; }
td.desc { min-width: 280px; max-width: 420px; }
.g { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; border-radius: 999px; padding: 1px 7px; border: 1px solid var(--line); color: var(--muted); }
.good { color: var(--pos); background: var(--posbg); } .bad { color: var(--neg); background: var(--negbg); }
.legend { font-size: 13px; color: var(--muted); }
</style>
<div class="wrap">
<h1>Wonder Race Parameter Guide</h1>
<p>The 119 parameters the searches tune, what each one does, and what moving it did on engine v11. Each parameter was moved up and down by 10% of its
range (at least one step for whole numbers) from the start vector, and each move was played on the same 6 training games: TASKS.
Start vector on those games: fitness BASEF, BASEW% Wonders, Feudal BASEFE s, Castle BASEC s.</p>
<p class="legend">Effect columns show the larger of the two moves (↑ = parameter moved up, ↓ = down) minus the start vector, averaged over the 6 games.
Green = better (higher fitness, more Wonders, earlier ages, more gathered or explored, less idle, fewer refusals), red = worse. Unfinished stages count as
4,500 s in the time columns. A dash means neither move changed anything on these games.</p>
<div class="controls">
<input type="search" id="q" placeholder="Search name or description" aria-label="Search parameters">
<label for="grp">Group <select id="grp"><option value="">all</option><option>macro</option><option>micro</option><option>fix</option><option>v7</option></select></label>
<label for="nz"><input type="checkbox" id="nz"> only parameters that change fitness</label>
<span class="muted" id="count"></span>
</div>
<div class="tbl"><table id="t"><thead><tr>
<th data-k="i">#</th><th data-k="name">Parameter</th><th data-k="group">Group</th><th data-k="desc">What it does</th><th data-k="range">Range</th><th data-k="start">Start</th>
<th data-k="fitness">Δ fitness</th><th data-k="wonder_done">Δ Wonder rate</th><th data-k="wonder_s">Δ Wonder s</th><th data-k="feudal_s">Δ Feudal s</th><th data-k="castle_s">Δ Castle s</th><th data-k="imperial_s">Δ Imperial s</th>
<th data-k="food">Δ food</th><th data-k="wood">Δ wood</th><th data-k="gold">Δ gold</th><th data-k="stone">Δ stone</th><th data-k="explored">Δ explored</th><th data-k="idle_per_villager">Δ idle s/vil.</th><th data-k="refused">Δ refused</th>
</tr></thead><tbody></tbody></table></div>
<p class="muted">Effects come from 6 games and one move size, so small values are within noise; 31 of 119 parameters changed nothing on these games
(they act only on other maps or other situations, for example water, ferries, markets or later ages). Descriptions: analysis/param_guide.py.
Effects: results_v11/rank_v11.json.</p>
</div>
<script>
const DATA = __DATA__;
const LOWER_BETTER = new Set(["wonder_s","feudal_s","castle_s","imperial_s","idle_per_villager","refused"]);
const METRICS = ["fitness","wonder_done","wonder_s","feudal_s","castle_s","imperial_s","food","wood","gold","stone","explored","idle_per_villager","refused"];
const tb = document.querySelector("#t tbody");
let sortK = "fitness", sortDir = -1;
function eff(r, m) { return r.effects ? r.effects[m] : null; }
function dir(r, m) {
  if (!r.up || !r.down) return r.up ? "↑" : "↓";
  const a = r.up[m] - DATA.base[m], b = r.down[m] - DATA.base[m];
  return Math.abs(a) >= Math.abs(b) ? "↑" : "↓";
}
function fmt(m, v) {
  if (v === null || v === undefined || !isFinite(v)) return "";
  if (m === "fitness") return (v>0?"+":"") + v.toFixed(3);
  if (m === "wonder_done" || m === "explored" || m === "refused") return (v>0?"+":"") + (100*v).toFixed(1) + "%";
  return (v>0?"+":"") + Math.round(v).toLocaleString();
}
function cls(m, v) {
  if (!v || Math.abs(v) < 1e-9) return "";
  const good = LOWER_BETTER.has(m) ? v < 0 : v > 0;
  return good ? "good" : "bad";
}
function render() {
  const q = document.getElementById("q").value.toLowerCase(), g = document.getElementById("grp").value, nz = document.getElementById("nz").checked;
  let rows = DATA.rows.filter(r => (!g || r.group === g) && (!q || (r.name + " " + r.desc).toLowerCase().includes(q)) && (!nz || Math.abs(eff(r,"fitness")||0) > 1e-9));
  const key = r => sortK === "range" ? r.hi - r.lo : (METRICS.includes(sortK) ? (eff(r, sortK) ?? 0) : r[sortK]);
  rows.sort((a, b) => { const x = key(a), y = key(b); return (x > y ? 1 : x < y ? -1 : 0) * sortDir; });
  tb.innerHTML = rows.map(r => {
    const cells = METRICS.map(m => { const v = eff(r, m); const zero = !v || Math.abs(v) < 1e-9;
      return `<td class="num ${cls(m, v)}">${zero ? "–" : dir(r, m) + " " + fmt(m, v)}</td>`; }).join("");
    const rng = r.int ? `${r.lo}–${r.hi}` : `${r.lo}–${r.hi}`;
    return `<tr><td class="num">${r.i}</td><td class="name">${r.name}</td><td><span class="g">${r.group}</span></td><td class="desc">${r.desc}</td><td class="num">${rng}</td><td class="num">${+r.start.toFixed(3)}</td>${cells}</tr>`;
  }).join("");
  document.getElementById("count").textContent = rows.length + " of " + DATA.rows.length + " parameters";
  document.querySelectorAll("th").forEach(th => th.setAttribute("aria-sort", th.dataset.k === sortK ? (sortDir > 0 ? "ascending" : "descending") : "none"));
}
document.querySelectorAll("th").forEach(th => {
  th.tabIndex = 0;
  const go = () => { const k = th.dataset.k; if (sortK === k) sortDir = -sortDir; else { sortK = k; sortDir = METRICS.includes(k) ? -1 : 1; } render(); };
  th.addEventListener("click", go); th.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); go(); } });
});
["q", "grp", "nz"].forEach(id => document.getElementById(id).addEventListener("input", render));
sortK = "fitness"; sortDir = -1;
DATA.rows.forEach(r => { r._absF = Math.abs(eff(r,"fitness")||0); });
render();
</script>"""
page = (page.replace("__DATA__", json.dumps(D)).replace("TASKS", tasks).replace("BASEFE", f"{base['feudal_s']:.0f}")
        .replace("BASEF", f"{base['fitness']:.3f}").replace("BASEW", f"{100 * base['wonder_done']:.0f}").replace("BASEC", f"{base['castle_s']:.0f}"))
open(os.path.join(OUT, "index.html"), "w").write(page)
print("wrote", os.path.join(OUT, "index.html"), f"{len(page) / 1024:.0f} KB")
