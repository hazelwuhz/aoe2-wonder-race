"""Print the tables of an equal-budget tournament run (first round only), in game terms.

Usage: python3 experiments/equal_budget/report.py OUT_DIR/summary.json OUT_DIR/trials.jsonl
"""
import json
import sys

s = json.load(open(sys.argv[1]))
r = s["rounds"][0]
rows = [json.loads(line) for line in open(sys.argv[2]) if line.strip()]
print("| algo | trial | chosen setting | train | select | eval(in-run) | replay | train-map Wonders | censored median (s) | CPU s | wall s |")
for x in rows:
    sel = x.get("selection") or {}
    print(f"| {x['algo']} | {x['trial']} | {x.get('chosen_hp', x['hp'])} | {x['train_games']} | {x['select_games']} | "
          f"{x['eval_games']} | {x['replay_games']} | {sel.get('wonders', '-')}/{sel.get('n', '-')} | "
          f"{sel.get('censored_median_s', '-')} | {x['cpu_s']} | {x['wall_s']} |")
b = r["budget"]
print({k: b[k] for k in b if k != "per_algorithm"})
for a, p in b["per_algorithm"].items():
    print(a, {k: v for k, v in p.items() if k != "settings"}, "settings tried:", len(p.get("settings", [])))
print(r["chosen_trial"])
for x in r["ranking"]:
    print(x)
for a, gs in r["eval_games"].items():
    print(a, [(g["map"], g["civ"], g["wonder_s"], g.get("age"), g["failed"]) for g in gs])
print(r["survivors"], s.get("engine_sha256"))
