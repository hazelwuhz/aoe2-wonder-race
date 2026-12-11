"""Print the tables of an equal-budget tournament run (first round only).

Usage: python3 experiments/equal_budget/report.py OUT_DIR/summary.json OUT_DIR/trials.jsonl
"""
import json,sys
s=json.load(open(sys.argv[1])); r=s['rounds'][0]
rows=[json.loads(l) for l in open(sys.argv[2])]
print("| algo | trial | hp | train | select | eval(in-run) | replay | horizon | train fitness | CPU s |")
for x in rows:
    hz=sorted({(v['min'],v['max']) for v in x['horizon_s'].values() if v})
    print(f"| {x['algo']} | {x['trial']} | {x['hp']} | {x['train_games']} | {x['select_games']} | {x['eval_games']} | {x['replay_games']} | {hz} | {x['selection_fitness_mean']:.4f} | {x['cpu_s']} |")
b=r['budget']; print({k:b[k] for k in b if k!='per_algorithm'})
for a,p in b['per_algorithm'].items(): print(a,p)
print(r['chosen_trial'])
for x in r['ranking']: print(x)
for a,gs in r['eval_games'].items():
    print(a,[(g['map'],g['civ'],g['wonder_s'],round(g['fitness'],4),g['failed']) for g in gs])
print(r['survivors'], s.get('engine_sha256'))
