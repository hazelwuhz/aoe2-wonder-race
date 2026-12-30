"""Full-budget run of one evolutionary algorithm with the configuration that did best in its short
hyperparameter runs, chosen on the training maps only (16 Nov 2026; since 22 Dec 2026 search_driver scores
by Wonder time saved, not the old fitness score). usage: ea_final.py VARIANT"""
import glob, json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
v = sys.argv[1]
OUT = os.environ.get("AOE_OUT", os.path.join(ROOT, "results_v6"))
runs = [json.load(open(p)) for p in glob.glob(os.path.join(OUT, f"hpo_{v}_*.json"))]
best = max(runs, key=lambda r: r["best_train_reward"])
args = ["python3", os.path.join(ROOT, "analysis", "search_driver.py"), "ea", "--variant", v, "--coords", os.environ.get("AOE_EA_COORDS", "micro_fix"), "--pop", str(best["pop"]), "--sigma", str(best["sigma"]),
        "--init-sd", str(best["init_sd"]), "--budget", "384", "--name", f"final_{v}", "--threads", "4"]
json.dump({"variant": v, "chosen": {k: best[k] for k in ("pop", "sigma", "init_sd", "best_train_reward")},
           "candidates": [{k: r[k] for k in ("pop", "sigma", "init_sd", "best_train_reward")} for r in runs]},
          open(os.path.join(OUT, f"hpo_choice_{v}.json"), "w"), indent=1)
sys.exit(subprocess.call(args, cwd=ROOT))
