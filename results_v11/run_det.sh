#!/bin/bash
# Reproducibility check (17 Nov 2026): the v15 "no farming only" setting, 100 games, once with 1 thread (fixed game order) and once with 4.
# Shipwreck 7000 / all fixes (task 21, vector 1) gave 0.633291 in one 4-thread batch and 0.805523 alone.
cd "$(dirname "$0")/.."
T=$(cat results_v11/tasks50.txt)
AOE_V15_ALLBUILD=0 ./build_v15/aoe2sim evalvecs --vectors results_v10/v8_vectors.txt --tasks "$T" --seconds 3600 --threads 4 --reach fixed --out results_v11/det_t4.jsonl > /dev/null 2>&1 &
AOE_V15_ALLBUILD=0 ./build_v15/aoe2sim evalvecs --vectors results_v10/v8_vectors.txt --tasks "$T" --seconds 3600 --threads 1 --reach fixed --out results_v11/det_t1.jsonl > /dev/null 2>&1
wait
python3 - <<'PY'
import json
def load(p): return {(json.loads(l)["cand"], json.loads(l)["task"]): json.loads(l)["game"] for l in open(p)}
ref = load("results_v11/v15_nofood_only_50.jsonl")
for f in ("det_t4", "det_t1"):
    d = load(f"results_v11/{f}.jsonl")
    diff = [(k, round(ref[k]["fitness"], 6), round(d[k]["fitness"], 6)) for k in ref if abs(ref[k]["fitness"] - d[k]["fitness"]) > 1e-9]
    print(f, "games differing from the first no-farming batch:", diff)
PY
