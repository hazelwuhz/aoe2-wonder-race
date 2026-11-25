#!/bin/bash
# 24 Nov: re-score every earlier final vector (searched on the old generated maps) on the 48 real test games. One output file per
# vector so partial results survive; failures are logged. Log: results_v11/rescore.log
cd "$(dirname "$0")/.."; D=results_v11/rescore; mkdir -p $D; L=results_v11/rescore.log
T="$(cat results_v11/real_test_tasks.txt)"; n=0
while IFS= read -r v; do
  f=$D/vec_$n.jsonl
  if [ ! -s $f ]; then
    echo "$v" > $D/vec_$n.txt
    ./build_real/aoe2sim evalvecs --vectors $D/vec_$n.txt --tasks "$T" --seconds 3600 --threads 4 --reach fixed --out $f > $D/vec_$n.err 2>&1 && echo "vec $n ok $(date)" >> $L || echo "vec $n FAILED rc=$? $(date)" >> $L
  fi
  n=$((n+1))
done < results_v11/real_finals_vectors.txt
echo "ALL_DONE_RESCORE $(date)" >> $L
