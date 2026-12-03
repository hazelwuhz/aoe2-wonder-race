# Matched solo representation comparison

Both arms use the same C++ macro environment and the complete engine default build vector. The build-vector arm optimizes the economic knobs and follows the resulting checklist. The macro arm leaves those knobs fixed and learns action scores that can override the checklist. Its initial action weights are zero and its prior bonus makes it follow the checklist exactly.

The runner compares action-sequence hashes and summaries before training on the validation cases. The same CEM or SPSA update and evaluation budget applies to either representation. A separate validation split selects each policy. Every policy is frozen before the evaluation split is played. The manifest records the engine, library, map cache, task and layout SHA-256 values. The runner rejects map-family or layout overlap between phases and reports early engine termination as a failure.

Run with matching builds of the executable and live library from this checkout. The executable must provide `startvec` and `policy_bounds`. Use a cache produced from saved Scenario Editor exports. The supplied manifest is a development pilot with one civilization. Its maps have appeared in other project experiments.

```sh
python3 experiments/task_b3_representation_ablation/run_matched_solo.py \
  --engine build/aoe2sim --library build/libaoe2live.so --cache /path/to/editor_cache.json \
  --manifest experiments/task_b3_representation_ablation/matched-solo-pilot.json \
  --output /path/to/new-output --seeds 101 --rounds 1
```

For a confirmatory run, use a new manifest and hold out families from all earlier policy selection. Use separate seeds for independent training and preserve the paired cases when estimating uncertainty.
