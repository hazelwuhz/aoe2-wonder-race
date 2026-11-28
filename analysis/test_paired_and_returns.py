#!/usr/bin/env python3
"""Regression tests for paired evaluation (#7), transfer failure propagation (#6), and Python/C++ return-mode parity (#15)."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AOE2_REVISED_DIR = Path(os.environ.get("AOE2_REVISED_DIR", "/home/w/strategy-games-ai/aoe2_revised")).resolve()
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(AOE2_REVISED_DIR.parent))

import paired_v11  # noqa: E402
from aoe2_revised.macro_actions import MacroEnv as PyMacroEnv  # noqa: E402
from aoe2_revised.score import training_utility as py_training_utility, wiki_score as py_wiki_score  # noqa: E402


def check_issue_7() -> None:
    def mk_set(n: int, offset: int = 0) -> dict[tuple[str, int], dict]:
        return {("arabia#0", 7000 + offset + i): {"fitness": float(i), "wonder": None} for i in range(n)}

    # 1. Fewer than 30 pairs raises ValueError
    try:
        paired_v11.paired(mk_set(2), mk_set(2))
        raise AssertionError("Expected ValueError on 2-game set")
    except ValueError as exc:
        assert "30 held-out games" in str(exc)

    # 2. Unequal sizes or mismatched keys raise ValueError
    for a, b in ((mk_set(1), mk_set(2)), (mk_set(30, 0), mk_set(30, 1))):
        try:
            paired_v11.paired(a, b)
            raise AssertionError("Expected ValueError on mismatched game keys")
        except ValueError:
            pass

    # 3. Duplicate (map, seed) for the same tag raises ValueError in games()
    with tempfile.TemporaryDirectory() as tmp:
        old_r = paired_v11.R
        try:
            paired_v11.R = tmp
            run_dir = Path(tmp) / "search" / "dup_run"
            run_dir.mkdir(parents=True)
            row = json.dumps({"tag": "test:final", "map": "arabia#0", "seed": 7000, "fitness": 100.0, "wonder": None})
            (run_dir / "games.jsonl").write_text(row + "\n" + row + "\n")
            try:
                paired_v11.games("dup_run", "test:final")
                raise AssertionError("Expected ValueError on duplicate (map, seed)")
            except ValueError as exc:
                assert "repeats test:final game" in str(exc)
        finally:
            paired_v11.R = old_r

    # 4. Valid 30-game paired comparison succeeds
    valid = paired_v11.paired(mk_set(30), mk_set(30))
    assert valid["n"] == 30 and abs(valid["mean_diff"]) < 1e-12


def check_issue_6() -> None:
    script = (ROOT / "results_transfer" / "run_all.sh").read_text()
    assert "set -euo pipefail" in script
    assert script.index("set -euo pipefail") < script.index("xargs") < script.index("echo ALL_DONE")

    proc = subprocess.run(
        ["bash", "-c", 'set -euo pipefail\nprintf "a\\nb\\nc\\n" | xargs -P 2 -L 1 sh -c "exit 3"\necho ALL_DONE\n'],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0, "Expected failing xargs child to fail pipeline"
    assert "ALL_DONE" not in proc.stdout, f"ALL_DONE leaked on child failure: {proc.stdout}"


def check_issue_15() -> None:
    aoe2sim = Path(os.environ.get("AOE2SIM", str(ROOT / "build-local" / "aoe2sim")))
    selftest = aoe2sim.parent / "aoe2selftest"
    liblive = aoe2sim.parent / "libaoe2live.so"
    env_vars = dict(os.environ)
    blas_dir = "/home/w/miniconda3/lib/python3.13/site-packages/opencv_python_headless.libs"
    if Path(blas_dir).is_dir():
        env_vars["LD_LIBRARY_PATH"] = f"{blas_dir}:{env_vars.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    # 1. C++ utility selftest (exact 20s step-reward parity + 1v1 {-1, 0, +1} race_return isolation)
    subprocess.run([str(selftest), "utility", str(AOE2_REVISED_DIR / "data" / "mechanics.json")], check=True, env=env_vars)

    # 2. Pinned 300s trace (seed=7000, interval=20s, tick=0.5, legacy=1): Python MacroEnv vs C++ aoe2sim prior
    py_env = PyMacroEnv(7000, horizon=300.0, interval=20.0, tick=0.5)
    step_rewards = []
    while not py_env.done:
        r, _ = py_env.step(py_env.prior_action_index())
        step_rewards.append(r)
    assert len(step_rewards) == 15
    py_util = py_training_utility(py_env.sim, 300.0, wonder=False, player=1)
    py_wiki = py_wiki_score(py_env.sim, 1)
    assert abs(sum(step_rewards) - py_util["J_total"]) < 1e-12
    assert py_wiki["S"] != py_util["J_total"], "Raw wiki score S must remain distinct from J_total"

    cpp_out = subprocess.check_output(
        [str(aoe2sim), "prior", "--seed", "7000", "--seconds", "300", "--tick", "0.5", "--legacy", "1"],
        text=True,
        env=env_vars,
    )
    kv = {}
    for line in cpp_out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            kv[parts[0]] = parts[1]

    assert kv["utility_definition"] == py_util["J_definition"] == "scaled_sum_v1"
    assert int(kv["events"]) == len(py_env.sim.events) == 566
    # Note: C++ `aoe2sim prior` sets MacroEnv horizon = max(1800, seconds) = 1800, affecting only J_age if an age completes;
    # at 300s in Dark Age, J_age == 0 so all 6 scaled terms and J_total match Python to machine precision.
    for cpp_key, py_key in (
        ("utility_age", "J_age"),
        ("utility_exploration", "explored_fraction"),
        ("utility_military", "S_military"),
        ("utility_economy", "S_economy"),
        ("utility_technology", "S_technology_research"),
        ("utility_society", "S_society"),
    ):
        assert abs(float(kv[cpp_key]) - py_util["scaled"][py_key]) < 1e-12, (cpp_key, kv[cpp_key], py_util["scaled"][py_key])
    assert abs(float(kv["utility_total"]) - py_util["J_total"]) < 1e-12

    # 3. Verify C++ libaoe2live MacroEnv telescoping episode return on solo Wonder mode
    lib = ctypes.CDLL(str(liblive))
    lib.aoe_macro_create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    lib.aoe_macro_create.restype = ctypes.c_void_p
    lib.aoe_macro_prior.argtypes = [ctypes.c_void_p]
    lib.aoe_macro_prior.restype = ctypes.c_int
    lib.aoe_macro_step.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.aoe_macro_step.restype = ctypes.c_double
    lib.aoe_macro_done.argtypes = [ctypes.c_void_p]
    lib.aoe_macro_done.restype = ctypes.c_int
    lib.aoe_macro_destroy.argtypes = [ctypes.c_void_p]

    h = lib.aoe_macro_create(7000, b"gen", b"aztecs", 60.0, 0, None, 0)
    assert h
    try:
        live_rewards = []
        while not lib.aoe_macro_done(h):
            act = lib.aoe_macro_prior(h)
            live_rewards.append(lib.aoe_macro_step(h, act))
        assert len(live_rewards) == 3
        assert live_rewards[0] == 0.0 and live_rewards[1] == 0.0 and live_rewards[2] > 0.25
    finally:
        lib.aoe_macro_destroy(h)


def main() -> int:
    check_issue_7()
    check_issue_6()
    check_issue_15()
    print("test_paired_and_returns: all checks (#6, #7, #15) passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
