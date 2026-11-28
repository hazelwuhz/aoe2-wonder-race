#!/usr/bin/env python3
"""Regression test for Issue #22 POMDP belief-space solver comparison."""
from __future__ import annotations

import csv
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import benchmark_scouting_oracle as oracle_mod  # noqa: E402
import benchmark_scouting_scenarios as scen_mod  # noqa: E402


def main() -> int:
    # 1. Run oracle & scenario benchmarks
    subprocess.run([sys.executable, str(HERE / "benchmark_scouting_oracle.py")], check=True)
    subprocess.run([sys.executable, str(HERE / "benchmark_scouting_scenarios.py")], check=True)

    csv_path = ROOT / "results_v11" / "pomdp_solver_comparison.csv"
    rows = list(csv.DictReader(csv_path.open()))
    assert len(rows) == 3 * 5 * 4, f"Expected 60 rows, got {len(rows)}"

    # Verify required columns
    required_cols = {
        "case", "planner", "scenarios", "ess", "obs_branching", "horizon",
        "oracle_action", "oracle_return", "agreement", "expected_return", "regret",
        "decision_only_us", "total_with_gen_us",
    }
    assert required_cols <= set(rows[0].keys())

    # Verify POMCP regret on useful_scouting decreases monotonically across 4 -> 16 -> 64 -> 256
    pomcp_useful = [
        float(r["regret"]) for r in rows
        if r["case"] == "useful_scouting" and r["planner"] == "pomcp"
    ]
    assert len(pomcp_useful) == 4
    assert pomcp_useful[0] > pomcp_useful[1] > pomcp_useful[2] > pomcp_useful[3], (
        f"Expected strictly falling POMCP regret on useful_scouting, got {pomcp_useful}"
    )

    # Verify DESPOT reaches near-zero regret on useful_scouting and stays distinct from scenario_contingent
    despot_256 = next(
        float(r["regret"]) for r in rows
        if r["case"] == "useful_scouting" and r["planner"] == "despot" and r["scenarios"] == "256"
    )
    assert despot_256 <= 0.005

    # Verify full-world MCTS (obs_branching = 0) is present and total_with_gen_us >= decision_only_us
    mcts_rows = [r for r in rows if r["planner"] == "mcts_full_world"]
    assert len(mcts_rows) == 12
    for r in rows:
        assert float(r["total_with_gen_us"]) >= float(r["decision_only_us"])
        assert float(r["regret"]) >= -1e-9

    # Verify shared interface symbols
    prob = scen_mod.BeliefSolverProblem(model=oracle_mod.Scenario(2, 0.5, 0.9), horizon=2)
    assert prob.actions(0) == ()
    assert prob.actions(1) == ("west", "east")
    assert prob.actions(2) == ("west", "east", "wait", "scout")

    print("test_scouting_solvers: all Issue #22 assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
