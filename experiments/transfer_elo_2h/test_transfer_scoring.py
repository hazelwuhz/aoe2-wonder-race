import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit_suite3_elo import audit, logistic_rating
from transfer_scoring import (
    classify, common_entrant_correlation, main, paired_transfer, split_agent,
)

MAPS = [("meadow#2", "goths"), ("city_of_lakes#2", "generic")]


def duel(agent, seat, mp, civ, score, wonder=None, **extra):
    return {"agent": agent, "eval_mode": seat, "map": mp, "civ": civ,
            "win_score": score, "wonder": wonder, "failed": False, "timeout": False, **extra}


def solo(agent, mp, civ, wonder, **extra):
    return {"agent": agent, "eval_mode": "solo", "map": mp, "civ": civ,
            "win_score": 1.0 if wonder else 0.0, "wonder": wonder,
            "failed": False, "timeout": False, **extra}


def block(algos, score=0.0):
    rows = []
    for algo in algos:
        for mode in ("solo", "1v1"):
            for mp, civ in MAPS:
                rows.append(solo(f"{algo}__{mode}", mp, civ, 3600.0))
                for seat in ("1v1_p1", "1v1_p2"):
                    rows.append(duel(f"{algo}__{mode}", seat, mp, civ, score))
    return rows


class TransferScoringTests(unittest.TestCase):
    def test_agent_names_split_on_last_separator(self):
        self.assertEqual(split_agent("ps_cem__1v1"), ("ps_cem", "1v1"))
        self.assertEqual(split_agent("plan_mcts__base"), ("plan_mcts", "base"))
        self.assertEqual(split_agent("init_mini_winner__base"), ("init_mini_winner", "base"))
        self.assertEqual(split_agent("ps_cem"), ("ps_cem", ""))

    def test_controls_never_join_the_solo_trained_arm(self):
        # Reproduces the 360-vs-288 shape from issue #126: extra untrained controls
        # used to be counted with the solo-trained agents.
        rows = block(["ps_cem", "rl_q_tab"])
        for control in ("plan_mcts__base", "init_mini_winner__base"):
            for mp, civ in MAPS:
                rows.append(solo(control, mp, civ, 3000.0))
                rows.append(duel(control, "1v1_p1", mp, civ, 1.0))
                rows.append(duel(control, "1v1_p2", mp, civ, 1.0))
        out = paired_transfer(rows)
        arms = out["families"]["1v1"]["arms"]
        self.assertEqual(arms["solo_to_1v1"]["n_scheduled"], 8)
        self.assertEqual(arms["1v1_to_1v1"]["n_scheduled"], 8)
        self.assertEqual(arms["solo_to_1v1"]["wins"], 0)
        self.assertEqual(out["controls_excluded"], {"init_mini_winner__base": 6, "plan_mcts__base": 6})

    def test_failure_in_one_arm_removes_the_cell_from_both(self):
        rows = block(["ps_cem"], score=1.0)
        rows.append(duel("ps_cem__1v1", "1v1_p2", "meadow#2", "goths", None, failed=True))
        out = paired_transfer(rows)["families"]["1v1"]
        self.assertEqual(out["n_common_cells"], 3)
        self.assertEqual(out["arms"]["solo_to_1v1"]["n_valid_common"], 3)
        self.assertEqual(out["arms"]["1v1_to_1v1"]["n_valid_common"], 3)
        self.assertEqual(out["arms"]["1v1_to_1v1"]["n_failed"], 1)
        self.assertEqual(out["excluded_cells"], [{
            "algo": "ps_cem", "eval_mode": "1v1_p2", "map": "meadow#2", "civ": "goths",
            "reasons": ["failed in 1v1-trained arm"]}])

    def test_algorithm_missing_from_one_arm_is_reported_not_compared(self):
        rows = [r for r in block(["ps_cem", "rl_ppo"]) if r["agent"] != "rl_ppo__1v1"]
        out = paired_transfer(rows)["families"]["1v1"]
        self.assertEqual(out["common_algorithms"], ["ps_cem"])
        self.assertEqual(out["algorithms_without_common_cells"], ["rl_ppo"])
        self.assertEqual(out["arms"]["solo_to_1v1"]["n_valid_common"], 4)
        self.assertTrue(all("missing in 1v1-trained arm" in e["reasons"] for e in out["excluded_cells"]))

    def test_wins_draws_losses_and_points_are_separate(self):
        rows = block(["ps_cem"])
        cells = [r for r in rows if r["agent"] == "ps_cem__solo" and r["eval_mode"] != "solo"]
        for r, (score, wonder) in zip(cells, [(1.0, 2900.0), (0.5, None), (0.5, None), (0.0, None)]):
            r["win_score"], r["wonder"] = score, wonder
        arm = paired_transfer(rows)["families"]["1v1"]["arms"]["solo_to_1v1"]
        self.assertEqual((arm["wins"], arm["draws"], arm["losses"]), (1, 2, 1))
        self.assertEqual(arm["win_rate"], 0.25)
        self.assertEqual(arm["mean_match_points"], 0.5)
        self.assertEqual(arm["completions"], 1)

    def test_timeouts_failures_and_time_limit_draws_differ(self):
        self.assertEqual(classify(duel("a__solo", "1v1_p1", "m#2", "c", None, timeout=True))["status"], "timeout")
        self.assertEqual(classify(duel("a__solo", "1v1_p1", "m#2", "c", None,
                                       match={"timeout": True}))["status"], "timeout")
        self.assertEqual(classify(duel("a__solo", "1v1_p1", "m#2", "c", None, failed=True))["status"], "failed")
        self.assertEqual(classify(duel("a__solo", "1v1_p1", "m#2", "c", None))["status"], "failed")
        draw = classify(duel("a__solo", "1v1_p1", "m#2", "c", 0.5))
        self.assertEqual((draw["status"], draw["score"]), ("valid", 0.5))

    def test_invalid_scores_are_rejected(self):
        with self.assertRaises(ValueError):
            classify(duel("a__solo", "1v1_p1", "m#2", "c", 0.7))
        with self.assertRaises(ValueError):
            classify({**solo("a__solo", "m#2", "c", None), "win_score": 1.0})

    def test_suite3_record_layout_is_read(self):
        rows = []
        for mode in ("solo", "1v1"):
            rows.append({"agent": f"ps_cem__{mode}", "eval_mode": "solo_counterfactual", "map": "m#2",
                         "civ": "huns", "win_score": 1.0, "wonder_s": 3000.0, "failed": False})
            rows.append({"agent": f"ps_cem__{mode}", "eval_mode": "1v1_p1", "map": "m#2", "civ": "huns",
                         "win_score": 1.0 if mode == "solo" else 0.0, "wonder_s": 3100.0 if mode == "solo" else None,
                         "failed": False})
        out = paired_transfer(rows)["families"]
        self.assertEqual(out["solo"]["arms"]["solo_to_solo"]["median_completed_wonder_min"], 50.0)
        self.assertEqual(out["1v1"]["arms"]["solo_to_1v1"]["wins"], 1)
        self.assertEqual(out["1v1"]["arms"]["1v1_to_1v1"]["losses"], 1)

    def test_retry_replaces_the_earlier_failed_record(self):
        rows = block(["ps_cem"])
        rows.insert(0, duel("ps_cem__solo", "1v1_p1", "meadow#2", "goths", None, failed=True))
        out = paired_transfer(rows)
        self.assertEqual(out["records_replaced_by_retry"], 1)
        self.assertEqual(out["families"]["1v1"]["n_common_cells"], 4)

    def test_algorithm_filter_is_explicit(self):
        out = paired_transfer(block(["ps_cem", "rl_ppo"]), algorithms=["ps_cem"])
        self.assertEqual(out["families"]["1v1"]["common_algorithms"], ["ps_cem"])
        self.assertEqual(out["algorithms_not_requested"], ["rl_ppo"])

    def test_correlation_uses_only_shared_entrants(self):
        solo_minutes = {"a": 40.0, "b": 50.0, "c": 60.0, "d": 70.0}
        rating = {"a": 1700.0, "b": 1600.0, "c": 1500.0, "e": 1200.0}
        out = common_entrant_correlation(solo_minutes, rating)
        self.assertEqual(out["entrants"], ["a", "b", "c"])
        self.assertEqual(out["dropped_entrants"], ["d", "e"])
        self.assertEqual(out["pearson_r"], -1.0)
        self.assertEqual(out["spearman_rho"], -1.0)

    def test_spearman_handles_ties(self):
        out = common_entrant_correlation({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0},
                                         {"a": 1.0, "b": 1.0, "c": 2.0, "d": 3.0})
        self.assertAlmostEqual(out["spearman_rho"], 0.9487, places=4)

    def test_command_line_writes_json(self):
        with TemporaryDirectory() as folder:
            src, dst = Path(folder) / "games.jsonl", Path(folder) / "paired.json"
            src.write_text("".join(json.dumps(r) + "\n" for r in block(["ps_cem"])))
            self.assertEqual(main([str(src), "--out", str(dst)]), 0)
            self.assertEqual(json.loads(dst.read_text())["families"]["1v1"]["n_common_cells"], 4)


class Suite3EloAuditTests(unittest.TestCase):
    def test_rating_is_centred_and_monotone_in_points(self):
        ratings = logistic_rating({"a": 0.75, "b": 0.5, "c": 0.0}, clamp=0.01)
        self.assertAlmostEqual(sum(ratings.values()) / 3, 1500.0, places=0)
        self.assertGreater(ratings["a"], ratings["b"])
        self.assertGreater(ratings["b"], ratings["c"])

    def test_spearman_does_not_depend_on_the_clamp(self):
        analysis = {"by_algorithm": [
            {"algo": a, "solo_to_1v1_win_pct": p, "1v1_to_1v1_win_pct": p}
            for a, p in (("a", 80.0), ("b", 50.0), ("c", 10.0), ("d", 0.0))]}
        factorial = {"by_algorithm": [{"algo": a, "med_min": m}
                                      for a, m in (("a", 45.0), ("b", 60.0), ("c", 55.0), ("d", 70.0), ("e", 50.0))]}
        out = audit(analysis, factorial, (0.001, 0.05))
        self.assertEqual(out["points_vs_solo_time"]["dropped_entrants"], ["e"])
        rhos = {v["spearman_rho"] for v in out["logistic_rating_by_clamp"].values()}
        self.assertEqual(rhos, {out["points_vs_solo_time"]["spearman_rho"]})
        rs = [v["pearson_r"] for v in out["logistic_rating_by_clamp"].values()]
        self.assertNotEqual(rs[0], rs[1])
        self.assertEqual(out["algorithms_with_zero_points"], ["d"])


if __name__ == "__main__":
    unittest.main()
