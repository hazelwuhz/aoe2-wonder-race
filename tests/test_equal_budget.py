"""Checks of the equal-game-budget tournament harness (no engine needed).

The engine-side ledger is exercised by tests/test_equal_budget_engine.sh against a
built aoe2sim; these tests cover the budget arithmetic, the ledger checks, trial
selection, ranking and the per-round equality report.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "equal_budget"))
import equal_budget_tournament as eb  # noqa: E402


def ledger(train=0, select=0, eval_=0, replay=0, other=0, horizon=7200, refused=0):
    games = {"train": train, "select": select, "eval": eval_, "replay": replay, "other": other}
    spans = {k: ({"min": horizon, "max": horizon} if v else None) for k, v in games.items()}
    return {"version": "game-ledger-1", "games": games, "horizon_s": spans, "refused": refused}


class PlanTests(unittest.TestCase):
    def test_every_trainable_family_spends_exactly_the_budget(self):
        for t in (1, 4, 16):
            for g in eb.valid_budgets(t, 4):
                for algo, (family, _) in eb.ALGORITHMS.items():
                    plan = eb.plan_trial(algo, g, t)
                    if family == "planner":
                        self.assertFalse(plan.budget_usable)
                        self.assertEqual(plan.budgeted_games, t)
                    else:
                        self.assertTrue(plan.budget_usable)
                        self.assertEqual(plan.budgeted_games, g, algo)

    def test_vector_search_generations(self):
        plan = eb.plan_trial("ps_cem", 144, 16)  # 16 * (1 + 8): start vector + one generation
        self.assertEqual(plan.native, {"budget_candidates": 8})
        plan = eb.plan_trial("ps_cem", 16 * 33, 16)
        self.assertEqual(plan.native, {"budget_candidates": 32})

    def test_rl_reserves_selection_games(self):
        plan = eb.plan_trial("rl_q_lin", 36, 4)
        self.assertEqual(plan.native, {"episodes": 32})
        self.assertEqual((plan.expected_train, plan.expected_select), (32, 4))

    def test_budget_that_some_family_cannot_spend_exactly_is_refused(self):
        with self.assertRaises(eb.BudgetError):
            eb.plan_trial("ps_cem", 40, 4)      # 40/4 - 1 = 9 is not a multiple of 8
        with self.assertRaises(eb.BudgetError):
            eb.plan_trial("ps_cem", 4, 4)       # no generation at all
        with self.assertRaises(eb.BudgetError):
            eb.plan_trial("rl_q_lin", 4, 4)     # no training episodes left

    def test_uncovered_algorithms_say_why(self):
        with self.assertRaisesRegex(eb.BudgetError, "wip/transfer-1v1"):
            eb.plan_trial("rl_ppo", 36, 4)
        with self.assertRaisesRegex(eb.BudgetError, "unknown"):
            eb.plan_trial("no_such_algo", 36, 4)

    def test_same_number_of_trials_for_everyone(self):
        for algo in eb.ALGORITHMS:
            self.assertEqual(len(eb.hyperparameters(algo, 4)), 4)
        with self.assertRaises(eb.BudgetError):
            eb.hyperparameters("plan_mcts", 5)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.plan = eb.plan_trial("rl_q_lin", 36, 4)

    def test_exact_ledger_passes(self):
        eb.check_ledger(ledger(32, 4, 8), self.plan, 7200, eval_games=8)

    def test_one_game_more_or_less_fails(self):
        for bad in (ledger(33, 4, 8), ledger(31, 4, 8), ledger(32, 3, 8), ledger(32, 4, 9)):
            with self.assertRaises(eb.BudgetError):
                eb.check_ledger(bad, self.plan, 7200, eval_games=8)

    def test_refusal_and_unlabelled_games_fail(self):
        with self.assertRaisesRegex(eb.BudgetError, "refused"):
            eb.check_ledger(ledger(32, 4, 8, refused=1), self.plan, 7200, eval_games=8)
        with self.assertRaisesRegex(eb.BudgetError, "without a phase"):
            eb.check_ledger(ledger(32, 4, 8, other=1), self.plan, 7200, eval_games=8)

    def test_shortened_games_fail(self):
        short = ledger(32, 4, 8)
        short["horizon_s"]["train"] = {"min": 3600, "max": 7200}
        with self.assertRaisesRegex(eb.BudgetError, "horizon"):
            eb.check_ledger(short, self.plan, 7200, eval_games=8)

    def test_merge(self):
        m = eb.merge_ledgers(ledger(32, 4), ledger(eval_=8))
        self.assertEqual(m["games"]["train"], 32)
        self.assertEqual(m["games"]["eval"], 8)


class SelectionAndRankingTests(unittest.TestCase):
    def test_selection_uses_training_fitness_and_breaks_ties_low(self):
        self.assertEqual(eb.select_trial([(0, 1.2), (1, 1.5), (2, 1.5)]), 1)

    def test_evaluation_results_cannot_choose_the_trial(self):
        # select_trial only sees (index, training fitness); a trial that would do better on
        # the evaluation maps but worse on the training maps is not picked.
        train_scores = [(0, 1.40), (1, 1.30)]
        eval_scores_if_leaked = {0: 1.1, 1: 1.9}
        self.assertEqual(eb.select_trial(train_scores), 0)
        self.assertNotEqual(eb.select_trial(train_scores), max(eval_scores_if_leaked, key=eval_scores_if_leaked.get))

    def test_ranking_counts_wonders_then_censored_median(self):
        g = lambda w: eb.EvalGame("m#0", 0, "generic", w, 1.0, "imperial", False)  # noqa: E731
        s = {
            "a": eb.summarize_eval([g(3000), g(None)], 7200),   # 1 Wonder, median (3000+7200)/2
            "b": eb.summarize_eval([g(4000), g(4100)], 7200),   # 2 Wonders
            "c": eb.summarize_eval([g(2000), g(None)], 7200),   # 1 Wonder, lower median than a
        }
        self.assertEqual(eb.rank_algorithms(s), ["b", "c", "a"])
        self.assertEqual(s["a"]["censored_median_s"], 5100.0)
        self.assertEqual(eb.survivors(["b", "c", "a"]), ["b", "c"])

    def test_failed_games_never_count_as_wonders(self):
        s = eb.summarize_eval([eb.EvalGame("m#0", 0, "generic", 3000, 1.5, "imperial", True)], 7200)
        self.assertEqual((s["wonders"], s["failed"], s["censored_median_s"]), (0, 1, 7200))


class EqualityReportTests(unittest.TestCase):
    def rows(self, algo, budgeted, trials=2, usable=True):
        return [{"algo": algo, "budgeted_games_played": budgeted, "train_games": budgeted, "select_games": 0,
                 "eval_games": 0, "replay_games": 0, "cpu_s": 10.0 * (i + 1), "budget_usable": usable}
                for i in range(trials)]

    def test_equal(self):
        rows = self.rows("a", 36) + self.rows("b", 36) + self.rows("p", 4, usable=False)
        r = eb.equal_budget_check(rows, 2, 36)
        self.assertTrue(r["equal_trials"])
        self.assertTrue(r["equal_games_trainable"])
        self.assertEqual(r["budget_not_usable"], ["p"])
        self.assertEqual(r["per_algorithm"]["a"]["cpu_s"], 30.0)

    def test_unequal_is_reported(self):
        r = eb.equal_budget_check(self.rows("a", 36) + self.rows("b", 30), 2, 36)
        self.assertFalse(r["equal_games_trainable"])
        r = eb.equal_budget_check(self.rows("a", 36) + self.rows("b", 36, trials=1), 2, 36)
        self.assertFalse(r["equal_trials"])


class EngineCallTests(unittest.TestCase):
    """run_trial against a fake engine that writes what aoe2sim would write."""

    def fake_engine(self, work, ledger_by_tag, outputs):
        def runner(cmd, env=None, stdout=None, stderr=None):
            out = Path(cmd[cmd.index("--out") + 1])
            out.write_text(outputs[cmd[1]])
            lp = Path(cmd[cmd.index("--ledger-out") + 1])
            lp.write_text(json.dumps(ledger_by_tag[cmd[1]]))
            if "--ledger-train-cap" in cmd:
                runner.caps.append(int(cmd[cmd.index("--ledger-train-cap") + 1]))
            return SimpleNamespace(returncode=0)
        runner.caps = []
        return eb.Engine(Path("aoe2sim"), work, 4, 7200, {}, runner=runner), runner

    def test_rl_trial_reads_selection_not_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            rl_out = {"selection": {"fitness": 1.25, "games": [{}] * 4},
                      "evals": [{"fitness": 1.9, "games": [
                          {"map": "oasis#0", "seed": 0, "civ": "franks", "wonder": 3500, "fitness": 1.51, "age": 3}]}]}
            engine, runner = self.fake_engine(work, {"rl_train": ledger(32, 4, 1)}, {"rl_train": json.dumps(rl_out)})
            plan = eb.plan_trial("rl_q_lin", 36, 4)
            train = [("arabia#0", 0, "generic")] * 4
            res = eb.run_trial(engine, plan, {"lr": 0.02, "eps": 0.1}, 0, train, [("oasis#0", 0, "franks")])
            self.assertEqual(res.selection_fitness, 1.25)
            self.assertEqual(runner.caps, [36])
            self.assertEqual(res.eval_games[0].wonder_s, 3500)

    def test_trial_with_wrong_game_count_stops(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            out = {"train": {"best": [{"fitness": 1.2}] * 4}, "best_vector": [0.0] * 119}
            engine, _ = self.fake_engine(work, {"transfer": ledger(35, 0, 0, replay=8)},
                                         {"transfer": json.dumps(out)})
            plan = eb.plan_trial("ps_cem", 36, 4)
            with self.assertRaises(eb.BudgetError):
                eb.run_trial(engine, plan, {"step": 0.08}, 0, [("arabia#0", 0, "generic")] * 4, [])

    def test_full_length_is_required_on_the_command_line(self):
        with tempfile.TemporaryDirectory() as d:
            split = Path(d) / "split.json"
            split.write_text(json.dumps({"rounds": [{"train": [["arabia#0", 0, "generic"]],
                                                     "eval": [["oasis#0", 0, "franks"]]}]}))
            with self.assertRaises(SystemExit):
                eb.main(["--engine", "x", "--split", str(split), "--algos", "ps_cem",
                         "--games-per-trial", "9", "--horizon", "3600", "--out-dir", d])
            self.assertEqual(eb.main(["--engine", "x", "--split", str(split), "--algos", "ps_cem,rl_q_lin",
                                      "--trials", "2", "--games-per-trial", "9", "--plan-only", "--out-dir", d]), 0)
            self.assertEqual(eb.main(["--engine", "x", "--split", str(split), "--algos", "ps_cem",
                                      "--games-per-trial", "10", "--plan-only", "--out-dir", d]), 2)


if __name__ == "__main__":
    unittest.main()
