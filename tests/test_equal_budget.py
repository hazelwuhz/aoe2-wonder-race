"""Checks of the equal-game-budget tournament harness (no engine needed).

The engine-side ledger is exercised by tests/test_equal_budget_engine.py against a
built aoe2sim; these tests cover the budget arithmetic, the ledger checks, trial
selection, ranking and the per-round equality report.
"""
import contextlib
import io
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
                        # a configuration per T games; whether the space fills it is decided per trial
                        self.assertEqual(plan.native, {"configs_per_trial": g // t})
                        self.assertEqual(plan.budgeted_games, g)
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
            self.assertEqual(len(eb.hyperparameters(algo, 4, 25)), 4)
        with self.assertRaises(eb.BudgetError):
            eb.hyperparameters("rl_q_lin", 5)

    def test_planner_trials_search_settings_without_repeats(self):
        trials = eb.hyperparameters("plan_mcts", 4, 25)
        configs = [c for t in trials for c in t["configs"]]
        self.assertEqual(len(configs), 100)
        self.assertEqual(len({json.dumps(c, sort_keys=True) for c in configs}), 100)
        self.assertEqual(configs[0], eb.PLANNER_DEFAULTS["plan_mcts"])
        self.assertEqual(len(eb.planner_configs("plan_mcts")), 1 + 3 * 3 * 4 * 3 * 2)
        small = eb.hyperparameters("plan_sampled_successors", 4, 25)  # 24 configurations in all
        self.assertEqual([len(t["configs"]) for t in small], [6, 6, 6, 6])
        plan = eb.planner_plan(eb.plan_trial("plan_sampled_successors", 100, 4), small[0])
        self.assertEqual((plan.expected_select, plan.budget_usable), (24, False))
        plan = eb.planner_plan(eb.plan_trial("plan_mcts", 100, 4), trials[0])
        self.assertEqual((plan.expected_select, plan.budget_usable), (100, True))

    def test_mcts_settings_reach_the_engine(self):
        args = eb._planner_args(eb.plan_trial("plan_mcts", 36, 4),
                                {"sims": 16, "mcts_c": 1.0, "lookahead": 60, "depth": 2, "interval": 30})
        self.assertEqual(args, ["--sims", "16", "--mcts-c", "1.0", "--lookahead", "60", "--depth", "2",
                                "--interval", "30"])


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
    @staticmethod
    def m(*wonders, ages=None):
        games = [eb.EvalGame("m#0", 0, "generic", w, 3 if w else (ages or 2), False) for w in wonders]
        return eb.game_metrics(games, 7200)

    def test_selection_uses_wonders_then_time_and_breaks_ties_low(self):
        scores = [(0, self.m(3000, None)), (1, self.m(4000, 4100)), (2, self.m(4000, 4100))]
        self.assertEqual(eb.select_trial(scores), 1)            # more Wonders beats a faster single one
        self.assertEqual(eb.select_trial([(0, self.m(3500, 3600)), (1, self.m(3000, 3200))]), 1)

    def test_ages_never_break_ties(self):
        # ranking is lexicographic on Wonders, median and mean only; a full tie goes to the lower index
        self.assertEqual(eb.select_trial([(0, self.m(None, None, ages=1)), (1, self.m(None, None, ages=2))]), 0)
        self.assertEqual(eb.select_trial([(0, self.m(3000, None, ages=1)), (1, self.m(3000, None, ages=3))]), 0)

    def test_evaluation_results_cannot_choose_the_trial(self):
        # select_trial only sees (index, training-map metrics); a trial that would do better
        # on the evaluation maps but worse on the training maps is not picked.
        train_scores = [(0, self.m(3000, 3100)), (1, self.m(3000, None))]
        self.assertEqual(eb.select_trial(train_scores), 0)

    def test_ranking_counts_wonders_then_censored_median(self):
        g = lambda w: eb.EvalGame("m#0", 0, "generic", w, 3, False)  # noqa: E731
        s = {
            "a": eb.summarize_eval([g(3000), g(None)], 7200),   # 1 Wonder, median (3000+7200)/2
            "b": eb.summarize_eval([g(4000), g(4100)], 7200),   # 2 Wonders
            "c": eb.summarize_eval([g(2000), g(None)], 7200),   # 1 Wonder, lower median than a
        }
        self.assertEqual(eb.rank_algorithms(s), ["b", "c", "a"])
        self.assertEqual(s["a"]["censored_median_s"], 5100.0)
        self.assertEqual(eb.survivors(["b", "c", "a"]), ["b", "c"])

    def test_failed_games_never_count_as_wonders(self):
        s = eb.summarize_eval([eb.EvalGame("m#0", 0, "generic", 3000, 3, True)], 7200)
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

    def test_resume_rebuilds_a_finished_trial_and_rechecks_its_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            sel_games = [{"map": "arabia#0", "seed": 0, "civ": "generic", "wonder": w, "age": 3}
                         for w in (3000, 3100, None, 3300)]
            rl_out = {"selection": {"games": sel_games},
                      "evals": [{"games": [
                          {"map": "oasis#0", "seed": 0, "civ": "franks", "wonder": 3500, "age": 3}]}]}
            engine, _ = self.fake_engine(work, {"rl_train": ledger(32, 4, 1)}, {"rl_train": json.dumps(rl_out)})
            plan = eb.plan_trial("rl_q_lin", 36, 4)
            train, evals = [("arabia#0", 0, "generic")] * 4, [("oasis#0", 0, "franks")]
            res = eb.run_trial(engine, plan, {"lr": 0.02, "eps": 0.1}, 0, train, evals)
            trials = work / "trials.jsonl"
            trials.write_text(json.dumps({"round": 1, **res.row()}) + "\n")
            done = eb.load_finished_trials(trials, 36)
            self.assertEqual(list(done), [(1, "rl_q_lin", 0)])
            self.assertEqual(eb.load_finished_trials(trials, 100), {})
            back = eb.resume_trial(engine, plan, done[(1, "rl_q_lin", 0)], evals)
            self.assertEqual((back.selection["wonders"], back.selection["censored_median_s"]), (3, 3200.0))
            self.assertEqual(back.eval_games[0].wonder_s, 3500)
            moved = dict(done[(1, "rl_q_lin", 0)])
            moved["artifacts"] = {"rl": "/elsewhere/rl_q_lin_t0.rl.json"}
            self.assertEqual(eb.resume_trial(engine, plan, moved, evals).artifacts["rl"],
                             str(work / "rl_q_lin_t0.rl.json"))
            (work / "rl_q_lin_t0.ledger.json").write_text(json.dumps(ledger(31, 4, 1)))
            with self.assertRaises(eb.BudgetError):
                eb.resume_trial(engine, plan, done[(1, "rl_q_lin", 0)], evals)

    def test_rl_trial_reads_selection_not_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            sel_games = [{"map": "arabia#0", "seed": 0, "civ": "generic", "wonder": w, "age": 3}
                         for w in (3000, 3100, None, 3300)]
            rl_out = {"selection": {"games": sel_games},
                      "evals": [{"games": [
                          {"map": "oasis#0", "seed": 0, "civ": "franks", "wonder": 3500, "age": 3}]}]}
            engine, runner = self.fake_engine(work, {"rl_train": ledger(32, 4, 1)}, {"rl_train": json.dumps(rl_out)})
            plan = eb.plan_trial("rl_q_lin", 36, 4)
            train = [("arabia#0", 0, "generic")] * 4
            res = eb.run_trial(engine, plan, {"lr": 0.02, "eps": 0.1}, 0, train, [("oasis#0", 0, "franks")])
            self.assertEqual((res.selection["wonders"], res.selection["n"]), (3, 4))
            self.assertEqual(runner.caps, [36])
            self.assertEqual(res.eval_games[0].wonder_s, 3500)

    def test_training_uses_no_fitness(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            seen = []
            games = [{"map": "arabia#0", "seed": 0, "civ": "generic", "wonder": 3000, "age": 3}] * 4
            outs = {"transfer": json.dumps({"train": {"best": games}, "best_vector": [0.0] * 119}),
                    "rl_train": json.dumps({"selection": {"games": games}, "evals": [{"games": games[:1]}]})}
            engine, runner = self.fake_engine(work, {"transfer": ledger(36, 0, 0, replay=8),
                                                     "rl_train": ledger(32, 4, 1)}, outs)
            inner = engine.runner

            def spy(cmd, **kw):
                seen.append(cmd)
                return inner(cmd, **kw)
            engine.runner = spy
            train = [("arabia#0", 0, "generic")] * 4
            eb.run_trial(engine, eb.plan_trial("ps_cem", 36, 4), {"step": 0.08}, 0, train, [])
            eb.run_trial(engine, eb.plan_trial("rl_q_lin", 36, 4), {"lr": 0.02, "eps": 0.1}, 0, train,
                         [("oasis#0", 0, "franks")])
            t, r = seen
            self.assertEqual(t[t.index("--objective") + 1], "wonders")
            self.assertEqual(r[r.index("--reward-mode") + 1], "cpp")

    def test_planner_trial_plays_each_configuration_and_keeps_the_best(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            games = [{"map": "arabia#0", "seed": 0, "civ": "generic", "wonder": 3000, "age": "imperial",
                      "status": "played"}] * 4
            engine, runner = self.fake_engine(work, {"macroeval": ledger(0, 4, 0)},
                                              {"macroeval": json.dumps({"algos": {"mcts": {"games": games}}})})
            plan = eb.plan_trial("plan_mcts", 8, 4)            # 2 configurations of 4 games
            hp = eb.hyperparameters("plan_mcts", 4, plan.native["configs_per_trial"])[0]
            res = eb.run_trial(engine, plan, hp, 0, [("arabia#0", 0, "generic")] * 4, [])
            self.assertEqual(len(hp["configs"]), 2)
            self.assertEqual(runner.caps, [4, 4])
            self.assertEqual(res.ledger["games"]["select"], 8)
            self.assertEqual(res.chosen_hp, hp["configs"][0])  # tie goes to the first
            self.assertTrue(res.plan.budget_usable)
            row = res.row()
            self.assertEqual(row["chosen_hp"], eb.PLANNER_DEFAULTS["plan_mcts"])
            back = eb.resume_trial(engine, plan, {"round": 1, **row}, [])
            self.assertEqual(back.chosen_hp, res.chosen_hp)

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
                                      "--trials", "2", "--allow-partial-grid", "--min-iterations", "1",
                                      "--games-per-trial", "9", "--plan-only", "--out-dir", d]), 0)
            self.assertEqual(eb.main(["--engine", "x", "--split", str(split), "--algos", "ps_cem",
                                      "--games-per-trial", "10", "--plan-only", "--out-dir", d]), 2)


class IterationFloorTests(unittest.TestCase):
    """Every hyperparameter setting is tried, and every trial gets at least M iterations."""

    def split(self, d, n_train=16):
        p = Path(d) / "split.json"
        p.write_text(json.dumps({"rounds": [{"train": [["arabia#0", i, "generic"] for i in range(n_train)],
                                             "eval": [["oasis#0", 0, "franks"]]}]}))
        return p

    def plan_lines(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = eb.main(argv)
        return rc, [json.loads(l) for l in buf.getvalue().splitlines() if l.strip()]

    def test_iterations_per_family(self):
        self.assertEqual(eb.plan_trial("ps_cem", 400, 16).iterations, 3)    # 16 * (1 + 8*3)
        self.assertEqual(eb.plan_trial("rl_q_lin", 400, 16).iterations, 24)  # (400 - 16) / 16 passes
        self.assertEqual(eb.plan_trial("plan_acmcts", 64, 16).iterations, 3)
        self.assertEqual(eb.plan_trial("plan_mcts", 400, 16).iterations, 0)

    def test_smallest_budget_meets_the_slowest_family(self):
        self.assertEqual(eb.smallest_budget(["ps_cem", "rl_q_lin", "plan_mcts"], 16, 3), 400)
        self.assertEqual(eb.smallest_budget(["rl_q_lin", "plan_acmcts"], 16, 3), 64)
        self.assertEqual(eb.smallest_budget(["ps_cem"], 4, 1), 36)
        with self.assertRaises(eb.BudgetError):
            eb.smallest_budget(["ps_cem"], 16, 0)

    def test_budget_below_the_floor_is_refused(self):
        plans = [eb.plan_trial(a, 272, 16) for a in ("ps_cem", "rl_q_lin")]  # CEM gets 2 generations
        with self.assertRaises(eb.BudgetError):
            eb.check_iteration_floor(plans, 3)
        eb.check_iteration_floor(plans, 2)

    def test_default_command_tries_every_setting_with_the_floor(self):
        with tempfile.TemporaryDirectory() as d:
            rc, lines = self.plan_lines(["--engine", "x", "--split", str(self.split(d)), "--algos",
                                         "ps_cem,rl_q_lin,plan_acmcts,plan_mcts", "--plan-only", "--out-dir", d])
            self.assertEqual(rc, 0)
            head = lines[0]
            self.assertEqual(head["trials"], 4)
            self.assertEqual(head["games_per_trial"], 400)
            self.assertEqual(head["budget_games_per_algorithm"], 1600)
            its = {l["algo"]: l["iterations"] for l in lines[1:]}
            self.assertEqual(its, {"ps_cem": 3, "rl_q_lin": 24, "plan_acmcts": 24, "plan_mcts": 0})

    def test_fewer_trials_than_settings_needs_an_explicit_flag(self):
        with tempfile.TemporaryDirectory() as d:
            argv = ["--engine", "x", "--split", str(self.split(d)), "--algos", "rl_q_lin", "--trials", "2",
                    "--plan-only", "--out-dir", d]
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(eb.main(argv), 2)
            self.assertEqual(self.plan_lines(argv + ["--allow-partial-grid"])[0], 0)

    def test_explicit_budget_below_the_floor_fails_on_the_command_line(self):
        with tempfile.TemporaryDirectory() as d:
            argv = ["--engine", "x", "--split", str(self.split(d)), "--algos", "ps_cem,rl_q_lin",
                    "--games-per-trial", "272", "--plan-only", "--out-dir", d]
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(eb.main(argv), 2)
            self.assertEqual(self.plan_lines(argv + ["--min-iterations", "2"])[0], 0)

    def test_grids_of_different_lengths_are_refused(self):
        self.assertEqual(eb.full_grid_trials(["ps_cem", "rl_q_lin"]), 4)
        saved = eb.HP_GRIDS["rl_q_lin"]
        eb.HP_GRIDS["rl_q_lin"] = saved[:3]
        try:
            with self.assertRaises(eb.BudgetError):
                eb.full_grid_trials(["ps_cem", "rl_q_lin"])
        finally:
            eb.HP_GRIDS["rl_q_lin"] = saved

    def test_floor_error_names_a_budget_that_can_be_spent(self):
        plans = [eb.plan_trial(a, 272, 16) for a in ("ps_cem", "rl_q_lin")]
        with self.assertRaisesRegex(eb.BudgetError, "at least 400"):
            eb.check_iteration_floor(plans, 3)

    def test_check_reports_unexplored_settings_and_floor(self):
        def rows(algo, trials, its):
            return [{"algo": algo, "hp": {"i": i}, "budget_usable": True, "budgeted_games_played": 400,
                     "train_games": 400, "select_games": 0, "eval_games": 0, "replay_games": 0,
                     "cpu_s": 1.0, "iterations": its} for i in range(trials)]
        full = eb.equal_budget_check(rows("ps_cem", 4, 3) + rows("rl_q_lin", 4, 24), 4, 400, 3)
        self.assertTrue(full["all_settings_explored"])
        self.assertTrue(full["iteration_floor_met"])
        part = eb.equal_budget_check(rows("ps_cem", 2, 2), 2, 272, 3)
        self.assertEqual(part["settings_not_explored"], ["ps_cem"])
        self.assertFalse(part["iteration_floor_met"])


if __name__ == "__main__":
    unittest.main()
