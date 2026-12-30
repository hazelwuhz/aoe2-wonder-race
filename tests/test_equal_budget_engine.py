"""Engine-side checks of the game ledger (src/game_ledger.hpp).

Needs a built aoe2sim and its data package; skipped otherwise:

    AOE2SIM=build-local/aoe2sim python3 -m unittest tests.test_equal_budget_engine

Games here are 600 game seconds long so the test runs in about a minute. That
tests the counting only; tournament games stay at the full 7,200 seconds.
"""
import gzip
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = os.environ.get("AOE2SIM")
H = "600"
TRAIN = "arabia#0@0:generic,acropolis#0@0:britons"
EVAL = "oasis#0@0:franks"


@unittest.skipUnless(ENGINE and Path(ENGINE).exists(), "set AOE2SIM to a built aoe2sim")
class LedgerEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.env = os.environ.copy()
        if "AOE_REAL_MAP_CACHE" not in cls.env:
            cache = cls.dir / "cache.json"
            with gzip.open(ROOT / "results_v11/scenario_cache/named_map_cache_real.json.gz", "rb") as s, cache.open("wb") as d:
                shutil.copyfileobj(s, d)
            cls.env["AOE_REAL_MAP_CACHE"] = str(cache)
        (cls.dir / "tasks.json").write_text(json.dumps({
            "train": [{"map": "arabia#0", "seed": 0, "civ": "generic"}, {"map": "acropolis#0", "seed": 0, "civ": "britons"}],
            "eval": [{"map": "oasis#0", "seed": 0, "civ": "franks"}],
        }))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_engine(self, args, name):
        ledger = self.dir / f"{name}.ledger.json"
        p = subprocess.run([ENGINE, *args, "--ledger-out", str(ledger)], env=self.env,
                           capture_output=True, text=True, cwd=self.dir)
        return p.returncode, json.loads(ledger.read_text())

    def test_transfer_counts_start_vector_and_every_candidate(self):
        rc, lg = self.run_engine(["transfer", "--method", "cem", "--train", TRAIN, "--budget", "8", "--rng", "1",
                                  "--seconds", H, "--threads", "4", "--reach", "fixed", "--out", "t.json",
                                  "--ledger-train-cap", "18"], "transfer")
        self.assertEqual(rc, 0)
        self.assertEqual(lg["games"], {"train": 18, "select": 0, "eval": 0, "replay": 4, "other": 0})
        self.assertEqual(lg["horizon_s"]["train"], {"min": 600, "max": 600})

    def test_cap_refuses_the_next_game_and_fails_the_command(self):
        rc, lg = self.run_engine(["transfer", "--method", "cem", "--train", TRAIN, "--budget", "8", "--rng", "1",
                                  "--seconds", H, "--threads", "4", "--reach", "fixed", "--out", "t2.json",
                                  "--ledger-train-cap", "17"], "cap")
        self.assertNotEqual(rc, 0)
        self.assertEqual(lg["games"]["train"], 17)
        self.assertGreaterEqual(lg["refused"], 1)

    def test_rl_train_selection_and_final_evaluation(self):
        for algo in ("q_lin", "ac_gae", "fqi_trees", "dagger", "dyna_q"):
            rc, lg = self.run_engine(["rl_train", "--algo", algo, "--tasks", "tasks.json", "--test-key", "eval",
                                      "--select-key", "train", "--final-eval-only", "--episodes", "8",
                                      "--workers", "4", "--horizon", H, "--out", f"{algo}.json",
                                      "--ledger-train-cap", "10"], algo)
            self.assertEqual(rc, 0, algo)
            self.assertEqual(lg["games"], {"train": 8, "select": 2, "eval": 1, "replay": 0, "other": 0}, algo)
            out = json.loads((self.dir / f"{algo}.json").read_text())
            self.assertEqual(len(out["selection"]["games"]), 2, algo)

    def test_rl_train_cap(self):
        rc, lg = self.run_engine(["rl_train", "--algo", "q_lin", "--tasks", "tasks.json", "--test-key", "eval",
                                  "--select-key", "train", "--episodes", "8", "--workers", "4", "--horizon", H,
                                  "--out", "capped.json", "--ledger-train-cap", "9"], "rlcap")
        self.assertNotEqual(rc, 0)
        self.assertLessEqual(lg["games"]["train"] + lg["games"]["select"], 9)

    def test_macroeval_phases(self):
        rc, lg = self.run_engine(["macroeval", "--method", "acmcts", "--train", TRAIN, "--tasks", TRAIN,
                                  "--episodes", "8", "--sims", "2", "--seconds", H, "--threads", "4",
                                  "--reach", "fixed", "--ac-out", "ac.json", "--out", "m.json",
                                  "--ledger-phase", "select", "--ledger-train-cap", "10"], "acmcts")
        self.assertEqual(rc, 0)
        self.assertEqual(lg["games"], {"train": 8, "select": 2, "eval": 0, "replay": 0, "other": 0})

    def test_macroeval_mcts_settings_are_used(self):
        def play(extra, name):
            rc, _ = self.run_engine(["macroeval", "--method", "mcts", "--train", "arabia#0@0:generic",
                                     "--tasks", "arabia#0@0:generic", "--sims", "4", "--seconds", H,
                                     "--threads", "1", "--reach", "fixed", "--out", f"{name}.json", *extra], name)
            self.assertEqual(rc, 0, name)
            return json.loads((self.dir / f"{name}.json").read_text())["algos"]["mcts"]["games"][0]
        default = play([], "mdef")
        explicit = play(["--mcts-c", "0.3", "--lookahead", "240", "--depth", "3", "--interval", "20"], "mexp")
        other = play(["--mcts-c", "1.0", "--lookahead", "60", "--depth", "2"], "malt")
        self.assertEqual(default["commands"], explicit["commands"])  # the defaults are the engine's own
        self.assertNotEqual(default["commands"], other["commands"])  # and the settings change the game
        p = subprocess.run([ENGINE, "macroeval", "--method", "mcts", "--tasks", "arabia#0@0:generic",
                            "--mcts-c", "0", "--out", str(self.dir / "bad.json")], env=self.env, capture_output=True)
        self.assertNotEqual(p.returncode, 0)

    def test_rl_train_logs_every_training_game(self):
        rc, _ = self.run_engine(["rl_train", "--algo", "ac_gae", "--tasks", "tasks.json", "--test-key", "eval",
                                 "--episodes", "4", "--workers", "2", "--horizon", H, "--out", "games.json"], "games")
        self.assertEqual(rc, 0)
        curve = json.loads((self.dir / "games.json").read_text())["train_curve"]
        games = [g for point in curve for g in point["games"]]
        self.assertEqual([g["map"] for g in games], ["arabia#0", "acropolis#0", "arabia#0", "acropolis#0"])
        self.assertTrue(all("noop_decisions" in g and "wonder" in g for g in games))

    def test_transfer_wonder_objective(self):
        rc, _ = self.run_engine(["transfer", "--method", "cem", "--train", TRAIN, "--budget", "8", "--rng", "1",
                                 "--seconds", H, "--threads", "4", "--reach", "fixed", "--objective", "wonders",
                                 "--out", "obj.json"], "obj")
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads((self.dir / "obj.json").read_text())["objective"], "wonders")
        p = subprocess.run([ENGINE, "transfer", "--objective", "speed"], env=self.env, capture_output=True)
        self.assertNotEqual(p.returncode, 0)

    def test_no_fitness_unless_legacy(self):
        def game(extra, name):
            rc, _ = self.run_engine(["macroeval", "--method", "prior", "--train", "arabia#0@0:generic",
                                     "--tasks", "arabia#0@0:generic", "--seconds", H, "--threads", "1",
                                     "--reach", "fixed", "--out", f"{name}.json", *extra], name)
            self.assertEqual(rc, 0, name)
            return json.loads((self.dir / f"{name}.json").read_text())["algos"]["prior"]["games"][0]
        self.assertNotIn("fitness", game([], "plain"))
        self.assertIn("fitness", game(["--legacy-fitness"], "legacy"))
        for args in (["transfer", "--objective", "fitness"], ["transfer", "--agg", "cvar25"],
                     ["rl_train", "--algo", "q_lin", "--tasks", str(self.dir / "tasks.json"), "--reward-mode", "combined"]):
            p = subprocess.run([ENGINE, *args], env=self.env, capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0, args)
            self.assertIn("--legacy-fitness", p.stderr, args)
        rc, _ = self.run_engine(["rl_train", "--algo", "q_lin", "--tasks", "tasks.json", "--test-key", "eval",
                                 "--episodes", "2", "--workers", "2", "--horizon", H, "--out", "rlplain.json"], "rlplain")
        self.assertEqual(rc, 0)
        out = json.loads((self.dir / "rlplain.json").read_text())
        self.assertEqual(out["reward_mode"], "cpp")
        self.assertNotIn("fitness", json.dumps(out))

    def test_cpp_reward_keeps_age_rewards_on_the_last_step(self):
        # 23 Dec 2026: "cpp" no longer takes back two thirds of the age rewards on the last step.
        # The same game under both modes differs in return by exactly 2/3 of the age bonus.
        horizon = 2400
        returns, games = {}, {}
        for mode in ("cpp", "cpp_takeback"):
            rc, _ = self.run_engine(["rl_train", "--algo", "q_lin", "--tasks", "tasks.json", "--test-key", "eval",
                                     "--episodes", "1", "--workers", "1", "--horizon", str(horizon),
                                     "--reward-mode", mode, "--out", f"rw_{mode}.json"], f"rw_{mode}")
            self.assertEqual(rc, 0, mode)
            out = json.loads((self.dir / f"rw_{mode}.json").read_text())
            self.assertEqual(out["reward_mode"], mode)
            returns[mode] = out["train_curve"][-1]["mean_return"]
            games[mode] = out["train_curve"][-1]["games"][0]
        g = games["cpp"]
        self.assertEqual({k: g[k] for k in ("feudal_at", "castle_at", "imperial_at")},
                         {k: games["cpp_takeback"][k] for k in ("feudal_at", "castle_at", "imperial_at")})
        ages = sum((horizon - t) / horizon for t in (g["feudal_at"], g["castle_at"], g["imperial_at"])
                   if t is not None and t >= 0)
        self.assertGreater(ages, 0, "the test game should reach at least one age")
        self.assertAlmostEqual(returns["cpp"] - returns["cpp_takeback"], 2 / 3 * ages, places=6)

    def test_live_api_keeps_age_rewards_when_asked(self):
        # analysis/rl_suite.py plays through libaoe2live; aoe_macro_set_keep_age_rewards gives it
        # the same last step as rl_train --reward-mode cpp, and the default keeps the old reward.
        import ctypes
        lib_path = Path(ENGINE).parent / "libaoe2live.so"
        if not lib_path.exists():
            self.skipTest("libaoe2live.so not built")
        os.environ.setdefault("AOE_REAL_MAP_CACHE", self.env["AOE_REAL_MAP_CACHE"])
        L = ctypes.CDLL(str(lib_path))
        L.aoe_macro_create.restype = ctypes.c_void_p
        L.aoe_macro_create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_double, ctypes.c_int,
                                       ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        for f in ("aoe_macro_prior", "aoe_macro_done", "aoe_macro_destroy"):
            getattr(L, f).argtypes = [ctypes.c_void_p]
        L.aoe_macro_step.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.aoe_macro_step.restype = ctypes.c_double
        L.aoe_macro_set_keep_age_rewards.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.aoe_macro_result.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        horizon, out = 2400.0, {}
        for keep in (0, 1):
            h = L.aoe_macro_create(0, b"arabia#0", b"generic", horizon, 1, None, 0)
            self.assertTrue(h)
            L.aoe_macro_set_keep_age_rewards(h, keep)
            ret = 0.0
            while not L.aoe_macro_done(h):
                ret += L.aoe_macro_step(h, L.aoe_macro_prior(h))
            b = (ctypes.c_double * 16)()
            L.aoe_macro_result(h, b, 16)
            out[keep] = (ret, tuple(b[13:16]))
            L.aoe_macro_destroy(h)
        self.assertEqual(out[0][1], out[1][1])
        ages = sum((horizon - t) / horizon for t in out[0][1] if t >= 0)
        self.assertGreater(ages, 0)
        self.assertAlmostEqual(out[1][0] - out[0][0], 2 / 3 * ages, places=6)

    def test_bad_ledger_options(self):
        p = subprocess.run([ENGINE, "transfer", "--ledger-train-cap", "0"], env=self.env, capture_output=True)
        self.assertEqual(p.returncode, 2)
        p = subprocess.run([ENGINE, "transfer", "--ledger-phase", "warmup"], env=self.env, capture_output=True)
        self.assertEqual(p.returncode, 2)


if __name__ == "__main__":
    unittest.main()
