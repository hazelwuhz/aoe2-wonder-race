import json
import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("WONDER_TRANSFER_OUT", tempfile.mkdtemp(prefix="wonder-transfer-test-"))
with patch.dict(sys.modules, {
    "common_upgraded": types.ModuleType("common_upgraded"),
    "tournament_24_algos": types.ModuleType("tournament_24_algos"),
}):
    import transfer_elo_runner as runner


class DuelWinnerValidationTest(unittest.TestCase):
    def run_match(self, winner):
        response = {
            "map": "arabia#2", "seed": 2, "civ": "huns", "players": 2,
            "horizon": 7200,
            "p1": {"controller": {"type": "vec"}},
            "p2": {"controller": {"type": "vec"}},
        }
        if winner != "missing":
            response["winner"] = winner
        result = SimpleNamespace(returncode=0, stdout=json.dumps(response), stderr="")
        with patch.object(runner, "verified_map", return_value={}), \
             patch.object(runner, "artifact_sha256", return_value="hash"), \
             patch.object(runner, "controller_input", side_effect=lambda x: x), \
             patch.object(runner, "benchmark_env", return_value={}), \
             patch.object(runner.subprocess, "run", return_value=result):
            return runner.run_duel_match("arabia#2", 2, "huns", 2,
                                         {"type": "vec"}, {"type": "vec"})

    def test_valid_winners_and_draw_are_accepted(self):
        for winner in (0, 1, 2):
            with self.subTest(winner=winner):
                result = self.run_match(winner)
                self.assertFalse(result.get("failed", False))
                self.assertEqual(result["winner"], winner)

    def test_missing_or_invalid_winner_is_a_failure(self):
        for winner in ("missing", None, -1, 3, True, "1"):
            with self.subTest(winner=winner):
                result = self.run_match(winner)
                self.assertTrue(result["failed"])
                self.assertIsNone(result["winner"])

    def test_resume_rejects_unverified_and_failed_outcomes(self):
        for outcome in ({}, {"winner": None}, {"winner": 3},
                        {"winner": 0, "failed": True}, {"winner": 0, "timeout": True}):
            with self.subTest(outcome=outcome):
                self.assertFalse(runner.valid_duel_outcome(outcome, 2))
        self.assertTrue(runner.valid_duel_outcome({"winner": 0}, 2))
        self.assertFalse(runner.valid_duel_outcome({"winner": 2}, 1))

    def test_progress_keeps_malformed_complete_lines_without_failing(self):
        stderr = b'ignored\nmatch_progress {"tick":12}\nmatch_progress {broken}\nmatch_progress {'
        self.assertEqual(runner.progress_log(stderr), [
            {"tick": 12}, {"invalid_progress": "match_progress {broken}"},
        ])


if __name__ == "__main__":
    unittest.main()
