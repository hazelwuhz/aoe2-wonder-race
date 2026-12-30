import contextlib
import io
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np

from audit_factorial_interactions import audit, load_records, main


def line(row):
    return json.dumps(row)


class FactorialAuditTest(unittest.TestCase):
    def test_detects_map_algorithm_interaction(self):
        rows = []
        for game_map, algo, civ in product((0, 1), repeat=3):
            for _ in range(2):
                rows.append({"map": str(game_map), "algo": str(algo), "civ": str(civ),
                             "wonder": 3600 + 600 * (game_map != algo)})
        result = audit(rows, "time")
        self.assertAlmostEqual(result["residual_percent"], 0.0, places=8)
        partial = result["interaction_partial_percent_of_total"]
        self.assertGreater(partial["map:algo"], 0)
        self.assertAlmostEqual(partial["map:civ"], 0.0, places=8)
        self.assertAlmostEqual(partial["algo:civ"], 0.0, places=8)

    def test_excludes_failures_and_conditions_finish_time(self):
        rows = []
        for game_map, algo, civ in product((0, 1), repeat=3):
            rows.append({"map": str(game_map), "algo": str(algo), "civ": str(civ),
                         "wonder": 3600 if game_map == algo else None})
            rows.append({"map": str(game_map), "algo": str(algo), "civ": str(civ),
                         "wonder": 3600 + 120 * game_map + 30 * algo})
        rows.append({"map": "0", "algo": "0", "civ": "0", "failed": True, "wonder": 100})
        self.assertEqual(audit(rows, "completion")["matches"], 16)
        self.assertEqual(audit(rows, "time")["matches"], 12)

    def test_reports_how_many_games_were_excluded_and_why(self):
        rows = [{"map": m, "algo": a, "civ": c, "wonder": 3600 + 60 * (m == "1")}
                for m, a, c in product("01", "01", "01")]
        rows[0]["wonder"] = None
        rows.append({"map": "1", "algo": "0", "civ": "0", "failed": True, "wonder": None})
        rows.append({"map": "1", "algo": "1", "civ": "0", "timeout": True, "wonder": None})
        completion = audit(rows, "completion")["excluded"]
        self.assertEqual(completion, {"failed_or_timed_out": 2, "failed_or_timed_out_by_map": {"1": 2}})
        time = audit(rows, "time")["excluded"]
        self.assertEqual(time["failed_or_timed_out"], 2)
        self.assertEqual(time["no_wonder"], 1)

    def test_matches_classic_anova_on_a_balanced_design(self):
        rng = np.random.default_rng(0)
        shape = (6, 5, 4)
        values = np.zeros(shape)
        rows = []
        for m, a, c in product(*map(range, shape)):
            values[m, a, c] = 3000 + 100 * m + 50 * a + 10 * c + 60 * ((m + a) % 3) + 30 * ((a * c) % 2) \
                + 80 * rng.standard_normal()
            rows.append({"map": f"m{m}", "algo": f"a{a}", "civ": f"c{c}", "wonder": values[m, a, c]})
        y = values / 60
        grand = y.mean()
        total = ((y - grand) ** 2).sum()

        def classic(dropped_axis):
            i, j = (axis for axis in range(3) if axis != dropped_axis)
            cell = y.mean(axis=dropped_axis)
            mi = y.mean(axis=tuple(axis for axis in range(3) if axis != i))
            mj = y.mean(axis=tuple(axis for axis in range(3) if axis != j))
            return 100 * shape[dropped_axis] * ((cell - mi[:, None] - mj[None, :] + grand) ** 2).sum() / total

        partial = audit(rows, "time")["interaction_partial_percent_of_total"]
        self.assertAlmostEqual(partial["map:algo"], classic(2), places=8)
        self.assertAlmostEqual(partial["map:civ"], classic(1), places=8)
        self.assertAlmostEqual(partial["algo:civ"], classic(0), places=8)

    def test_empty_cells_match_a_one_hot_reference(self):
        rng = np.random.default_rng(1)
        rows = [{"map": f"m{m}", "algo": f"a{a}", "civ": f"c{c}",
                 "wonder": 3000 + 90 * m * a + 40 * c + 50 * rng.standard_normal()}
                for m, a, c in product(range(5), range(4), range(3)) if rng.random() > 0.3]
        result = audit(rows, "time")
        y = np.array([r["wonder"] / 60 for r in rows])

        def residual(drop):
            columns = [np.ones(len(rows))]
            for key in ("map", "algo", "civ"):
                columns += [np.array([r[key] == v for r in rows], float) for v in sorted({r[key] for r in rows})]
            for a, b in (("map", "algo"), ("map", "civ"), ("algo", "civ")):
                if f"{a}:{b}" != drop:
                    columns += [np.array([r[a] == u and r[b] == v for r in rows], float)
                                for u, v in product(sorted({r[a] for r in rows}), sorted({r[b] for r in rows}))]
            matrix = np.column_stack(columns)
            res = y - matrix @ np.linalg.lstsq(matrix, y, rcond=None)[0]
            return res @ res

        total = ((y - y.mean()) ** 2).sum()
        full = residual(None)
        self.assertAlmostEqual(result["residual_percent"], 100 * full / total, places=8)
        for term in ("map:algo", "map:civ", "algo:civ"):
            self.assertAlmostEqual(result["interaction_partial_percent_of_total"][term],
                                   100 * (residual(term) - full) / total, places=8)


class LoadRecordsTest(unittest.TestCase):
    def rows(self, engine="abc"):
        return [{"map": m, "algo": a, "civ": c, "wonder": 3600, "match": {"engine_sha256": engine}}
                for m, a, c in product("01", "01", "01")]

    def test_keeps_last_row_per_cell_like_the_runner(self):
        rows = self.rows()
        redo = dict(rows[0], wonder=4200)
        kept, info = load_records([line(r) for r in rows] + [line(redo), ""])
        self.assertEqual(len(kept), 8)
        self.assertEqual(info["lines_read"], 9)
        self.assertEqual(info["duplicate_rows_replaced"], 1)
        self.assertEqual([r["wonder"] for r in kept if r["map"] == "0" and r["algo"] == "0"
                          and r["civ"] == "0"], [4200])

    def test_mixed_engine_builds_stop_the_audit(self):
        rows = self.rows()
        rows[3]["match"]["engine_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "more than one engine build"):
            load_records([line(r) for r in rows])
        del rows[3]["match"]
        with self.assertRaisesRegex(ValueError, "more than one engine build"):
            load_records([line(r) for r in rows])

    def test_replaced_rows_from_an_old_build_are_ignored(self):
        old = [dict(r, match={"engine_sha256": "old"}) for r in self.rows()]
        kept, info = load_records([line(r) for r in old + self.rows()])
        self.assertEqual(info["engine_sha256"], "abc")
        self.assertEqual(len(kept), 8)

    def test_unknown_excluded_map_is_an_error(self):
        lines = [line(r) for r in self.rows()]
        with self.assertRaisesRegex(ValueError, "not in the data: ctr_monsoon"):
            load_records(lines, ["ctr_monsoon"])
        kept, info = load_records(lines, ["1"])
        self.assertEqual({r["map"] for r in kept}, {"0"})
        self.assertEqual(info["rows_in_excluded_maps"], 4)

    def test_command_line_report(self):
        rows = [{"map": m, "algo": a, "civ": c, "match": {"engine_sha256": "abc"},
                 "wonder": 3600 + 300 * (m == a) + 60 * (c == "1") if (m, a, c) != ("1", "1", "1") else None}
                for m, a, c in product("012", "01", "01")]
        rows.append(dict(rows[0]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "games.jsonl"
            path.write_text("\n".join(line(r) for r in rows) + "\n")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                report = main([str(path), "--exclude-map", "2"])
        self.assertEqual(json.loads(out.getvalue()), report)
        self.assertEqual(report["duplicate_rows_replaced"], 1)
        self.assertEqual(report["rows_in_excluded_maps"], 4)
        self.assertEqual([a["matches"] for a in report["analyses"]], [8, 7])
        self.assertEqual(report["analyses"][1]["excluded"]["no_wonder"], 1)


if __name__ == "__main__":
    unittest.main()
