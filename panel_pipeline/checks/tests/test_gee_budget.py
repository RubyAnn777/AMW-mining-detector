"""The Earth Engine budget (checks/gee_budget.py) on a made-up run with a priority list.

    python -m unittest panel_pipeline/checks/tests/test_gee_budget.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "lib"))
from fake_run import make_run  # noqa: E402
from test_priority import fake_history, run  # noqa: E402
import gee_budget as gb  # noqa: E402


class TestBudget(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = make_run(Path(self.tmp.name) / "fake_run", panel=False, comparison=False)
        fake_history(self.root)
        r = run("priority.py", "--run", str(self.root), "--rings", "1")
        self.assertEqual(r.returncode, 0, r.stderr)
        gb.EARLIER_READINGS = []                 # this run's own readings only

    def tearDown(self):
        self.tmp.cleanup()

    def test_costs_come_from_the_windows(self):
        now = gb.tiles_saved_now(self.root)
        rows = [{"utc": "2026-12-01T00:00", "eecu_s": 0, **now, "note": "a"},
                {"utc": "2026-12-02T00:00", "eecu_s": 900, **{**now, "quarterly_1": now["quarterly_1"] + 10}, "note": "q"},
                {"utc": "2026-12-03T00:00", "eecu_s": 900 + 90 * 40,
                 **{**now, "quarterly_1": now["quarterly_1"] + 10, "monthly_1": now["monthly_1"] + 90}, "note": "m"}]
        (self.root / "logs").mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(self.root / gb.READINGS_FILE, index=False)
        e = gb.estimate(self.root, gb.Settings(spike=0.1, years=[2024]))
        self.assertAlmostEqual(e["cost"]["quarterly"], 90.0)
        self.assertAlmostEqual(e["cost"]["monthly"], 40.0)
        b = e["cost"]["b"]
        self.assertAlmostEqual(e["cost"]["yearly"], 90.0 * 4 ** b, places=6)
        # tiles left = planned - saved, per frequency and priority; yearly = every tile once
        left = e["left"].set_index(["frequency", "priority"])["left"]
        planned = gb.tiles_left(self.root, gb.Settings(years=[2024]))
        self.assertEqual(int(left.sum()), int(planned["left"].sum()))
        self.assertEqual(int(left.loc[("yearly", 1)] + left.loc[("yearly", 2)]), 15)   # 12 tiles, 3 on the border
        lines = e["lines"]
        self.assertAlmostEqual(lines["with_spike_h"].sum(), lines["eecu_h"].sum() * 1.1)
        self.assertIn("TOTAL", gb.report(e))
        # the accounts: lines add up to their subtotals, subtotals to the totals
        acc = gb.accounts(e).set_index("line")["eecu_h"]
        for f in gb.FREQUENCIES:
            self.assertAlmostEqual(acc[f"Subtotal {f}"], acc[f"{f.capitalize()}, priority 1"] + acc[f"{f.capitalize()}, priority 2"])
        p = [acc[k] for k in acc.index if k.startswith("Total priority")]
        self.assertAlmostEqual(acc["TOTAL SCORING (A)"], sum(p))
        self.assertAlmostEqual(acc["TOTAL SCORING (A)"], sum(acc[f"Subtotal {f}"] for f in gb.FREQUENCIES))
        self.assertAlmostEqual(acc["GRAND TOTAL (A + B)"], lines["eecu_h"].sum())
        self.assertAlmostEqual(acc["GRAND TOTAL (A + B)"], acc["TOTAL SCORING (A)"] + acc["TOTAL SAM2 (B)"])
        text = gb.summary(e)
        self.assertLess(text.index("ASSUMPTIONS"), text.index("GRAND TOTAL"))

    def test_sam2_counts_detected_tiles_and_fills_the_rest(self):
        a = self.root / "analysis"
        for tag, raw, andes, p2 in (("2025-01", [1, 0, 0, 2], [0, 1, 0, 0], 0),      # whole basin: 2 tiles
                                    ("2025-02", [1, 0, 0, 0], [0, 0, 0, 0], 529)):  # priority 1 only: 1 / 0.5
            d = a / "monthly" / f"period={tag}"
            d.mkdir(parents=True)
            pd.DataFrame({"tile": [1, 2, 3, 4], "priority2": [p2, 0, 0, 0], "raw": raw, "andes": andes,
                          "loose": raw, "stringent": raw}).to_parquet(d / "tiles.parquet")
        (a / "static").mkdir()
        pd.DataFrame({"chip_id": [1001, 1002, 2001], "frequency": "yearly", "year": 2024}
                     ).to_parquet(a / "static" / "amw.parquet")
        s = gb.Settings(years=[2024], sam2_share_in_priority_1=0.5)
        per, summary = gb.sam2_tiles(self.root, s)
        m = per[per["frequency"] == "monthly"].set_index("period")["tiles"]
        self.assertEqual(m["2025-01"], 3)                    # raw or andes: tiles 1, 2, 4
        self.assertEqual(m["2025-02"], 2)                    # 1 tile / 0.5
        self.assertEqual(m["2025-03"], 2.5)                  # not built: the average
        y = per[per["frequency"] == "yearly"]["tiles"].iloc[0]
        self.assertEqual(y, 2)                               # AMW 2024: tiles 1 and 2

    def test_a_reading_stores_the_tiles_saved_now(self):
        row = gb.add_reading(self.root, 123.0, "test")
        df = gb.readings(self.root)
        self.assertEqual(len(df), 1)
        self.assertEqual(df["eecu_s"].iloc[0], 123.0)
        self.assertEqual(df["monthly_1"].iloc[0], row["monthly_1"])

    def test_the_notebook_runs_top_to_bottom(self):
        import importlib.util
        nb = HERE.parents[2] / "notebooks" / "earth_engine_budget.py"
        spec = importlib.util.spec_from_file_location("earth_engine_budget", nb)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        old = sys.argv
        try:
            sys.argv = [str(nb), "--run", str(self.root)]
            _, defs = m.app.run()
        finally:
            sys.argv = old
        self.assertIn("est", defs)
        self.assertGreater(defs["est"]["total"]["eecu_h"], 0)


if __name__ == "__main__":
    unittest.main()
