"""Tests for assembling a period scored with priority 1 only (assemble_period.py, check_panel.py).
On a small made-up run (fake_run.py). No Earth Engine, no TensorFlow.

    python -m unittest discover -s panel_pipeline/checks/tests -v

With --rings 1 the fake run's tile columns ti 0 and 1 are priority 1 (subregion 2 only),
columns 2 (the border, in both subregions) and 3 (subregion 3) are priority 2.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PIPELINE / "lib"))
sys.path.insert(0, str(PIPELINE / "checks"))
import priority as prio  # noqa: E402
from check_panel import check_panel  # noqa: E402
from fake_run import VOTES, chip_ids, make_run, scores, status, tiles  # noqa: E402
from test_priority import fake_history, run  # noqa: E402

MONTH = "2025-05"


def assemble(root: Path, *extra: str) -> subprocess.CompletedProcess:
    return run("assemble_period.py", "--run", str(root), "--frequency", "monthly",
               "--from", MONTH, "--to", MONTH, *extra)


def priority_pass(root: Path, p1_saved: int | None = None, failed: str | None = None,
                  p2_saved: int = 0, tag: str | None = None) -> None:
    """MONTH as detect.py --priority 1 leaves it: each subregion's priority-1 tiles saved
    (the first `p1_saved` only, if given), `failed` one tile key listed as failed, and
    the first `p2_saved` priority-2 tiles of subregion 3 saved too (a partial second pass)."""
    plist = prio.load(root)
    tag = tag or plist.tag
    for sub, g in tiles().groupby("subregion"):
        keys = list(g["tile_key"])
        where = list(zip(g["ti"], g["tj"], g["tile_key"]))
        p1 = [w for w in where if plist.priority(prio.number_of_key(w[2])) == 1]
        p2 = [w for w in where if plist.priority(prio.number_of_key(w[2])) == 2]
        saved = p1[:p1_saved] if p1_saved is not None else p1
        saved = [w for w in saved if w[2] != failed] + (p2[:p2_saved] if sub == 3 else [])
        folder = root / "detect" / "monthly" / f"period={MONTH}" / f"subregion={sub}"
        folder.mkdir(parents=True, exist_ok=True)
        if saved:
            s = pd.concat([scores(chip_ids(a, b), seed=500 + a * 10 + b, n_months=1) for a, b, _ in saved],
                          ignore_index=True)
            s.to_parquet(folder / "part_00000.parquet", index=False)
        st = status("monthly", MONTH, sub, keys, len(saved), 529 * len(saved), None, "fake")
        st["tiles_failed"] = {failed: "boom"} if failed in keys else {}
        st["tiles_not_tried"] = len(keys) - len(saved) - len(st["tiles_failed"])
        saved_keys = {w[2] for w in saved}
        st["priority"] = {"list": tag, "rings": 1}
        for p, ws in (("1", p1), ("2", p2)):
            st["priority"][p] = {"planned": len(ws), "saved": sum(w[2] in saved_keys for w in ws),
                                 "failed": sum(w[2] == failed for w in ws)}
        (folder / "_status.json").write_text(json.dumps(st))


class TestAssemblePriority(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = make_run(Path(self.tmp.name) / "fake_run", panel=False, comparison=False)
        fake_history(self.root)
        r = run("priority.py", "--run", str(self.root), "--rings", "1")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)

    def tearDown(self):
        self.tmp.cleanup()

    def layer(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.root / "panel" / "monthly" / name / f"period={MONTH}" / "data.parquet")

    def test_priority_1_done_gives_every_chip_a_row(self):
        priority_pass(self.root)
        r = assemble(self.root)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn("priority-2 chips not yet", r.stdout)
        s, p = self.layer("scores"), self.layer("postprocess")
        self.assertEqual(len(s), 12 * 529)
        ti = (s["chip_id"] // 1000 // 10_000) % 1000 - 500
        self.assertTrue((s["priority"] == np.where(ti <= 1, 1, 2)).all())
        p2 = s["priority"] == 2
        self.assertTrue(s.loc[~p2, "scored"].all() and not s.loc[p2, "scored"].any())
        self.assertTrue(s.loc[p2, ["confidence", *VOTES, "n_clear", "empty_share"]].isna().all().all())
        for flag in ("det_raw", "det_andes", "det_loose", "det_stringent"):
            self.assertFalse(p[flag].isna().any(), flag)          # never missing: assumed no mine
            self.assertFalse(p.loc[p2.to_numpy(), flag].any(), flag)
        self.assertTrue((p["det_raw"].to_numpy() == (s["confidence"] > 0.4).to_numpy()).all())
        rec = json.loads((self.root / "panel" / "monthly" / "postprocess" / f"period={MONTH}"
                          / "_record.json").read_text())
        self.assertEqual(rec["counts"]["priority2_assumed_no_mine"], int(p2.sum()))
        self.assertEqual(rec["priority_list"]["list"], prio.load(self.root).tag)
        report = check_panel(self.root)
        mine = report[report["period"] == MONTH]
        self.assertTrue(mine["ok"].all(), mine.to_string())

    def test_partly_scored_priority_2_is_used(self):
        priority_pass(self.root, p2_saved=2)
        r = assemble(self.root)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        s = self.layer("scores")
        self.assertEqual(int((s["scored"] & (s["priority"] == 2)).sum()), 2 * 529)
        report = check_panel(self.root)
        self.assertTrue(report[report["period"] == MONTH]["ok"].all())

    def test_priority_1_not_finished_is_refused(self):
        priority_pass(self.root, p1_saved=4)
        r = assemble(self.root)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("4 of 6 priority-1 tiles saved", r.stderr + r.stdout)

    def test_a_failed_tile_is_refused(self):
        failed = tiles().query("ti == 0")["tile_key"].iloc[0]
        priority_pass(self.root, failed=failed)
        r = assemble(self.root)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("failed", r.stderr + r.stdout)
        self.assertFalse((self.root / "panel" / "monthly" / "scores" / f"period={MONTH}" / "data.parquet").exists())

    def test_another_list_is_refused(self):
        priority_pass(self.root, tag="0123456789ab")
        r = assemble(self.root)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("priority list", r.stderr + r.stdout)

    def test_without_a_list_priority_2_tiles_hold_the_period_back(self):
        priority_pass(self.root)
        shutil.rmtree(prio.folder(self.root))
        r = assemble(self.root)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("tiles saved", r.stderr + r.stdout)

    def test_complete_periods_are_all_priority_1_or_scored(self):
        r = run("assemble_period.py", "--run", str(self.root), "--frequency", "monthly",
                "--from", "2025-01", "--to", "2025-01")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        s = pd.read_parquet(self.root / "panel" / "monthly" / "scores" / "period=2025-01" / "data.parquet")
        self.assertTrue(s["scored"].all())
        self.assertEqual(set(s["priority"]), {1, 2})


class TestTablesCountPriority2(unittest.TestCase):
    """The analysis tables take an unscored priority-2 chip as 'not detected', a failed one as no data."""

    def test_detection_matrix(self):
        from analysis_tables import detection_matrix
        hits = pd.DataFrame({"chip_id": [1, 1, 1], "period": ["2025-01", "2025-02", "2025-03"],
                             "scored": [True, False, False], "priority": [2, 2, 1],
                             "det_loose": [True, False, False]})
        m = detection_matrix(hits, "det_loose")
        self.assertEqual(m.loc[1, "2025-01"], 1.0)
        self.assertEqual(m.loc[1, "2025-02"], 0.0)              # priority 2, not scored: no mine
        self.assertTrue(np.isnan(m.loc[1, "2025-03"]))          # failed tile: no data

    def test_rates_count_priority_2_chips(self):
        from analysis_tables import to_cells
        t = pd.DataFrame({"tile": [10, 11], "chips": [529, 529], "scored": [529, 0], "priority2": [0, 529],
                          "raw": [10, 0], "loose": [5, 0], "stringent": [2, 0], "andes": [0, 0], "near_raw": [0, 0],
                          "confidence_max": [0.9, np.nan],
                          **{m: [0.5, np.nan] for m in ["n_clear_mean", "share_n_clear_0", "share_n_clear_under_1",
                                                         "empty_share_mean", "share_empty_over_half", "cs_mean_mean",
                                                         "thin_share_mean", "confidence_mean", "vote_sd_mean"]}})
        tiles_ = pd.DataFrame({"tile": [10, 11], "lon": [-60.0, -60.0], "lat": [-3.0, -3.0], "cell_lon": [-60.0, -60.0],
                               "cell_lat": [-3.0, -3.0], "subregion": [2, 2], "country": ["BR", "BR"]})
        cell = to_cells(t, tiles_).iloc[0]
        self.assertAlmostEqual(cell["raw_per_1000"], 1000 * 10 / 1058)   # over both tiles
        self.assertAlmostEqual(cell["n_clear_mean"], 0.5)               # over scored chips only


if __name__ == "__main__":
    unittest.main()
