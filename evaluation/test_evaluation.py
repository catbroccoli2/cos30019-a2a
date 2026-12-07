"""Model-evaluation tests. Expected values are worked out by hand.

Run:  py -m unittest -v test_evaluation
They use small made-up data, so the VicRoads file is not needed.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from eval_data import (DAYS, FIRST_DAY, LAG_COLUMNS, SLOTS_PER_DAY, days_mask,
                       make_rows, scoring_rows)
from eval_models import GradientBoostedTrees
from evaluate import ROW_KEY, metrics, read_extra


def fake_counts():
    """Two detectors; each count equals its position in the month (plus an offset)."""
    times = pd.date_range(FIRST_DAY, periods=DAYS * SLOTS_PER_DAY, freq="15min")
    base = np.arange(len(times), dtype=float)
    table = pd.DataFrame({(970, 1): base, (2000, 2): base + 10000}, index=times)
    table.columns.names = ["site", "approach"]
    return table


class MetricTests(unittest.TestCase):
    """Metric functions give the hand-worked values."""
    def test_known_values(self):
        result = metrics([10, 20], [12, 17])
        self.assertAlmostEqual(result["MAE"], 2.5)
        self.assertAlmostEqual(result["RMSE"], 6.5 ** 0.5)
        self.assertAlmostEqual(result["WAPE"], 100 * 5 / 30)
        self.assertAlmostEqual(result["R2"], 0.74)

    def test_perfect_prediction(self):
        result = metrics([0, 5, 9], [0, 5, 9])
        self.assertEqual((result["MAE"], result["RMSE"], result["WAPE"]), (0, 0, 0))
        self.assertEqual(result["R2"], 1)

    def test_wape_copes_with_a_zero_count(self):
        self.assertAlmostEqual(metrics([0, 10], [5, 10])["WAPE"], 50.0)


class SplitAndLeakageTests(unittest.TestCase):
    """The data splits, training targets and model inputs hold nothing from later days."""
    def setUp(self):
        self.counts = fake_counts()

    def test_splits_do_not_overlap_and_cover_october(self):
        total = sum(days_mask(self.counts.index, name).astype(int)
                    for name in ("train", "val", "test"))
        self.assertTrue((total == 1).all())

    def test_training_targets_stay_in_training_days(self):
        rows = make_rows(self.counts, 4, "train")
        self.assertLessEqual(rows["time"].max(), pd.Timestamp("2006-10-20 23:45"))

    def test_lags_end_one_horizon_before_the_target(self):
        for horizon in (1, 4):
            rows = make_rows(self.counts, horizon, "val")
            # counts rise by 1 per interval, so the gap equals the time gap
            self.assertTrue((rows["actual"] - rows["lag0"] == horizon).all())
            self.assertTrue((rows["lag0"] - rows[LAG_COLUMNS[-1]] == 11).all())

    def test_future_counts_cannot_change_inputs(self):
        changed = self.counts.copy()
        cut = pd.Timestamp("2006-10-22 08:00")
        changed.loc[cut:] = -999.0
        before = make_rows(self.counts, 1, "val")
        after = make_rows(changed, 1, "val")
        pick = lambda rows: rows[rows["time"] == cut][LAG_COLUMNS].to_numpy()
        np.testing.assert_array_equal(pick(before), pick(after))

    def test_same_time_yesterday(self):
        rows = make_rows(self.counts, 1, "val")
        self.assertTrue((rows["actual"] - rows["yesterday"] == SLOTS_PER_DAY).all())

    def test_weekday_average_uses_training_days_only(self):
        changed = self.counts.copy()
        changed.loc["2006-10-21":] = 123456.0
        before = make_rows(self.counts, 1, "val")["average"].to_numpy()
        after = make_rows(changed, 1, "val")["average"].to_numpy()
        np.testing.assert_array_equal(before, after)

    def test_missing_day_is_never_filled_in(self):
        counts = self.counts.copy()
        counts.loc["2006-10-23", (970, 1)] = np.nan
        rows = scoring_rows(counts, 1, "val")
        days = set(rows[rows["site"] == 970]["time"].dt.day)
        # 23rd has no target; the 24th has no "yesterday" to compare with
        self.assertEqual(days, {21, 22})


class ModelInterfaceTests(unittest.TestCase):
    """The model interface lists the approaches (detectors) of a site."""
    def test_lists_the_approaches_of_a_site(self):
        model = GradientBoostedTrees()
        model.counts = fake_counts()    # no training needed for this
        self.assertEqual(model.approaches(970), [1])
        self.assertEqual(model.approaches("2000"), [2])
        with self.assertRaises(ValueError):
            model.approaches(9999)


class OtherPredictionsTests(unittest.TestCase):
    """Prediction files from other models are checked for missing rows."""
    def setUp(self):
        self.truth = scoring_rows(fake_counts(), 1, "val").assign(horizon=1)
        self.truth = self.truth[ROW_KEY + ["actual"]].head(5)

    def load(self, frame):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "extra.csv"
            frame.to_csv(path, index=False)
            return read_extra(path, self.truth)

    def test_complete_file_is_accepted(self):
        frame = self.truth.assign(model="LSTM", seed=1, prediction=1.0)
        self.assertEqual(len(self.load(frame.drop(columns="actual"))), 5)

    def test_missing_row_is_rejected(self):
        frame = self.truth.assign(model="LSTM", seed=1, prediction=1.0).iloc[1:]
        with self.assertRaises(ValueError):
            self.load(frame.drop(columns="actual"))


if __name__ == "__main__":
    unittest.main()
