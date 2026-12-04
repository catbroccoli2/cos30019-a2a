"""Tests for the data loader, windowing, road graph and research helpers (Mahesh's part).

    python -m unittest discover -s tests          (the team's single PASS/FAIL command)
    python -m pytest tests/test_data_graph.py -v  (also works)

Expected values were worked out by hand from the .xls file (the first data row is site 0970,
detector 249, 1 Oct, V00 = 86, V01 = 83) or from the formula, before running the code.
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root

from tbrgs.data import scats, windows          # noqa: E402
from tbrgs.graph import build_graph            # noqa: E402
from tbrgs.research import common              # noqa: E402

_cache = {}


def counts():
    if "counts" not in _cache:
        _cache["counts"] = scats.load_counts()
    return _cache["counts"]


def edges():
    if "edges" not in _cache:
        _cache["edges"] = build_graph.build_edges()
    return _cache["edges"]


def train_windows():
    if "train" not in _cache:
        _cache["train"] = windows.make_windows("train", lookback=12, horizons=(1, 4))
    return _cache["train"]


class TestLoader(unittest.TestCase):
    def test_long_table_size_and_columns(self):
        c = counts()
        self.assertEqual(len(c), 4192 * 96)          # 4,192 detector-days x 96 intervals
        self.assertEqual(list(c.columns), ["site", "approach", "location", "time", "count"])

    def test_time_is_interval_start(self):
        c = counts()
        r = c[(c.site == 970) & (c.approach == 249)].iloc[:2]
        self.assertEqual(r["time"].iloc[0], pd.Timestamp("2006-10-01 00:00"))
        self.assertEqual(r["count"].tolist(), [86, 83])

    def test_detector_key_is_site_and_approach(self):
        keys = counts()[["site", "approach"]].drop_duplicates()
        self.assertEqual(len(keys), 140)
        self.assertEqual(set(keys[keys.approach == -1].site), {2846, 4051, 4821})
        self.assertEqual(set(keys[keys.approach == 5485].site), {4321, 4335})

    def test_removed_days_are_missing_not_zero(self):
        f = scats.load_flows(2000, level="site")
        # site 2000's detectors have 29, 29, 28 and 28 days, missing on different days:
        # the site total is NaN on the 3 days where any detector is missing
        self.assertEqual(int(f[2000].isna().sum()), 3 * 96)
        self.assertTrue((f[2000].dropna() > 0).all())

    def test_site_flow_is_sum_of_detectors(self):
        det = scats.load_flows(3120)
        site = scats.load_flows(3120, level="site")
        t = pd.Timestamp("2006-10-10 08:00")
        self.assertEqual(site.loc[t, 3120], det.loc[t].sum())

    def test_per_hour_is_count_times_four(self):
        a = scats.load_flows(970, approach=249)
        b = scats.load_flows(970, approach=249, per_hour=True)
        self.assertTrue(np.allclose(b.to_numpy(), a.to_numpy() * 4, equal_nan=True))

    def test_site_4266_coordinate_repaired(self):
        app = scats.load_approaches()
        fixed = app[app.coord_fixed]
        self.assertEqual(fixed[["site", "location"]].values.tolist(), [[4266, "AUBURN_RD N of BURWOOD_RD"]])
        r = fixed.iloc[0]
        centre = app[(app.site == 4266) & ~app.coord_fixed][["lat", "lon"]].mean()
        self.assertLess(abs(r.lat - centre.lat), 0.001)
        self.assertLess(abs(r.lon - centre.lon), 0.001)
        self.assertGreater(r.lat, app[(app.site == 4266) & (app.direction == "S")].lat.iloc[0])

    def test_repair_reflects_opposite_detector(self):
        app = pd.DataFrame(dict(site=[1, 1, 1], approach=[1, 2, 3], road=["X", "X", "Y"],
                                direction=["N", "S", "E"], lat=[0.0, -37.81, -37.80], lon=[0.0, 145.0, 145.01]))
        out = scats.repair_coordinates(app)
        # centre of the good detectors = (-37.805, 145.005); reflect S (-37.81, 145.0) -> (-37.80, 145.01)
        self.assertAlmostEqual(out.loc[0, "lat"], -37.80)
        self.assertAlmostEqual(out.loc[0, "lon"], 145.01)

    def test_zero_runs_and_suspect_mask(self):
        self.assertEqual(scats.zero_runs(np.array([1, 0, 0, 3, 0, np.nan, 0])), [(1, 2), (4, 1), (6, 1)])
        g = np.full((1, 96), 50.0)
        g[0, 40:50] = 0          # 2.5 h of zeros at 10:00 on a busy detector -> suspect
        g[0, 0:10] = 0           # night zeros are left alone
        m = scats.suspect_zero_mask(g)
        self.assertTrue(m[0, 40:50].all())
        self.assertFalse(m[0, 0:10].any())

    def test_parse_location(self):
        self.assertEqual(scats.parse_location("HIGH_ST NE of CHARLES_ST"),
                         dict(road="HIGH_ST", direction="NE", cross_road="CHARLES_ST"))


class TestWindows(unittest.TestCase):
    def test_shapes_and_no_missing(self):
        tr = train_windows()
        self.assertEqual((tr.X.shape[1], tr.y.shape[1], tr.static.shape[1]), (12, 2, 9))
        self.assertFalse(np.isnan(tr.X).any() or np.isnan(tr.y).any())

    def test_split_has_no_leakage(self):
        tr = train_windows()
        te = windows.make_windows("test", scaler=tr.scaler)
        windows.check_no_leakage(tr, te)
        self.assertLessEqual(tr.meta.time_h4.max(), pd.Timestamp("2006-10-20 23:45"))
        self.assertGreaterEqual(te.meta.time_h1.min(), pd.Timestamp("2006-10-25 00:00"))

    def test_window_values_match_counts(self):
        ds = windows.make_windows("val", lookback=4, horizons=(1,), scale=False)
        grid, keys = scats.to_grid()
        r = ds.meta.iloc[100]
        row = keys.index((r.site, r.approach))
        last = scats.slot_of(r.last_time)[0]
        self.assertEqual(ds.X[100].tolist(), grid[row, last - 3:last + 1].tolist())
        self.assertEqual(ds.y[100, 0], grid[row, last + 1])

    def test_scaler_fitted_on_training_days_only(self):
        tr = train_windows()
        self.assertLessEqual(float(tr.X.max()), 1.0 + 1e-6)
        grid, _ = scats.to_grid()
        self.assertTrue(np.allclose(tr.scaler.max_, np.nanmax(grid[:, :20 * 96], axis=1)))


class TestGraph(unittest.TestCase):
    def test_connected_and_two_way(self):
        import networkx as nx
        e = edges()
        g = build_graph.to_networkx(e)
        self.assertEqual(g.number_of_nodes(), 40)
        self.assertTrue(nx.is_strongly_connected(g))
        pairs = set(zip(e.from_site, e.to_site))
        self.assertTrue(all((b, a) in pairs for a, b in pairs))

    def test_brief_example_route_exists(self):
        import networkx as nx
        self.assertTrue(nx.has_path(build_graph.to_networkx(edges()), 2000, 3002))

    def test_link_uses_detector_facing_the_other_site(self):
        # going south on Burke Rd from 4035 to 3120: cars arrive at 3120 from the north
        e = edges()
        r = e[(e.from_site == 4035) & (e.to_site == 3120)].iloc[0]
        app = scats.load_approaches().set_index(["site", "approach"])
        self.assertEqual(app.loc[(3120, r.to_approach), "location"], "BURKE_RD N of CANTERBURY_RD")
        self.assertEqual(app.loc[(4035, r.from_approach), "location"], "BURKE_RD S of BARKERS_RD")
        self.assertEqual(r.to_match, "road+side")

    def test_dead_ends(self):
        deg = edges().groupby("from_site").size()
        self.assertEqual(sorted(deg[deg == 1].index), [2820, 4812, 4821])

    def test_distance_is_great_circle(self):
        # 0.01 degree of latitude = 1.112 km
        self.assertAlmostEqual(build_graph.haversine_km(-37.80, 145.0, -37.81, 145.0), 1.112, places=3)


class TestTravelTime(unittest.TestCase):
    def test_speed_from_flow(self):
        for flow, speed in [(100, 60.0), (351, 60.0), (1000, 50.48), (1500, 32.0), (2500, 32.0)]:
            with self.subTest(flow=flow):
                self.assertAlmostEqual(float(common.speed_from_flow(flow)), speed, delta=0.01)

    def test_travel_minutes_one_km(self):
        # 1 km at 60 km/h = 1 min, + 0.5 min delay
        self.assertAlmostEqual(float(common.travel_minutes(1.0, 100)), 1.5)

    def test_average_approach_flow(self):
        # 2825 has one detector: its average equals that detector; 3120 has 4: average = sum / 4
        lf = common.LinkFlows(edges=edges())
        e = lf.edges
        i = int(np.flatnonzero((e.from_site == 3120).to_numpy())[0])
        self.assertTrue(np.allclose(lf.flow["A_average"][i] * lf.n_detectors[3120], lf.flow["A_site"][i]))
        j = int(np.flatnonzero((e.from_site == 2825).to_numpy())[0])
        self.assertTrue(np.allclose(lf.flow["A_average"][j], lf.flow["A_approach"][j]))


if __name__ == "__main__":
    unittest.main()
