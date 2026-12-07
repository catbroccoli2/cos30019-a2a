"""Tests for the TBRGS window (Omar). Expected values were worked out by hand.

The input checks and route calls need no screen. The two start-up tests open a
real window and are skipped where Tkinter or a display is missing.
"""

import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tbrgs.config import Config  # noqa: E402
from tbrgs.gui.planner import (Planner, Request, date_choices, parse_departure,  # noqa: E402
                               parse_site, time_choices)

EXAMPLE = Request(origin=2000, destination=3002, departure=datetime(2006, 10, 24, 8, 0),
                  model="baseline", flow_mode="per_approach", k=5, baseline_flow=100)


def planner_without_models(test):
    """A planner on the real road graph that cannot see any trained model."""
    folder = tempfile.TemporaryDirectory()
    test.addCleanup(folder.cleanup)
    return Planner(config=Config(), models_dir=folder.name, evaluation_dir=folder.name)


class InputTests(unittest.TestCase):
    """Input checks for the window's form."""
    def test_first_and_last_departure_are_accepted(self):
        self.assertEqual(parse_departure("2006-10-01", "03:00"), datetime(2006, 10, 1, 3, 0))
        self.assertEqual(parse_departure("2006-10-31", "22:45"), datetime(2006, 10, 31, 22, 45))

    def test_departures_outside_the_range_are_rejected(self):
        for date, time in (("2006-10-01", "02:45"), ("2006-10-31", "23:00"),
                           ("2006-09-30", "12:00"), ("2006-11-01", "12:00")):
            with self.subTest(date=date, time=time), self.assertRaises(ValueError):
                parse_departure(date, time)

    def test_badly_written_departures_are_rejected(self):
        for date, time in (("24/10/2006", "08:00"), ("2006-10-24", "8am"),
                           ("2006-10-24", "08:07")):
            with self.subTest(date=date, time=time), self.assertRaises(ValueError):
                parse_departure(date, time)

    def test_drop_down_choices(self):
        self.assertEqual((len(date_choices()), len(time_choices())), (31, 96))
        self.assertEqual(time_choices()[-1], "23:45")

    def test_site_number_is_read_from_a_label(self):
        self.assertEqual(parse_site("2000 - BURWOOD HWY/WARRIGAL"), 2000)
        with self.assertRaises(ValueError):
            parse_site("Burwood")


class PlannerTests(unittest.TestCase):
    """The planner logic behind the window."""
    def test_lists_all_forty_sites(self):
        labels = planner_without_models(self).site_labels()
        self.assertEqual(len(labels), 40)
        self.assertEqual(labels[0], "970 - WARRIGAL/HIGH ST RD")

    def test_example_trip_has_five_routes(self):
        # 100 cars per 15 min = 400 veh/h, so the speed is
        # (93.75 + sqrt(93.75^2 - 4 * 1.46484375 * 400)) / (2 * 1.46484375) = 59.403 km/h.
        # Best route: 9.1879 km at that speed = 9.280 min, plus 6 links * 0.5 min.
        planner = planner_without_models(self)
        rows = planner.rows(planner.find(EXAMPLE))
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0].path, [2000, 4043, 4040, 4266, 4264, 4263, 3002])
        self.assertAlmostEqual(rows[0].km, 9.1879, places=4)
        self.assertAlmostEqual(rows[0].minutes, 12.280, places=2)

    def test_number_of_routes_follows_the_form(self):
        planner = planner_without_models(self)
        self.assertEqual(len(planner.find(replace(EXAMPLE, k=2)).routes.routes), 2)
        for bad in (0, 6):
            with self.subTest(k=bad), self.assertRaises(ValueError):
                planner.find(replace(EXAMPLE, k=bad))

    def test_same_origin_and_destination_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "same site"):
            planner_without_models(self).find(replace(EXAMPLE, destination=2000))

    def test_missing_model_gives_a_readable_message(self):
        planner = planner_without_models(self)
        self.assertEqual(planner.model_names(), ["baseline"])
        with self.assertRaisesRegex(ValueError, "not installed"):
            planner.find(replace(EXAMPLE, model="lstm"))


class WindowTests(unittest.TestCase):
    """The window itself (needs a screen)."""
    def open_window(self):
        try:
            import tkinter as tk
            from tbrgs.gui.app import RouteApp
            window = tk.Tk()
        except Exception as exc:    # no Tkinter, or no display to draw on
            self.skipTest(f"cannot open a window here: {exc}")
        self.addCleanup(window.destroy)
        window.withdraw()
        return RouteApp(window, planner_without_models(self))

    def test_window_starts_and_lists_routes(self):
        app = self.open_window()
        self.assertEqual(app.model.get(), "baseline")
        app.find_routes()
        self.assertEqual(len(app.table.get_children()), 5)

    def test_window_shows_input_errors(self):
        app = self.open_window()
        app.time.set("00:00")
        app.date.set("2006-10-01")
        app.find_routes()
        self.assertEqual(len(app.table.get_children()), 0)
        self.assertIn("departure must be", app.status.cget("text"))


if __name__ == "__main__":
    unittest.main()
