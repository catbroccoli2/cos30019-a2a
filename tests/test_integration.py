"""End-to-end and road-graph tests for TBRGS (Omar).

Expected values were worked out by hand. The trained-model tests are skipped
where the model files or their libraries are not installed. They run the command
line in a separate process so real modules never mix with the fakes that other
tests load.
"""

import importlib.util
import subprocess
import sys
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from route_finder.heuristics import underestimated_edges  # noqa: E402
from tbrgs.config import Config  # noqa: E402
from tbrgs.prediction import ConstantPredictor  # noqa: E402
from tbrgs.routing.network import load_network  # noqa: E402
from tbrgs.service import RouteService  # noqa: E402

DATA = ROOT / "tbrgs" / "data"
MORNING = datetime(2006, 10, 24, 8, 0)


def real_network():
    """The road graph the system ships with."""
    return load_network(DATA / "sites.csv", DATA / "edges.csv")


def best_routes(origin, destination, cars_per_15_min):
    """Routes on the real graph when every approach carries the same count."""
    service = RouteService(real_network(),
                           {"baseline": ConstantPredictor(cars_per_15_min)}, Config())
    return service.find_routes(origin, destination, MORNING, "baseline").routes.routes


class RoadGraphTests(unittest.TestCase):
    """The real road graph is well formed."""
    def test_size_of_the_graph(self):
        network = real_network()
        self.assertEqual((len(network.sites), len(network.links)), (40, 114))

    def test_every_site_can_reach_every_other(self):
        network = real_network()
        for start in network.sites:
            seen, waiting = {start}, [start]
            while waiting:
                here = waiting.pop()
                for link in network.links:
                    if link.source == here and link.target not in seen:
                        seen.add(link.target)
                        waiting.append(link.target)
            self.assertEqual(len(seen), 40, f"from site {start}")

    def test_all_coordinates_are_in_boroondara(self):
        # The raw data puts site 4266 near latitude -28; this guards the fix.
        for site in real_network().sites.values():
            with self.subTest(site=site.site_id):
                self.assertTrue(-37.90 < site.lat < -37.75)
                self.assertTrue(145.00 < site.lon < 145.11)

    def test_no_link_is_shorter_than_a_straight_line(self):
        # This keeps the straight-line heuristic admissible.
        problem = real_network().build_problem(2000, 3002, lambda _site: 0.0)
        self.assertEqual(underestimated_edges(problem.graph), [])


class EndToEndTests(unittest.TestCase):
    """Whole-route behaviour on the real road graph."""
    def test_routes_use_real_links_and_never_loop(self):
        links = {(link.source, link.target) for link in real_network().links}
        for origin, destination in ((2000, 3002), (970, 2827), (4812, 2200), (2820, 4821)):
            with self.subTest(origin=origin, destination=destination):
                routes = best_routes(origin, destination, 100)
                self.assertEqual(len(routes), 5)
                for route in routes:
                    self.assertEqual((route.path[0], route.path[-1]), (origin, destination))
                    self.assertEqual(len(route.path), len(set(route.path)))
                    self.assertTrue(set(zip(route.path, route.path[1:])) <= links)

    def test_heavier_traffic_never_makes_the_trip_faster(self):
        # 0 and 50 cars per 15 min are free flow; 375 is capacity (1,500 veh/h).
        times = [best_routes(2000, 3002, cars)[0].cost for cars in (0, 50, 100, 200, 375, 500)]
        self.assertEqual(times, sorted(times))
        self.assertAlmostEqual(times[0], times[1])
        self.assertAlmostEqual(times[-2], times[-1])    # capped at capacity


def have(*modules):
    """True if every named library is installed."""
    return all(importlib.util.find_spec(name) for name in modules)


class TrainedModelTests(unittest.TestCase):
    """Each trained model finds routes end to end (skipped if its files are missing)."""
    def run_model(self, model):
        return subprocess.run(
            [sys.executable, "-m", "tbrgs", "2000", "3002", "--model", model,
             "--time", "2006-10-24 08:00"], cwd=ROOT, capture_output=True, text=True)

    def check(self, model):
        result = self.run_model(model)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.splitlines()), 6)    # heading and 5 routes

    @unittest.skipUnless(have("torch") and list((ROOT / "models").glob("lstm_seed*.pt")),
                         "PyTorch or the LSTM files are not installed")
    def test_lstm_end_to_end(self):
        self.check("lstm")

    @unittest.skipUnless(have("torch") and list((ROOT / "models").glob("gru_seed*.pt")),
                         "PyTorch or the GRU files are not installed")
    def test_gru_end_to_end(self):
        self.check("gru")

    @unittest.skipUnless(have("sklearn", "joblib")
                         and (ROOT / "evaluation" / "outputs" / "gbt_model.joblib").exists(),
                         "scikit-learn or gbt_model.joblib is not installed")
    def test_tree_model_end_to_end(self):
        self.check("third")


if __name__ == "__main__":
    unittest.main()
