"""Unit tests for the TBRGS routing side (Ahmed): travel time, config, top-k
routes on the 2A engine, road network, service and command line.

Expected values were worked out by hand before the code was run.
Run from the repository root:
    python -m unittest discover -s tests -v
"""

import itertools
import random
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from route_finder.heuristics import straight_line_heuristic, underestimated_edges  # noqa: E402
from route_finder.parser import parse_problem_text  # noqa: E402
from tbrgs.config import Config, ConfigError, load_config  # noqa: E402
from tbrgs.prediction import ConstantPredictor, RnnPredictor  # noqa: E402
from tbrgs.routing.network import NetworkError, load_network  # noqa: E402
from tbrgs.routing.topk import SearchLimitError, top_k_routes  # noqa: E402
from tbrgs.service import RouteService  # noqa: E402
from tbrgs.travel.time_model import (CAPACITY_SPEED, flow_at_speed, link_flow,  # noqa: E402
                                     link_travel_minutes, speed_from_flow)

NOON = datetime(2006, 10, 10, 12, 0)


def zero(_state):
    """Heuristic that is always safe."""
    return 0.0


def problem_from_edges(edges, origin, destination, positions=None):
    """Build a 2A Problem from (a, b, cost) triples. Nodes sit on a line unless
    `positions` ({id: (x, y)}) is given."""
    ids = sorted({origin, destination} | {n for a, b, _ in edges for n in (a, b)})
    positions = positions or {i: (i, 0) for i in ids}
    lines = ["Nodes:"] + [f"{i}: ({positions[i][0]},{positions[i][1]})" for i in ids]
    lines += ["Edges:"] + [f"({a},{b}): {c}" for a, b, c in edges]
    lines += ["Origin:", str(origin), "Destinations:", str(destination)]
    return parse_problem_text("\n".join(lines))


class TravelTimeTests(unittest.TestCase):
    """Speed and link travel-time formulas."""
    def test_speed_is_limit_up_to_threshold(self):
        # 60 km/h sits on the parabola at 1.46484375 * -3600 + 93.75 * 60 = 351.5625
        self.assertAlmostEqual(flow_at_speed(60), 351.5625)
        for flow in (0, 100, 351.5625):
            self.assertEqual(speed_from_flow(flow), 60)

    def test_speed_below_capacity(self):
        # s = (93.75 + sqrt(93.75^2 - 4*1.46484375*1000)) / (2*1.46484375) = 50.4752
        self.assertAlmostEqual(speed_from_flow(1000), 50.4752, places=3)

    def test_speed_at_and_above_capacity(self):
        self.assertAlmostEqual(CAPACITY_SPEED, 32.0)
        self.assertAlmostEqual(speed_from_flow(1500), 32.0, places=6)
        self.assertAlmostEqual(speed_from_flow(2500), 32.0, places=6)

    def test_speed_never_increases_with_flow(self):
        speeds = [speed_from_flow(f) for f in range(0, 1600, 50)]
        self.assertEqual(speeds, sorted(speeds, reverse=True))

    def test_negative_flow_rejected(self):
        with self.assertRaises(ValueError):
            speed_from_flow(-1)

    def test_link_minutes(self):
        # 1 km at 60 km/h = 1 min, plus 0.5 min delay
        self.assertAlmostEqual(link_travel_minutes(1, 100), 1.5)
        # 1 km at 32 km/h = 1.875 min, plus 0.5 min delay
        self.assertAlmostEqual(link_travel_minutes(1, 1500), 2.375)
        self.assertAlmostEqual(link_travel_minutes(2, 0, delay_seconds=0), 2.0)
        self.assertAlmostEqual(link_travel_minutes(0, 0, delay_seconds=60), 1.0)

    def test_link_flow_modes(self):
        # approaches 10, 20, 30 cars per 15 min: average 20 -> 80/h, sum 60 -> 240/h
        self.assertAlmostEqual(link_flow([10, 20, 30], "per_approach"), 80.0)
        self.assertAlmostEqual(link_flow([10, 20, 30], "summed"), 240.0)
        with self.assertRaises(ValueError):
            link_flow([10], "average")
        with self.assertRaises(ValueError):
            link_flow([], "summed")


class ConfigTests(unittest.TestCase):
    """Reading and checking config.ini."""
    def write(self, text):
        handle = tempfile.NamedTemporaryFile("w", suffix=".ini", delete=False)
        handle.write(text)
        handle.close()
        self.addCleanup(Path(handle.name).unlink)
        return handle.name

    def test_shipped_config_matches_defaults(self):
        self.assertEqual(load_config(), Config())

    def test_override_and_inline_comment(self):
        path = self.write("[routing]\nk = 3 ; three routes\n[travel]\nflow_mode = summed\n")
        config = load_config(path)
        self.assertEqual((config.k, config.flow_mode, config.delay_seconds), (3, "summed", 30.0))

    def test_bad_values_rejected(self):
        for text in ("[routing]\nk = 0\n", "[routing]\nk = many\n",
                     "[travel]\nflow_mode = fastest\n", "[travel]\nspeed_limit_kmh = 70\n",
                     "[travel]\nspeed_limit_kmh = 32\n", "[travel]\ndelay_seconds = -5\n",
                     "[model]\ndefault_model = svm\n"):
            with self.subTest(text=text), self.assertRaises(ConfigError):
                load_config(self.write(text))

    def test_missing_explicit_file(self):
        with self.assertRaises(ConfigError):
            load_config("no_such_config.ini")


class TopKTests(unittest.TestCase):
    # Simple paths 1 -> 4 and their costs, worked by hand:
    #   1-2-4 = 2, 1-2-3-4 = 3, 1-3-4 = 3, 1-3-2-4 = 4, 1-4 = 5
    """Top-k route search."""
    EDGES = [(1, 2, 1), (2, 4, 1), (1, 3, 2), (3, 4, 1), (1, 4, 5), (2, 3, 1), (3, 2, 1)]

    def routes(self, k):
        return top_k_routes(problem_from_edges(self.EDGES, 1, 4), k, zero).routes

    def test_all_five_routes_in_cost_order(self):
        found = self.routes(5)
        self.assertEqual([r.cost for r in found], [2, 3, 3, 4, 5])
        self.assertEqual(found[0].path, [1, 2, 4])
        self.assertEqual({tuple(r.path) for r in found[1:3]}, {(1, 2, 3, 4), (1, 3, 4)})
        self.assertEqual(found[3].path, [1, 3, 2, 4])
        self.assertEqual(found[4].path, [1, 4])

    def test_k_limits_the_result(self):
        self.assertEqual([r.cost for r in self.routes(3)], [2, 3, 3])

    def test_fewer_routes_than_k(self):
        self.assertEqual(len(self.routes(10)), 5)

    def test_no_route(self):
        problem = problem_from_edges([(1, 2, 1), (3, 4, 1)], 1, 4)
        self.assertEqual(top_k_routes(problem, 5, zero).routes, [])

    def test_origin_is_destination(self):
        problem = problem_from_edges([(1, 2, 1), (2, 1, 1)], 1, 1)
        routes = top_k_routes(problem, 5, zero).routes
        self.assertEqual([(r.path, r.cost) for r in routes], [([1], 0)])

    def test_no_route_repeats_a_site(self):
        for route in self.routes(5):
            self.assertEqual(len(route.path), len(set(route.path)))

    def test_bad_k(self):
        with self.assertRaises(ValueError):
            self.routes(0)

    def test_node_limit(self):
        with self.assertRaises(SearchLimitError):
            top_k_routes(problem_from_edges(self.EDGES, 1, 4), 5, zero, max_nodes=2)

    def test_matches_brute_force_on_random_graphs(self):
        rng = random.Random(2026)
        for trial in range(60):
            n = rng.randint(4, 8)
            positions = {i: (rng.uniform(0, 10), rng.uniform(0, 10)) for i in range(1, n + 1)}
            edges = []
            for a, b in itertools.permutations(range(1, n + 1), 2):
                if rng.random() < 0.45:
                    length = ((positions[a][0] - positions[b][0]) ** 2
                              + (positions[a][1] - positions[b][1]) ** 2) ** 0.5
                    # round UP so no edge is shorter than its straight line
                    edges.append((a, b, round(length * rng.uniform(1.0, 2.0) + 0.005, 2)))
            problem = problem_from_edges(edges, 1, n, positions)
            self.assertEqual(underestimated_edges(problem.graph), [])
            expected = sorted(self.all_simple_costs(edges, 1, n))[:5]
            for heuristic in (zero, straight_line_heuristic(problem)):
                got = [r.cost for r in top_k_routes(problem, 5, heuristic).routes]
                self.assertEqual(len(got), len(expected), f"trial {trial}")
                for a, b in zip(got, expected):
                    self.assertAlmostEqual(a, b, places=6, msg=f"trial {trial}")

    @staticmethod
    def all_simple_costs(edges, origin, goal):
        """Cost of every loop-free route, by plain recursion (independent check)."""
        out = {}
        for a, b, c in edges:
            out.setdefault(a, []).append((b, c))
        costs = []

        def walk(node, seen, total):
            if node == goal:
                costs.append(total)
                return
            for nxt, c in out.get(node, []):
                if nxt not in seen:
                    walk(nxt, seen | {nxt}, total + c)

        walk(origin, {origin}, 0.0)
        return costs


# Four sites about 1 km apart on a line (0.0114 degrees of longitude is ~1 km
# at Melbourne's latitude).
SITES_CSV = "site,lat,lon,name\n" + "".join(
    f"{site},-37.8,{145.0 + 0.0114 * i:.4f},Site {site}\n"
    for i, site in enumerate((1, 2, 3, 4)))
# Every road is 1.5 km on a ~1 km gap, so no edge is shorter than its straight line.
EDGES_CSV = ("from_site,to_site,distance_km,road\n"
             "1,2,1.5,A Rd\n2,3,1.5,B Rd\n1,3,4,C Rd\n3,4,1.5,D Rd\n")


class NetworkAndServiceTests(unittest.TestCase):
    """Road network loading and the routing service."""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.sites = Path(folder.name, "sites.csv")
        self.edges = Path(folder.name, "edges.csv")
        self.sites.write_text(SITES_CSV)
        self.edges.write_text(EDGES_CSV)
        self.network = load_network(self.sites, self.edges)

    def service(self, predictor, **config):
        return RouteService(self.network, {"baseline": predictor}, Config(**config))

    def test_roads_are_two_way_by_default(self):
        pairs = {(l.source, l.target) for l in self.network.links}
        self.assertIn((1, 2), pairs)
        self.assertIn((2, 1), pairs)
        self.assertEqual(len(self.network.links), 8)

    def test_both_directions_listed_are_not_doubled(self):
        self.edges.write_text("from_site,to_site,distance_km\n1,2,1.5\n2,1,1.5\n2,3,1.5\n")
        links = load_network(self.sites, self.edges).links
        self.assertEqual(sorted((l.source, l.target) for l in links),
                         [(1, 2), (2, 1), (2, 3), (3, 2)])

    def test_one_way_column(self):
        self.edges.write_text("from_site,to_site,distance_km,oneway\n1,2,1.5,1\n")
        pairs = {(l.source, l.target) for l in load_network(self.sites, self.edges).links}
        self.assertEqual(pairs, {(1, 2)})

    def test_bad_files(self):
        self.edges.write_text("from_site,to_site\n1,2\n")
        with self.assertRaises(NetworkError):
            load_network(self.sites, self.edges)
        self.edges.write_text("from_site,to_site,distance_km\n1,9,1.5\n")
        with self.assertRaises(NetworkError):
            load_network(self.sites, self.edges)
        self.edges.write_text("from_site,to_site,distance_km\n1,2,0\n")
        with self.assertRaises(NetworkError):
            load_network(self.sites, self.edges)
        with self.assertRaises(NetworkError):
            load_network(self.sites, "missing.csv")

    def test_edge_costs_are_link_travel_minutes(self):
        problem = self.network.build_problem(1, 4, lambda site: 1500.0)
        self.assertAlmostEqual(problem.graph.edge_cost(1, 2), 1.5 / 32 * 60 + 0.5)

    def test_unknown_site(self):
        with self.assertRaises(NetworkError):
            self.network.build_problem(1, 99, lambda site: 0.0)

    def test_light_traffic_routes(self):
        # 10 cars per 15 min = 40 veh/h, speed 60, so 1.5 km = 1.5 min + 0.5 min = 2.0.
        # 1-2-3-4 = 2.0 + 2.0 + 2.0 = 6.0 ; 1-3-4 = (4 + 0.5) + 2.0 = 6.5
        answer = self.service(ConstantPredictor(10)).find_routes(1, 4, NOON, "baseline")
        self.assertEqual(answer.heuristic, "straight_line")
        costs = [round(r.cost, 6) for r in answer.routes.routes]
        self.assertEqual(costs, [6.0, 6.5])
        self.assertEqual(answer.routes.routes[0].path, [1, 2, 3, 4])

    def test_k_comes_from_config(self):
        answer = self.service(ConstantPredictor(10), k=1).find_routes(1, 4, NOON)
        self.assertEqual(len(answer.routes.routes), 1)

    def test_flow_mode_changes_time(self):
        class TwoApproaches:
            def predict_approaches(self, site, timestamp):
                return [100.0, 100.0]

        # per_approach: 4 * 100 = 400 veh/h; summed: 4 * 200 = 800 veh/h
        per = self.service(TwoApproaches()).find_routes(1, 2, NOON).routes.routes[0].cost
        total = self.service(TwoApproaches(), flow_mode="summed").find_routes(
            1, 2, NOON).routes.routes[0].cost
        speed_400 = speed_from_flow(400)
        speed_800 = speed_from_flow(800)
        self.assertAlmostEqual(per, 1.5 / speed_400 * 60 + 0.5)
        self.assertAlmostEqual(total, 1.5 / speed_800 * 60 + 0.5)
        self.assertGreater(total, per)

    def test_short_edge_falls_back_to_no_heuristic(self):
        # Sites 1 and 2 are ~1 km apart but the edge says 0.1 km.
        self.edges.write_text("from_site,to_site,distance_km\n1,2,0.1\n")
        network = load_network(self.sites, self.edges)
        service = RouteService(network, {"baseline": ConstantPredictor(10)}, Config())
        answer = service.find_routes(1, 2, NOON)
        self.assertEqual(answer.heuristic, "none")
        self.assertEqual(len(answer.routes.routes), 1)

    def test_unknown_model(self):
        with self.assertRaises(KeyError):
            self.service(ConstantPredictor(10)).find_routes(1, 4, NOON, "gru")


class FakeModel:
    """Stands in for a trained TrafficRNN: two sites, known per-approach answers."""

    class prep:
        dets = [(1, 11), (1, 12), (2, 21)]

    def __init__(self, offset):
        self.offset = offset
        self.asked = []

    def predict(self, site, timestamp, approach=None):
        self.asked.append((site, timestamp, approach))
        return approach + self.offset


class RnnPredictorTests(unittest.TestCase):
    """The LSTM and GRU predictor wrapper."""
    def test_one_value_per_approach_in_order(self):
        model = FakeModel(0)
        self.assertEqual(RnnPredictor([model]).predict_approaches(1, NOON), [11, 12])
        self.assertEqual(model.asked[0], (1, "2006-10-10 12:00", 11))

    def test_seeds_are_averaged(self):
        # approach 21 with offsets 0 and 10 -> (21 + 31) / 2 = 26
        predictor = RnnPredictor([FakeModel(0), FakeModel(10)])
        self.assertEqual(predictor.predict_approaches(2, NOON), [26.0])

    def test_unknown_site_and_no_models(self):
        with self.assertRaises(ValueError):
            RnnPredictor([FakeModel(0)]).predict_approaches(9, NOON)
        with self.assertRaises(ValueError):
            RnnPredictor([])


class CommandLineTests(unittest.TestCase):
    """The command line."""
    def run_cli(self, *extra):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        sites, edges = Path(folder.name, "s.csv"), Path(folder.name, "e.csv")
        sites.write_text(SITES_CSV)
        edges.write_text(EDGES_CSV)
        return subprocess.run(
            [sys.executable, "-m", "tbrgs", *extra, "--sites", str(sites), "--edges", str(edges)],
            cwd=ROOT, capture_output=True, text=True)

    def test_prints_routes(self):
        result = self.run_cli("1", "4", "--flow", "10")
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertIn("1 -> 4", lines[0])
        self.assertEqual(lines[1], "1. 6.00 min: 1 -> 2 -> 3 -> 4")
        self.assertEqual(lines[2], "2. 6.50 min: 1 -> 3 -> 4")

    def test_bad_time_and_bad_site(self):
        self.assertEqual(self.run_cli("1", "4", "--time", "tomorrow").returncode, 1)
        result = self.run_cli("1", "99")
        self.assertEqual(result.returncode, 1)
        self.assertIn("unknown site 99", result.stderr)

    def test_unknown_model_exits_cleanly(self):
        # An empty models folder, so installed model files do not change the result.
        with tempfile.TemporaryDirectory() as empty:
            result = self.run_cli("1", "4", "--model", "gru", "--models-dir", empty)
        self.assertEqual(result.returncode, 1)
        self.assertIn("not available", result.stderr)


if __name__ == "__main__":
    unittest.main()
