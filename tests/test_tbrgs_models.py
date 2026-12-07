"""Tests for model loading (ModelLibrary), the example table and the real road graph.

The real LSTM/GRU/tree files need PyTorch and scikit-learn, so these tests use tiny
fake `lstm_gru` and `eval_models` modules with the same interface.
Run from the repository root:  python -m unittest discover -s tests -v
"""

import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from test_tbrgs import EDGES_CSV, NOON, SITES_CSV  # noqa: E402
from tbrgs.config import Config  # noqa: E402
from tbrgs.examples import DEFAULT_TIMES, example_rows, format_table  # noqa: E402
from tbrgs.prediction import ConstantPredictor, RnnPredictor  # noqa: E402
from tbrgs.predictors import GbtPredictor, ModelLibrary, ModelLoadError  # noqa: E402
from tbrgs.routing.network import load_network  # noqa: E402
from tbrgs.service import RouteService  # noqa: E402

FAKE_LSTM_GRU = '''
class TrafficRNN:
    class prep:
        dets = [(1, 11), (1, 12), (2, 21), (3, 31), (4, 41)]

    @classmethod
    def load(cls, path):
        return cls()

    def predict(self, site, timestamp, approach=None):
        return float(approach)
'''

FAKE_EVAL_MODELS = '''
class GradientBoostedTrees:
    counts = type("Counts", (), {"columns": [(1, 11), (1, 12), (2, 21), (3, 31), (4, 41)]})()

    @staticmethod
    def load(path):
        return GradientBoostedTrees()

    def predict(self, site, timestamp, horizon=1, approach=None):
        return approach + 0.5
'''


class ModelLibraryTests(unittest.TestCase):
    """Model loading and the model library."""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "models").mkdir()
        self.addCleanup(self.forget_fakes)

    def forget_fakes(self):
        for name in ("lstm_gru", "eval_models"):
            sys.modules.pop(name, None)
        sys.path[:] = [p for p in sys.path if not p.startswith(str(self.root.resolve()))]

    def add_everything(self):
        (self.root / "lstm_gru.py").write_text(FAKE_LSTM_GRU)
        for name in ("lstm_seed0.pt", "lstm_seed1.pt", "gru_seed0.pt"):
            (self.root / "models" / name).write_bytes(b"")
        (self.root / "evaluation" / "outputs").mkdir(parents=True)
        (self.root / "evaluation" / "eval_models.py").write_text(FAKE_EVAL_MODELS)
        (self.root / "evaluation" / "outputs" / "gbt_model.joblib").write_bytes(b"")

    def library(self):
        return ModelLibrary(self.root / "models", self.root / "evaluation", 25)

    def test_only_baseline_when_no_files(self):
        library = self.library()
        self.assertEqual(list(library), ["baseline"])
        self.assertIsInstance(library["baseline"], ConstantPredictor)
        with self.assertRaises(KeyError):
            library["lstm"]

    def test_names_follow_the_files(self):
        self.add_everything()
        self.assertEqual(list(self.library()), ["baseline", "lstm", "gru", "third"])

    def test_membership_does_not_load_anything(self):
        self.add_everything()
        self.assertIn("lstm", self.library())
        self.assertNotIn("lstm_gru", sys.modules)

    def test_lstm_uses_every_seed_file(self):
        self.add_everything()
        predictor = self.library()["lstm"]
        self.assertIsInstance(predictor, RnnPredictor)
        self.assertEqual(len(predictor.models), 2)
        self.assertEqual(predictor.predict_approaches(1, NOON), [11.0, 12.0])

    def test_third_model(self):
        self.add_everything()
        predictor = self.library()["third"]
        self.assertIsInstance(predictor, GbtPredictor)
        self.assertEqual(predictor.predict_approaches(1, NOON), [11.5, 12.5])
        with self.assertRaises(ValueError):
            predictor.predict_approaches(99, NOON)

    def test_models_are_loaded_once(self):
        self.add_everything()
        library = self.library()
        self.assertIs(library["gru"], library["gru"])

    def test_missing_code_gives_clear_error(self):
        (self.root / "models" / "lstm_seed0.pt").write_bytes(b"")
        # Block the import so an installed lstm_gru.py cannot be picked up instead.
        with mock.patch.dict(sys.modules, {"lstm_gru": None}), \
                self.assertRaises(ModelLoadError):
            self.library()["lstm"]

    def test_router_uses_a_loaded_model(self):
        self.add_everything()
        sites, edges = self.root / "sites.csv", self.root / "edges.csv"
        sites.write_text(SITES_CSV)
        edges.write_text(EDGES_CSV)
        service = RouteService(load_network(sites, edges), self.library(), Config())
        answer = service.find_routes(1, 4, NOON, "lstm")
        self.assertEqual(answer.model, "lstm")
        self.assertEqual(len(answer.routes.routes), 2)

    def test_command_line_with_a_model(self):
        self.add_everything()
        (self.root / "sites.csv").write_text(SITES_CSV)
        (self.root / "edges.csv").write_text(EDGES_CSV)
        result = subprocess.run(
            [sys.executable, "-m", "tbrgs", "1", "4", "--model", "gru",
             "--sites", str(self.root / "sites.csv"), "--edges", str(self.root / "edges.csv"),
             "--models-dir", str(self.root / "models")],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("model=gru", result.stdout.splitlines()[0])


class HelpTextTests(unittest.TestCase):
    """The --help text."""
    def test_help_text_renders(self):
        # A bare % in a help string breaks --help (and, on Python 3.14, startup).
        from tbrgs import __main__ as cli, examples
        self.assertIn("YYYY-MM-DD", cli.build_parser().format_help())
        self.assertIn("origin", examples.build_parser().format_help())

    def test_help_flag_exits_cleanly(self):
        for module in ("tbrgs", "tbrgs.examples"):
            result = subprocess.run([sys.executable, "-m", module, "--help"],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)


class ExampleTableTests(unittest.TestCase):
    """The example table of one trip at different times."""
    def test_rows_and_table(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        sites, edges = Path(folder.name, "s.csv"), Path(folder.name, "e.csv")
        sites.write_text(SITES_CSV)
        edges.write_text(EDGES_CSV)
        network = load_network(sites, edges)
        rows = example_rows(network, {"baseline": ConstantPredictor(10)}, "baseline",
                            1, 4, DEFAULT_TIMES, Config())
        self.assertEqual(len(rows), 8)               # 4 times x 2 flow modes
        self.assertAlmostEqual(rows[0]["best"], 6.0)  # 40 veh/h -> 60 km/h, as in test_tbrgs
        self.assertEqual(rows[0]["best"], rows[1]["best"])   # one approach: both modes agree
        self.assertEqual(len(format_table(rows).splitlines()), 2 + 8)


REAL_DATA = ROOT / "tbrgs" / "data"


@unittest.skipUnless((REAL_DATA / "edges.csv").exists(), "Mahesh's road graph is not in the repo yet")
class RealRoadGraphTests(unittest.TestCase):
    """The brief's example trip (2000 to 3002) on the real graph."""
    def test_brief_example_2000_to_3002(self):
        network = load_network(REAL_DATA / "sites.csv", REAL_DATA / "edges.csv")
        service = RouteService(network, {"baseline": ConstantPredictor(10)}, Config())
        answer = service.find_routes(2000, 3002, datetime(2006, 10, 24, 8, 0))
        routes = answer.routes.routes
        self.assertEqual(len(routes), 5)
        # Free-flowing: 60 km/h is 1 min per km, plus 0.5 min at each of 6 links.
        # 3.6992 + 1.6076 + 1.3499 + 0.8386 + 0.8035 + 0.8891 = 9.1879 km -> 12.1879 min
        self.assertEqual(routes[0].path, [2000, 4043, 4040, 4266, 4264, 4263, 3002])
        self.assertAlmostEqual(routes[0].cost, 12.1879, places=3)
        self.assertEqual(answer.heuristic, "straight_line")
        self.assertEqual([r.cost for r in routes], sorted(r.cost for r in routes))


if __name__ == "__main__":
    unittest.main()
