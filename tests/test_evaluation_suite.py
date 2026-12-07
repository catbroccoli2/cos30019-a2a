"""Brings Faisal's model-evaluation tests into the single test command (Omar).

They run in their own process because they import modules by the names the
other tests replace with small fakes.
"""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

EVALUATION = Path(__file__).resolve().parent.parent / "evaluation"
LIBRARIES = ("numpy", "pandas", "sklearn", "joblib")


class ModelEvaluationSuite(unittest.TestCase):
    """Runs the evaluation tests in a separate process."""
    @unittest.skipUnless((EVALUATION / "test_evaluation.py").exists()
                         and all(importlib.util.find_spec(name) for name in LIBRARIES),
                         "Faisal's evaluation folder or its libraries are not installed")
    def test_model_evaluation_protocol(self):
        result = subprocess.run([sys.executable, "-m", "unittest", "test_evaluation"],
                                cwd=EVALUATION, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
