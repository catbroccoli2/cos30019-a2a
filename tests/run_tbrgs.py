"""Runs the Assignment 2B tests and prints PASS, FAIL or SKIP for each. Owner: Omar.

    python tests/run_tbrgs.py

Also writes results/tbrgs_tests.csv. The exit code is 1 if anything fails.
``python -m unittest discover -s tests`` runs these together with the 2A tests.
"""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

MODULES = ("test_tbrgs", "test_tbrgs_models", "test_gui", "test_integration")
CHILD_FLAG = "--evaluation-child"
MARK = "EVALUATION-RESULTS "


class Recorder(unittest.TextTestResult):
    """A normal test result that also remembers the outcome of every test."""

    def __init__(self, *args, **kwargs) -> None:
        """Start with an empty record."""
        super().__init__(*args, **kwargs)
        self.record: List[Tuple[str, str]] = []

    def addSuccess(self, test) -> None:
        """Record a passing test."""
        super().addSuccess(test)
        self.record.append((test.id(), "PASS"))

    def addFailure(self, test, err) -> None:
        """Record a failed test."""
        super().addFailure(test, err)
        self.record.append((test.id(), "FAIL"))

    def addError(self, test, err) -> None:
        """Record a test error as a failure."""
        super().addError(test, err)
        self.record.append((test.id(), "FAIL"))

    def addSkip(self, test, reason) -> None:
        """Record a skipped test."""
        super().addSkip(test, reason)
        self.record.append((test.id(), "SKIP"))

    def addSubTest(self, test, subtest, err) -> None:
        """Record a failed sub-test."""
        super().addSubTest(test, subtest, err)
        if err is not None:
            self.record.append((subtest.id(), "FAIL"))


def run_recorded(names) -> List[Tuple[str, str]]:
    """Run the named test modules and return the outcome of every test."""
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    log = io.StringIO()     # unittest's own report is replaced by the table below
    return unittest.TextTestRunner(stream=log, resultclass=Recorder).run(suite).record


def evaluation_results() -> List[Tuple[str, str]]:
    """Outcome of each model-evaluation test, run in a separate process.

    The child sends its results back as one marked line, so library warnings
    printed while the tests run cannot be mistaken for failures.
    """
    folder = ROOT / "evaluation"
    if not (folder / "test_evaluation.py").exists():
        return [("test_evaluation (folder not merged yet)", "SKIP")]
    run = subprocess.run([sys.executable, str(Path(__file__).resolve()), CHILD_FLAG],
                         cwd=folder, capture_output=True, text=True)
    for line in run.stdout.splitlines():
        if line.startswith(MARK):
            return [(name, outcome) for name, outcome in json.loads(line[len(MARK):])]
    return [("test_evaluation (could not run)", "FAIL")]


def main() -> int:
    """Run everything, print the table and save it."""
    rows = run_recorded(MODULES) + evaluation_results()
    for name, outcome in rows:
        print(f"{outcome}  {name}")
    totals = {word: sum(o == word for _, o in rows) for word in ("PASS", "FAIL", "SKIP")}
    print(f"\n{totals['PASS']} passed, {totals['FAIL']} failed, {totals['SKIP']} skipped")
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "tbrgs_tests.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["test", "result"])
        writer.writerows(rows)
    return 1 if totals["FAIL"] else 0


if __name__ == "__main__":
    if sys.argv[1:] == [CHILD_FLAG]:        # started by evaluation_results()
        sys.path.insert(0, str(Path.cwd()))
        print("\n" + MARK + json.dumps(run_recorded(["test_evaluation"])))
        sys.exit(0)
    sys.exit(main())
