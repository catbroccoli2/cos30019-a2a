"""Try a few settings of the boosted trees on the VALIDATION days only.

Usage:  py tune.py --data "path to Scats_Data_October_2006.xls"
"""
import argparse
import itertools
import time
from pathlib import Path

import pandas as pd

from eval_data import HORIZONS, load_counts, scoring_rows
from eval_models import GradientBoostedTrees
from evaluate import metrics

GRID = {
    "learning_rate": [0.05, 0.1],
    "max_iter": [200, 500, 1000],
    "max_leaf_nodes": [31, 127],
}


def main():
    """Run the tuning from the command line (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="the VicRoads .xls file")
    parser.add_argument("--out", default="outputs", help="results folder")
    args = parser.parse_args()

    counts = load_counts(args.data)
    validation = {h: scoring_rows(counts, h, "val") for h in HORIZONS}
    log = []
    for values in itertools.product(*GRID.values()):
        params = dict(zip(GRID, values))
        start = time.perf_counter()
        model = GradientBoostedTrees(params).fit(counts)
        record = dict(params, fit_seconds=time.perf_counter() - start)
        for horizon, rows in validation.items():
            scores = metrics(rows["actual"], model.predict_rows(rows, horizon))
            record[f"MAE_h{horizon}"] = scores["MAE"]
            record[f"RMSE_h{horizon}"] = scores["RMSE"]
        record["mean_MAE"] = sum(record[f"MAE_h{h}"] for h in HORIZONS) / len(HORIZONS)
        log.append(record)
        print(record, flush=True)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    table = pd.DataFrame(log).sort_values("mean_MAE")
    table.to_csv(out / "tuning_log.csv", index=False)
    print("\nBest settings first:\n", table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
