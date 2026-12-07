"""Score every model on exactly the same rows, then save tables and charts.

Practice run (validation days):
    py evaluate.py --data "Scats_Data_October_2006.xls"
Add the LSTM and GRU predictions:
    py evaluate.py --data ... --extra lstm_gru_val.csv
Rows of the test week for the LSTM and GRU, without showing any score:
    py evaluate.py --data ... --split test --rows-only
Final run (test week, only after all tuning is finished):
    py evaluate.py --data ... --split test --extra lstm_gru_test.csv
"""
import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")               # draw to files, no window needed
import matplotlib.pyplot as plt     # noqa: E402

from eval_data import HORIZONS, load_counts, scoring_rows, weekday_average  # noqa: E402
from eval_models import BASELINES, GradientBoostedTrees  # noqa: E402

METRIC_NAMES = ["MAE", "RMSE", "WAPE", "R2"]
ROW_KEY = ["horizon", "site", "approach", "time"]
# One fixed colour per model, the same in every chart.
COLOURS = {
    GradientBoostedTrees.name: "#257de0",
    "LSTM": "#f47230",
    "GRU": "#00b894",
    "Last value": "#f2a600",
    "Same time yesterday": "#ee7fac",
    "Weekday average": "#008a17",
}
SPARE_COLOUR = "#6a4ce2"


def metrics(actual, predicted):
    """MAE and RMSE in cars per 15 minutes, WAPE in percent, and R squared."""
    actual = np.asarray(actual, dtype=float)
    error = np.asarray(predicted, dtype=float) - actual
    total = np.abs(actual).sum()
    spread = ((actual - actual.mean()) ** 2).sum()
    return {
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt((error ** 2).mean()),
        "WAPE": 100 * np.abs(error).sum() / total if total else np.nan,
        "R2": 1 - (error ** 2).sum() / spread if spread else np.nan,
    }


def own_predictions(counts, rows_by_horizon, seeds=(0, 1, 2)):
    """Predictions and timings for the baselines and the boosted trees.

    The trees are trained once per seed (like the LSTM and GRU), so their scores come
    with a spread over seeds. The model returned for saving is the one with the first seed.
    """
    start = time.perf_counter()
    weekday_average(counts)
    average_seconds = time.perf_counter() - start

    forests, fit_times = [], []
    for seed in seeds:
        start = time.perf_counter()
        forests.append(GradientBoostedTrees(seed=seed).fit(counts))
        fit_times.append(time.perf_counter() - start)
    fit_seconds = float(np.mean(fit_times))     # average over the seeds

    frames, timings = [], []
    for horizon, rows in rows_by_horizon.items():
        for name, column in BASELINES.items():
            frames.append(rows.assign(model=name, seed=0, prediction=rows[column]))
            timings.append({"model": name, "horizon": horizon,
                            "fit_seconds": average_seconds
                            if name == "Weekday average" else 0.0})
        predict_times = []
        for seed, trees in zip(seeds, forests):
            start = time.perf_counter()
            predicted = trees.predict_rows(rows, horizon)
            predict_times.append(time.perf_counter() - start)
            frames.append(rows.assign(model=trees.name, seed=seed, prediction=predicted))
        timings.append({"model": forests[0].name, "horizon": horizon,
                        "fit_seconds": fit_seconds / len(HORIZONS),
                        "predict_seconds": float(np.mean(predict_times))})
    columns = ROW_KEY + ["model", "seed", "actual", "prediction"]
    return (pd.concat([f[columns] for f in frames], ignore_index=True),
            pd.DataFrame(timings), forests[0])


def read_extra(path, truth):
    """Load another member's predictions and line them up with the scoring rows.

    Needed columns: model, seed, site, approach, time, horizon, prediction.
    Every scoring row must be answered exactly once by each (model, seed).
    """
    extra = pd.read_csv(path, parse_dates=["time"])
    needed = ["model", "seed", "prediction"] + ROW_KEY
    missing = sorted(set(needed) - set(extra.columns))
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}")

    joined = []
    for (model, seed), run in extra.groupby(["model", "seed"]):
        if run.duplicated(ROW_KEY).any():
            raise ValueError(f"{model} seed {seed}: some rows appear twice")
        merged = truth.merge(run[needed], on=ROW_KEY, how="left")
        unanswered = int((~np.isfinite(merged["prediction"])).sum())
        if unanswered:
            raise ValueError(
                f"{model} seed {seed}: {unanswered} of {len(truth)} scoring "
                "rows have no prediction")
        joined.append(merged)
    return pd.concat(joined, ignore_index=True)


def score(predictions, group=()):
    """Mean (and spread over seeds) of each metric, per model and group."""
    keys = ["model", "horizon", *group]
    runs = []
    for values, part in predictions.groupby(keys + ["seed"]):
        record = dict(zip(keys + ["seed"], values), rows=len(part))
        record.update(metrics(part["actual"], part["prediction"]))
        runs.append(record)
    grouped = pd.DataFrame(runs).groupby(keys)
    table = grouped[METRIC_NAMES].mean()
    for name in METRIC_NAMES:
        table[f"{name}_std"] = grouped[name].std()  # blank with a single run
    table["runs"] = grouped.size()
    table["rows"] = grouped["rows"].first()
    return table.reset_index()


def _style(axis):
    """Apply the shared chart style (no top or right border, light grid)."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(color="#e5e5e5", linewidth=0.8)
    axis.set_axisbelow(True)


def chart_overall(results, path):
    """Draw the overall error of every model, one panel per horizon, and save it to `path`."""
    figure, axes = plt.subplots(1, len(HORIZONS), figsize=(11, 3.8), sharex=True, sharey=True)
    order = results[results["horizon"] == 1].sort_values("MAE", ascending=False)["model"]
    for axis, (horizon, label) in zip(axes, HORIZONS.items()):
        part = results[results["horizon"] == horizon].set_index("model").loc[order]
        bars = axis.barh(part.index, part["MAE"],
                         xerr=part["MAE_std"].fillna(0),
                         color=[COLOURS.get(m, SPARE_COLOUR) for m in part.index],
                         height=0.65)
        axis.bar_label(bars, fmt="%.1f", padding=4)
        axis.set_title(f"{label} ahead")
        axis.set_xlabel("MAE (cars per 15 minutes, lower is better)")
        axis.margins(x=0.15)
        _style(axis)
        axis.grid(axis="y", visible=False)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def chart_by_hour(by_hour, path):
    """Draw the error by hour of the day for every model and save it to `path`."""
    figure, axes = plt.subplots(len(HORIZONS), 1, figsize=(10, 7), sharex=True)
    for axis, (horizon, label) in zip(axes, HORIZONS.items()):
        part = by_hour[by_hour["horizon"] == horizon]
        for model, line in part.groupby("model"):
            axis.plot(line["hour"], line["MAE"], label=model, linewidth=2,
                      color=COLOURS.get(model, SPARE_COLOUR))
        axis.set_title(f"{label} ahead")
        axis.set_ylabel("MAE (cars per 15 min)")
        _style(axis)
    axes[-1].set_xlabel("Hour of day")
    axes[-1].set_xticks(range(0, 24, 2))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.savefig(path, dpi=200)
    plt.close(figure)


def chart_by_site(by_site, results, path):
    """WAPE per site (15 minutes ahead): the ML models and the best baseline."""
    short = results[results["horizon"] == 1]
    best_baseline = short[short["model"].isin(BASELINES)].nsmallest(1, "MAE")["model"].iloc[0]
    shown = [m for m in short["model"] if m not in BASELINES] + [best_baseline]
    part = by_site[(by_site["horizon"] == 1) & by_site["model"].isin(shown)]
    table = part.pivot(index="site", columns="model", values="WAPE")
    table = table.sort_values(GradientBoostedTrees.name)

    figure, axis = plt.subplots(figsize=(8, 9))
    positions = np.arange(len(table))
    for model in shown:
        axis.scatter(table[model], positions, s=36, label=model,
                     color=COLOURS.get(model, SPARE_COLOUR),
                     edgecolors="white", linewidths=0.8)
    axis.set_yticks(positions, table.index.astype(str))
    axis.set_ylabel("SCATS site")
    axis.set_xlabel("WAPE, 15 minutes ahead (%, lower is better)")
    axis.legend(frameon=False, loc="lower right")
    _style(axis)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    """Run the evaluation from the command line (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="the VicRoads .xls file")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--extra", nargs="*", default=[],
                        help="CSV files with other models' predictions")
    parser.add_argument("--rows-only", action="store_true",
                        help="only write the rows to predict; show no scores")
    parser.add_argument("--seeds", type=int, default=3,
                        help="number of random seeds for the boosted trees (default 3)")
    parser.add_argument("--out", default="outputs", help="results folder")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    counts = load_counts(args.data)
    rows = {h: scoring_rows(counts, h, args.split).assign(horizon=h)
            for h in HORIZONS}
    truth = pd.concat(rows.values())[ROW_KEY + ["actual"]]
    # The exact rows that LSTM and GRU must predict.
    truth.to_csv(out / f"rows_{args.split}.csv", index=False)
    if args.rows_only:
        print(f"Saved {len(truth)} rows to {out / f'rows_{args.split}.csv'}")
        return

    predictions, timings, trees = own_predictions(counts, rows, range(args.seeds))
    trees.save(out / "gbt_model.joblib")
    for path in args.extra:
        predictions = pd.concat([predictions, read_extra(path, truth)],
                                ignore_index=True)

    results = score(predictions).merge(timings, on=["model", "horizon"], how="left")
    by_site = score(predictions, ["site"])
    by_hour = score(predictions.assign(hour=predictions["time"].dt.hour), ["hour"])
    results = results.sort_values(["horizon", "MAE"])

    results.to_csv(out / f"results_{args.split}.csv", index=False)
    by_site.to_csv(out / f"by_site_{args.split}.csv", index=False)
    by_hour.to_csv(out / f"by_hour_{args.split}.csv", index=False)
    chart_overall(results, out / f"overall_{args.split}.png")
    chart_by_hour(by_hour, out / f"by_hour_{args.split}.png")
    chart_by_site(by_site, results, out / f"by_site_{args.split}.png")

    shown = ["horizon", "model", *METRIC_NAMES, "rows", "fit_seconds", "predict_seconds"]
    print(f"Scores on the {args.split} days (horizon in 15-minute steps):")
    print(results[shown].round(3).to_string(index=False))
    print(f"\nSaved tables and charts in: {out.resolve()}")


if __name__ == "__main__":
    main()
