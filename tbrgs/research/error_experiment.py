"""Research experiment 3: prediction error by hour and by site, and what that error costs a driver.

    python -m tbrgs.research.error_experiment                                  # baselines only
    python -m tbrgs.research.error_experiment --predictions ../outputs/lstm_gru_test.csv other.csv

Prediction files use the team format (Ramy's lstm_gru_test.csv, Faisal's results):
    model, seed, site, approach, time, horizon, prediction
`time` is the start of the predicted 15-minute interval; `prediction` is cars in that interval
for detector (site, approach). Each seed is scored separately and reported as mean and spread
(the team protocol); the breakdowns by hour and site and the route cost use the first seed.

Built-in baselines (computed here, same rows as every other model):
    last_value        the count of the interval just before the departure
    yesterday         the count at the same time the day before
    weekday_profile   average for this detector, weekday and time of day over TRAINING days
    free_flow         (routing only) no traffic information: every link at 60 km/h

Scored on the test week (25-31 Oct), horizon 1 and 4, only on intervals with a real reading,
and only on rows every model predicted, so all models are compared on identical rows.

Route cost of error ("regret"): for each departure (every 15 min, 06:00-21:45, test week) and
21 origin-destination pairs, a model's predicted counts give link travel times (link-flow
definition), the model's best route is chosen, and that route is then timed with the ACTUAL
counts. Regret = that time minus the true best time. This turns MAE into minutes for the user.

Outputs (tbrgs/research/outputs/): exp3_predictions_baselines.csv.gz, exp3_error_by_hour.csv,
exp3_error_by_site.csv, exp3_route_regret.csv, exp3_summary.md, fig_exp3_mae_by_hour.png,
fig_exp3_wape_site_hour.png, fig_exp3_regret_by_hour.png
"""
from __future__ import annotations

import argparse
import os
import warnings

import numpy as np
import pandas as pd

from .. import plotstyle as ps
from ..data import scats, windows
from . import common as C

HORIZONS = (1, 4)


def baseline_predictions(grid: np.ndarray, keys: list) -> pd.DataFrame:
    """Baseline predictions for every detector, every test interval, horizons 1 and 4."""
    a, b = windows.slot_range("test")
    targets = np.arange(a, b + 1)
    slots = np.arange(scats.N_SLOTS)
    tod, wd = slots % 96, (scats.START + pd.to_timedelta(slots // 96, unit="D")).day_of_week.to_numpy()
    train = slots < 20 * 96
    prof = np.full_like(grid, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for w in range(7):
            for t in range(96):
                m = (wd == w) & (tod == t)
                prof[:, m] = np.nanmean(grid[:, m & train], axis=1)[:, None]
    parts = []
    for h in HORIZONS:
        last = grid[:, targets - h]
        yest = grid[:, targets - 96]          # same time yesterday (known at departure for h <= 96)
        for name, pred in (("last_value", last), ("yesterday", yest), ("weekday_profile", prof[:, targets])):
            r, c = np.nonzero(~np.isnan(pred))
            parts.append(pd.DataFrame({"model": name, "seed": 0,
                                       "site": [keys[i][0] for i in r], "approach": [keys[i][1] for i in r],
                                       "slot": targets[c], "horizon": h, "prediction": pred[r, c]}))
    return pd.concat(parts, ignore_index=True)


def read_predictions(paths: list[str]) -> pd.DataFrame:
    parts = []
    for p in paths:
        df = pd.read_csv(p)
        need = {"model", "site", "approach", "time", "horizon", "prediction"}
        if not need <= set(df.columns):
            raise SystemExit(f"{p}: needs columns {sorted(need)}; has {list(df.columns)}")
        if "seed" not in df:
            df["seed"] = 0
        df["slot"] = scats.slot_of(df["time"])
        parts.append(df[["model", "seed", "site", "approach", "slot", "horizon", "prediction"]])
        print(f"  read {p}: {len(df):,} rows, models {sorted(df.model.unique())}")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def attach_actual(pred: pd.DataFrame, grid, keys) -> pd.DataFrame:
    index = {k: i for i, k in enumerate(keys)}
    rows = np.array([index.get((int(s), int(a)), -1) for s, a in zip(pred.site, pred.approach)])
    if (rows < 0).any():
        raise SystemExit("Predictions for detectors that are not in the data file")
    pred = pred.copy()
    pred["actual"] = grid[rows, pred.slot.to_numpy()]
    pred = pred[~pred.actual.isna()]
    # keep only rows that EVERY model predicted (same rows for a fair comparison)
    key = ["site", "approach", "slot", "horizon"]
    n_models = pred.model.nunique()
    n_runs = pred.groupby("model").seed.nunique().sum()
    common = pred.groupby(key).size()
    common = common[common == n_runs].reset_index()[key]
    return pred.merge(common, on=key)


def scores(g: pd.DataFrame) -> pd.Series:
    e = g.prediction - g.actual
    return pd.Series(dict(MAE=e.abs().mean(), RMSE=np.sqrt((e ** 2).mean()),
                          WAPE=e.abs().sum() / g.actual.abs().sum() * 100, n=len(g)))


def predicted_grid(pred: pd.DataFrame, model: str, keys, actual_grid) -> np.ndarray:
    """Detector x slot grid of a model's horizon-1 predictions (the flow at departure time).

    Departure slot s uses the prediction for interval s made from counts up to s-1. Intervals the
    model did not predict fall back to the actual grid so that only the model's own rows differ.
    """
    g = actual_grid.copy()
    p = pred[(pred.model == model) & (pred.horizon == 1)]
    index = {k: i for i, k in enumerate(keys)}
    rows = np.array([index[(int(s), int(a))] for s, a in zip(p.site, p.approach)])
    g[rows, p.slot.to_numpy()] = p.prediction.to_numpy()
    return g


def route_regret(models: list[str], pred: pd.DataFrame, grid, keys, pairs) -> pd.DataFrame:
    import networkx as nx
    lf_true = C.LinkFlows(det_grid=grid, det_keys=keys)
    edges = lf_true.edges
    slots = [(d - 1) * 96 + t for d in range(25, 32) for t in range(24, 88)]
    flows = {}
    for m in models:
        if m == "free_flow":
            continue
        flows[m] = C.LinkFlows(edges=edges, det_grid=predicted_grid(pred, m, keys, grid), det_keys=keys)
    rows = []
    for s in slots:
        g_true = C.graph_with(edges, lf_true.minutes(C.REFERENCE, s))
        best_true = {od: nx.single_source_dijkstra(g_true, od[0], od[1], weight="w") for od in pairs}
        for m in models:
            mins = (C.travel_minutes(edges.distance_km.to_numpy(), np.zeros(len(edges))) if m == "free_flow"
                    else flows[m].minutes(C.REFERENCE, s))
            g_m = C.graph_with(edges, mins)
            for od in pairs:
                _, path = nx.single_source_dijkstra(g_m, od[0], od[1], weight="w")
                cost = C.path_cost(g_true, path)
                rows.append(dict(model=m, slot=s, origin=od[0], dest=od[1],
                                 regret=cost - best_true[od][0], same=tuple(path) == tuple(best_true[od][1]),
                                 true_best=best_true[od][0]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", nargs="*", default=[], help="team prediction CSVs for the test week")
    args = ap.parse_args()
    out = C.ensure_out()
    grid, keys = scats.to_grid(level="approach")

    base = baseline_predictions(grid, keys)
    b_out = base.assign(time=scats.time_of_slot(base.slot).strftime("%Y-%m-%d %H:%M:%S"))
    b_out[["model", "seed", "site", "approach", "time", "horizon", "prediction"]].to_csv(
        os.path.join(out, "exp3_predictions_baselines.csv.gz"), index=False)
    pred = pd.concat([base, read_predictions(args.predictions)], ignore_index=True)
    pred = attach_actual(pred, grid, keys)
    models = list(dict.fromkeys(list(pred.model.unique())))
    n_rows = pred.groupby(["model", "seed"]).size().iloc[0]
    print(f"  scoring {len(models)} models on {n_rows:,} identical rows per seed")

    pred["hour"] = pred.slot % 96 // 4
    per_seed = pred.groupby(["model", "seed", "horizon"]).apply(scores, include_groups=False).reset_index()
    overall = per_seed.groupby(["model", "horizon"]).agg(
        MAE=("MAE", "mean"), MAE_sd=("MAE", "std"), RMSE=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
        WAPE=("WAPE", "mean"), WAPE_sd=("WAPE", "std"), seeds=("seed", "nunique")).reset_index()
    overall.to_csv(os.path.join(out, "exp3_overall.csv"), index=False)
    pred = pred[pred.seed == pred.groupby("model").seed.transform("min")]   # first seed from here on
    by_hour = pred.groupby(["model", "horizon", "hour"]).apply(scores, include_groups=False).reset_index()
    by_site = pred.groupby(["model", "horizon", "site"]).apply(scores, include_groups=False).reset_index()
    by_hour.to_csv(os.path.join(out, "exp3_error_by_hour.csv"), index=False)
    by_site.to_csv(os.path.join(out, "exp3_error_by_site.csv"), index=False)

    # best model at horizon 1 = lowest MAE (excluding nothing; baselines compete too)
    o1 = overall[overall.horizon == 1].sort_values("MAE")
    best = o1.model.iloc[0]

    ps.setup()
    plt = ps.plt
    # fig: MAE by hour, horizon 1
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for k, m in enumerate(models[:8]):
        g = by_hour[(by_hour.model == m) & (by_hour.horizon == 1)]
        ax.plot(g.hour, g.MAE, color=ps.SERIES[k], label=m, marker="o", markersize=3)
    ax.set(xlabel="Hour of the predicted interval", ylabel="MAE (cars per 15 min)", xlim=(0, 23))
    ax.set_xticks(range(0, 24, 3))
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Prediction error by time of day, test week, next 15 minutes")
    fig.savefig(os.path.join(out, "fig_exp3_mae_by_hour.png"))
    plt.close(fig)

    # fig: WAPE site x hour for the best model
    g = pred[(pred.model == best) & (pred.horizon == 1)]
    tab = g.assign(ae=(g.prediction - g.actual).abs()).groupby(["site", "hour"]).agg(ae=("ae", "sum"), a=("actual", "sum"))
    w = (tab.ae / tab.a * 100).unstack("hour")
    order = by_site[(by_site.model == best) & (by_site.horizon == 1)].sort_values("WAPE").site
    w = w.loc[order]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(w.clip(upper=60).to_numpy(), aspect="auto", cmap=ps.BLUES, vmin=0, vmax=60, interpolation="nearest")
    ax.set_yticks(range(len(w)), [str(s) for s in w.index], fontsize=7)
    ax.set_xticks(range(0, 24, 3), [str(h) for h in range(0, 24, 3)])
    ax.set_xlabel("Hour of day")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("WAPE % (capped at 60)")
    ax.set_title(f"Error by site and hour, {best}, next 15 minutes (sites sorted best to worst)")
    fig.savefig(os.path.join(out, "fig_exp3_wape_site_hour.png"))
    plt.close(fig)

    # route regret
    pairs = C.od_pairs()
    reg = route_regret(models + ["free_flow"], pred, grid, keys, pairs)
    reg.to_csv(os.path.join(out, "exp3_route_regret.csv.gz"), index=False)
    reg["hour"] = reg.slot % 96 // 4
    rs = reg.groupby("model").agg(mean_regret_s=("regret", lambda x: x.mean() * 60),
                                  p95_regret_s=("regret", lambda x: x.quantile(0.95) * 60),
                                  max_regret_min=("regret", "max"), same_route=("same", "mean"))
    rs.to_csv(os.path.join(out, "exp3_route_regret.csv"))
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for k, m in enumerate(models[:7] + ["free_flow"]):
        g = reg[reg.model == m].groupby("hour").regret.mean() * 60
        ax.plot(g.index, g.values, color=ps.TEXT2 if m == "free_flow" else ps.SERIES[k], label=m,
                linestyle=":" if m == "free_flow" else "-", marker="o", markersize=3)
    ax.set(xlabel="Departure hour", ylabel="Mean extra seconds per trip")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Cost of prediction error in route choice, test week (21 trips per departure)")
    fig.savefig(os.path.join(out, "fig_exp3_regret_by_hour.png"))
    plt.close(fig)

    # summary
    lines = ["# Experiment 3: prediction error by hour and site, and its cost in route choice", "",
             f"Test week 25-31 Oct; {n_rows // len(HORIZONS):,} identical detector-intervals "
             "per model, seed and horizon (intervals with a real reading). Neural models: mean +/- standard "
             "deviation over seeds; breakdowns below use seed 0.", "",
             "| Model | Horizon | Seeds | MAE | RMSE | WAPE % |", "|---|---|---|---|---|---|"]

    def pm(m, sd, nd):
        return f"{m:.{nd}f}" + ("" if pd.isna(sd) else f" +/- {sd:.{nd}f}")
    for r in overall.sort_values(["horizon", "MAE"]).itertuples():
        lines.append(f"| {r.model} | {'15 min' if r.horizon == 1 else '1 hour'} | {r.seeds} | {pm(r.MAE, r.MAE_sd, 3)} | "
                     f"{pm(r.RMSE, r.RMSE_sd, 3)} | {pm(r.WAPE, r.WAPE_sd, 2)} |")
    h1 = by_hour[(by_hour.model == best) & (by_hour.horizon == 1)].set_index("hour")
    s1 = by_site[(by_site.model == best) & (by_site.horizon == 1)].sort_values("WAPE")
    lines += ["", f"Best at 15 minutes: **{best}**.",
              f"- By hour ({best}): highest MAE at {h1.MAE.idxmax()}:00 ({h1.MAE.max():.1f}), lowest at "
              f"{h1.MAE.idxmin()}:00 ({h1.MAE.min():.1f}). Highest WAPE at {h1.WAPE.idxmax()}:00 ({h1.WAPE.max():.0f}%): "
              "small night counts make percentage error large even when absolute error is tiny.",
              f"- By site ({best}): best {', '.join(f'{r.site} ({r.WAPE:.1f}%)' for r in s1.head(3).itertuples())}; "
              f"worst {', '.join(f'{r.site} ({r.WAPE:.1f}%)' for r in s1.tail(3).itertuples())}.",
              "", "## Route cost of prediction error (average approach at the starting intersection, top-1 route)", "",
              "| Model | Same route as with actual counts | Mean extra time per trip | 95th percentile | Worst case |",
              "|---|---|---|---|---|"]
    for m, r in rs.sort_values("mean_regret_s").iterrows():
        lines.append(f"| {m} | {r.same_route * 100:.1f}% | {r.mean_regret_s:.1f} s | {r.p95_regret_s:.1f} s | "
                     f"{r.max_regret_min:.2f} min |")
    lines.append(f"\nMean true best trip: {reg.true_best.mean():.2f} min.")
    with open(os.path.join(out, "exp3_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
