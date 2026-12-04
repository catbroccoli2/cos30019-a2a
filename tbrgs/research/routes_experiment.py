"""Research experiments 1 and 2: flow definitions at the starting intersection, and how the
best five routes change through the day.

    python -m tbrgs.research.routes_experiment

The tutor's answer: travel time follows the conversion document, so the flow of link A -> B is
taken at the starting intersection A; above 1,500 cars/h, average the approaches first and only
then cap. Three readings of "flow at A" are compared (common.DEFINITIONS):
    A_site      all of A's detectors summed
    A_average   A's sum divided by its number of detectors  (the router's default)
    A_approach  the one detector at A on the link's road (edges.csv from_approach)

The OBSERVED counts are used as if they were perfect predictions, so these experiments test the
travel-time model itself; experiment 3 adds model error back in.

Experiment 1: for each definition, over the test week (25-31 Oct): share of links still above
capacity, mean link speed by hour, and agreement of the best route / top-5 set with the default.
Experiment 2: the top-5 routes of 21 origin-destination pairs every 15 minutes (06:00-21:45) of
every test day: how often the top-5 set changes, how many different best routes a pair has in a
day, and how far the best time moves; plus the example 2000 -> 3002 on a weekday and a Sunday.

Outputs in tbrgs/research/outputs/: exp1_flow_definitions.csv.gz, exp1_speed_by_hour.csv,
exp2_routes_2000_3002.csv, exp2_route_changes.csv, exp12_summary.md, fig_exp1_speed_by_hour.png,
fig_exp2_2000_3002_through_day.png, fig_exp2_best_time_by_definition.png
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from .. import plotstyle as ps
from ..data import scats
from . import common as C

TEST_DAYS = range(25, 32)
DAY_SLOTS = range(24, 88)          # departures 06:00 to 21:45
EXAMPLE = (2000, 3002)
COLORS = {d: ps.SERIES[i] for i, d in enumerate(C.DEFINITIONS)}


def _slots(days=TEST_DAYS, tods=DAY_SLOTS):
    return [(d - 1) * 96 + t for d in days for t in tods]


def _route(path) -> str:
    return "-".join(map(str, path))


def run_routing(lf: C.LinkFlows, pairs) -> pd.DataFrame:
    """Top-5 routes for every definition, departure and pair; one row per (definition, slot, pair)."""
    rows = []
    for s in _slots():
        graphs = {d: C.graph_with(lf.edges, lf.minutes(d, s)) for d in C.DEFINITIONS}
        for od in pairs:
            res = {d: C.top_k(graphs[d], *od) for d in C.DEFINITIONS}
            ref = res[C.REFERENCE]
            ref_set = {p for _, p in ref}
            for d in C.DEFINITIONS:
                mine = res[d]
                mine_set = {p for _, p in mine}
                rows.append(dict(
                    definition=d, slot=s, day=s // 96 + 1, origin=od[0], dest=od[1],
                    best_route=_route(mine[0][1]), top5="|".join(sorted(_route(p) for p in mine_set)),
                    best_minutes=mine[0][0], fifth_minutes=mine[-1][0],
                    best_same=mine[0][1] == ref[0][1],
                    top5_jaccard=len(mine_set & ref_set) / len(mine_set | ref_set),
                    # this definition's best route, timed with the default definition
                    extra_vs_default=C.path_cost(graphs[C.REFERENCE], mine[0][1]) - ref[0][0]))
    return pd.DataFrame(rows)


def experiment1(lf: C.LinkFlows, df: pd.DataFrame, out: str):
    hours = np.arange(scats.N_SLOTS) % 96 // 4
    days = np.arange(scats.N_SLOTS) // 96 + 1
    in_test = np.isin(days, list(TEST_DAYS))
    daytime = np.isin(hours, range(6, 22))
    speed_rows, cap, cap_n = [], {}, {}
    for d in C.DEFINITIONS:
        f = lf.flow[d][:, in_test]
        over = f[:, daytime[in_test]] > C.CAPACITY
        cap[d], cap_n[d] = float(over.mean() * 100), int(over.sum())
        sp = C.speed_from_flow(f)
        for h in range(24):
            speed_rows.append(dict(definition=d, hour=h, mean_speed=float(sp[:, hours[in_test] == h].mean())))
    speed = pd.DataFrame(speed_rows)
    speed.to_csv(os.path.join(out, "exp1_speed_by_hour.csv"), index=False)

    summ = df.groupby("definition").agg(
        best_same=("best_same", "mean"), jaccard=("top5_jaccard", "mean"),
        best_min=("best_minutes", "mean"), extra=("extra_vs_default", "mean"),
        extra_max=("extra_vs_default", "max")).reindex(C.DEFINITIONS)
    summ["cap_pct"], summ["cap_n"] = [cap[d] for d in C.DEFINITIONS], [cap_n[d] for d in C.DEFINITIONS]

    # all links of the chosen route at capacity (only meaningful for summed flow)
    idx = {(a, b): i for i, (a, b) in enumerate(zip(lf.edges.from_site, lf.edges.to_site))}
    allcap = {}
    for d in C.DEFINITIONS:
        sub = df[df.definition == d]
        flags = []
        for r in sub.itertuples():
            p = list(map(int, r.best_route.split("-")))
            flags.append(bool((lf.flow[d][[idx[(u, v)] for u, v in zip(p, p[1:])], r.slot] >= C.CAPACITY).all()))
        allcap[d] = pd.Series(flags, index=(sub.slot % 96 // 4).to_numpy())
    summ["allcap_pct"] = [allcap[d].mean() * 100 for d in C.DEFINITIONS]

    ps.setup()
    plt = ps.plt
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for d in C.DEFINITIONS:
        g = speed[speed.definition == d]
        ax.plot(g.hour, g.mean_speed, color=COLORS[d], label=C.DEF_LABEL[d])
    ax.axhline(32, color=ps.TEXT2, linewidth=0.8, linestyle=":")
    ax.text(23, 32.6, "32 km/h at capacity", fontsize=8, color=ps.TEXT2, ha="right")
    ax.set(xlabel="Hour of day", ylabel="Mean link speed (km/h)", ylim=(28, 62), xlim=(0, 23))
    ax.set_xticks(range(0, 24, 3))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8, ncol=3)
    ax.set_title("Link speed under each reading of 'flow at the starting intersection', 25-31 Oct")
    fig.savefig(os.path.join(out, "fig_exp1_speed_by_hour.png"))
    plt.close(fig)
    return summ, allcap


def experiment2(lf: C.LinkFlows, df: pd.DataFrame, out: str):
    # how the top-5 routes change through each day, per definition
    df = df.sort_values(["definition", "origin", "dest", "slot"])
    prev = df.groupby(["definition", "origin", "dest", "day"]).top5.shift()
    prev_best = df.groupby(["definition", "origin", "dest", "day"]).best_route.shift()
    df = df.assign(top5_changed=(df.top5 != prev) & prev.notna(),
                   best_changed=(df.best_route != prev_best) & prev_best.notna())
    per_day = df.groupby(["definition", "origin", "dest", "day"]).agg(
        n_best=("best_route", "nunique"), n_top5=("top5", "nunique"),
        best_switches=("best_changed", "sum"), top5_switches=("top5_changed", "sum"),
        lo=("best_minutes", "min"), hi=("best_minutes", "max")).reset_index()
    per_day["swing_pct"] = (per_day.hi - per_day.lo) / per_day.lo * 100
    per_day.to_csv(os.path.join(out, "exp2_route_changes.csv"), index=False)
    changes = df.groupby("definition").agg(top5_changed=("top5_changed", "mean"),
                                           best_changed=("best_changed", "mean"))
    by_def = per_day.groupby("definition").agg(
        n_best_med=("n_best", "median"), n_best_max=("n_best", "max"),
        multi_best=("n_best", lambda x: (x > 1).mean() * 100),
        n_top5_med=("n_top5", "median"), swing_med=("swing_pct", "median"),
        swing_p90=("swing_pct", lambda x: x.quantile(0.9))).join(changes).reindex(C.DEFINITIONS)

    # example pair, all definitions, Tue 31 and Sun 29 Oct
    rows = []
    for day in (31, 29):
        for t in DAY_SLOTS:
            s = (day - 1) * 96 + t
            for d in C.DEFINITIONS:
                g = C.graph_with(lf.edges, lf.minutes(d, s))
                for rank, (m, p) in enumerate(C.top_k(g, *EXAMPLE), 1):
                    rows.append(dict(day=day, time=C.hhmm(s), slot=s, definition=d, rank=rank,
                                     minutes=round(m, 3), route=" - ".join(map(str, p))))
    ex = pd.DataFrame(rows)
    ex.to_csv(os.path.join(out, "exp2_routes_2000_3002.csv"), index=False)

    ps.setup()
    plt = ps.plt
    # figure: top-5 routes of the example under the default definition
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), sharey=True)
    e_all = ex[ex.definition == C.REFERENCE]
    best_counts = e_all[e_all["rank"] == 1].route.value_counts()
    order = list(best_counts.index) + [r for r in e_all.route.value_counts().index if r not in best_counts.index]
    shown = order[:4]
    for ax, day, name in [(axes[0], 31, "Tuesday 31 Oct"), (axes[1], 29, "Sunday 29 Oct")]:
        e = e_all[e_all.day == day]
        x = (e.slot % 96) / 4
        for k, r in enumerate(shown):
            sel = (e.route == r).to_numpy()
            ax.plot(x[sel], e.minutes[sel], ".", markersize=3.5, color=ps.SERIES[k], label=f"Route {chr(65 + k)}")
        rest = (~e.route.isin(shown)).to_numpy()
        ax.plot(x[rest], e.minutes[rest], ".", markersize=3, color=ps.TEXT2, alpha=0.45, label="Other routes")
        ax.set(title=name, xlabel="Departure (hour)", xlim=(6, 22))
        ax.set_xticks(range(6, 23, 4))
    axes[0].set_ylabel("Travel time of each top-5 route (min)")
    axes[1].legend(fontsize=7, loc="upper right")
    fig.suptitle("Top-5 routes 2000 -> 3002 through the day (average approach at A)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_exp2_2000_3002_through_day.png"))
    plt.close(fig)
    legend = {f"Route {chr(65 + k)}": r for k, r in enumerate(shown)}

    # figure: best time of the example under each definition, Tuesday
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    for d in C.DEFINITIONS:
        e = ex[(ex.day == 31) & (ex.definition == d) & (ex["rank"] == 1)]
        ax.plot((e.slot % 96) / 4, e.minutes, color=COLORS[d], label=C.DEF_LABEL[d])
    ax.set(xlabel="Departure (hour)", ylabel="Best travel time (min)", xlim=(6, 22))
    ax.set_xticks(range(6, 23, 2))
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    ax.set_title("Best trip 2000 -> 3002 on Tuesday 31 Oct under each flow definition")
    fig.savefig(os.path.join(out, "fig_exp2_best_time_by_definition.png"))
    plt.close(fig)
    return by_def, ex, legend


def main():
    out = C.ensure_out()
    print("Building link flows from the observed counts ...")
    lf = C.LinkFlows()
    pairs = C.od_pairs()
    t0 = time.perf_counter()
    df = run_routing(lf, pairs)
    df.to_csv(os.path.join(out, "exp1_flow_definitions.csv.gz"), index=False)
    print(f"  {len(_slots())} departures x {len(pairs)} pairs x {len(C.DEFINITIONS)} definitions "
          f"in {time.perf_counter() - t0:.0f}s")
    summ, allcap = experiment1(lf, df, out)
    by_def, ex, legend = experiment2(lf, df, out)

    L = ["# Experiments 1-2: flow at the starting intersection, and routes through the day", "",
         f"Observed counts used as perfect predictions. Test week 25-31 Oct, departures every 15 min "
         f"06:00-21:45 ({len(_slots())} departures), {len(pairs)} origin-destination pairs "
         "(2000 -> 3002 plus 20 random pairs at least 3 km apart, seed 7), top-5 loop-free routes. "
         f"Default definition: {C.DEF_LABEL[C.REFERENCE]}.", "",
         "## Experiment 1: which flow at A sets the travel time", "",
         "| Definition | Link-slots above 1,500/h (06-22h) | Departures with every route link at capacity "
         "| Same best route as default | Top-5 overlap | Mean best trip | Extra min if its route is driven (mean / max) |",
         "|---|---|---|---|---|---|---|"]
    for d, r in summ.iterrows():
        L.append(f"| {C.DEF_LABEL[d]} | {r.cap_pct:.2f}% ({int(r.cap_n):,}) | {r.allcap_pct:.1f}% | {r.best_same * 100:.1f}% | "
                 f"{r.jaccard:.2f} | {r.best_min:.2f} min | {max(r.extra, 0.0):.3f} / {r.extra_max:.2f} |")
    pk = allcap["A_site"].groupby(level=0).mean()
    L += ["", f"Summed at A: every link of the chosen route is at capacity at peak hour {pk.idxmax()}:00 in "
          f"{pk.max() * 100:.0f}% of departures.", "",
          "## Experiment 2: how the top-5 routes change through the day", "",
          "| Definition | Top-5 set changes from one departure to the next | Best route changes | "
          "Different best routes per pair-day (median / max) | Pair-days with >1 best route | "
          "Different top-5 sets per pair-day (median) | Best time swing in a day (median / 90th pct) |",
          "|---|---|---|---|---|---|---|"]
    for d, r in by_def.iterrows():
        L.append(f"| {C.DEF_LABEL[d]} | {r.top5_changed * 100:.1f}% | {r.best_changed * 100:.1f}% | "
                 f"{r.n_best_med:.0f} / {r.n_best_max:.0f} | {r.multi_best:.0f}% | {r.n_top5_med:.0f} | "
                 f"{r.swing_med:.1f}% / {r.swing_p90:.1f}% |")
    L += ["", "Example 2000 -> 3002:"]
    for day in (31, 29):
        for d in C.DEFINITIONS:
            e = ex[(ex.day == day) & (ex.definition == d) & (ex["rank"] == 1)]
            L.append(f"- {'Tue 31' if day == 31 else 'Sun 29'} Oct, {C.DEF_LABEL[d]}: {e.route.nunique()} best route(s); "
                     f"best {e.minutes.min():.2f}-{e.minutes.max():.2f} min (fastest {e.loc[e.minutes.idxmin(), 'time']}, "
                     f"slowest {e.loc[e.minutes.idxmax(), 'time']})")
    L += ["", "Routes in fig_exp2_2000_3002_through_day.png:"] + [f"- {k}: {v}" for k, v in legend.items()]
    with open(os.path.join(out, "exp12_summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
