"""Data summary for the report's data section (COS30019 A2B, Mahesh).

    python -m tbrgs.data.summary

Writes to tbrgs/data/summary/:
    data_summary.md            the numbers quoted in the report
    fig_daily_profile.png      average 15-minute count by time of day: weekday, Saturday, Sunday
    fig_daily_totals.png       total cars per day across all detectors, with the split marked
    fig_availability.png       share of readings present, site x day (shows removed days)
    fig_flow_vs_capacity.png   hourly flow per detector vs per site against the 1,500 veh/h capacity
"""
import os

import numpy as np
import pandas as pd

from .. import plotstyle as ps
from . import scats, windows

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "summary")
CAPACITY = 1500


def main():
    os.makedirs(OUT, exist_ok=True)
    ps.setup()
    plt = ps.plt
    counts = scats.load_counts()
    grid, keys = scats.to_grid(counts, "approach")
    sgrid, skeys = scats.to_grid(counts, "site")
    q = scats.quality_report(counts)

    days = np.arange(scats.N_SLOTS) // 96
    tod = np.arange(scats.N_SLOTS) % 96
    dates = scats.START + pd.to_timedelta(np.arange(31), unit="D")
    wday = dates.day_of_week.to_numpy()[days]

    # ---- daily totals (sum over detectors; a day counts only detectors present that day)
    daily = np.array([np.nansum(grid[:, days == d]) for d in range(31)])
    present = np.array([np.mean(~np.isnan(grid[:, days == d])) for d in range(31)])
    per_kind = {"Weekday": daily[dates.day_of_week < 5], "Saturday": daily[dates.day_of_week == 5],
                "Sunday": daily[dates.day_of_week == 6]}

    fig, ax = plt.subplots(figsize=(7.5, 3))
    split_col = {"train": ps.SERIES[0], "val": ps.SERIES[1], "test": ps.SERIES[2]}
    for d in range(31):
        sp = windows.split_of_day(d + 1)
        ax.bar(d + 1, daily[d] / 1e6, width=0.8, color=split_col[sp])
    ax.set(xlabel="Day of October 2006", ylabel="Million cars (all detectors)", xlim=(0.3, 31.7), ylim=(0, 1.9))
    ax.set_xticks(range(1, 32, 2))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=split_col[s], label=l) for s, l in
                       [("train", "Train (1-20)"), ("val", "Validation (21-24)"), ("test", "Test (25-31)")]],
              loc="upper center", ncol=3, fontsize=8)
    ax.set_title("Daily traffic across the 140 detectors, coloured by data split")
    fig.savefig(os.path.join(OUT, "fig_daily_totals.png"))
    plt.close(fig)

    # ---- time-of-day profile (mean over detectors and days of that kind)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    hours = np.arange(96) / 4
    for k, (name, sel) in enumerate([("Weekday", wday < 5), ("Saturday", wday == 5), ("Sunday", wday == 6)]):
        prof = np.array([np.nanmean(grid[:, sel & (tod == t)]) for t in range(96)])
        ax.plot(hours, prof, color=ps.SERIES[k], label=name)
    ax.set(xlabel="Time of day (hour)", ylabel="Cars per 15 min per detector", xlim=(0, 24))
    ax.set_xticks(range(0, 25, 3))
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Average 15-minute count by time of day")
    fig.savefig(os.path.join(OUT, "fig_daily_profile.png"))
    plt.close(fig)

    # ---- availability heatmap
    sites = sorted({k[0] for k in keys})
    avail = np.array([[np.mean(~np.isnan(grid[[i for i, k in enumerate(keys) if k[0] == s]][:, days == d]))
                       for d in range(31)] for s in sites])
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(avail * 100, aspect="auto", cmap=ps.BLUES, vmin=0, vmax=100, interpolation="nearest")
    ax.set_yticks(range(len(sites)), [str(s) for s in sites], fontsize=7)
    ax.set_xticks(range(0, 31, 2), [str(d) for d in range(1, 32, 2)])
    ax.set_xlabel("Day of October 2006")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("% of the site's readings present")
    ax.set_title("Data availability by site and day (white = day removed by VicRoads)")
    fig.savefig(os.path.join(OUT, "fig_availability.png"))
    plt.close(fig)

    # ---- hourly flow vs capacity
    det_h = grid[~np.isnan(grid)] * 4
    site_h = sgrid[~np.isnan(sgrid)] * 4
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3), sharey=False)
    for ax, vals, name, col in [(axes[0], det_h, "One detector (approach)", ps.SERIES[0]),
                                (axes[1], site_h, "Whole site (sum of approaches)", ps.SERIES[1])]:
        ax.hist(vals, bins=60, color=col, edgecolor="white", linewidth=0.4)
        ax.axvline(CAPACITY, color=ps.TEXT, linewidth=1, linestyle="--")
        share = np.mean(vals > CAPACITY) * 100
        ax.text(CAPACITY, ax.get_ylim()[1] * 0.92, f"  capacity 1,500\n  {share:.1f}% above",
                fontsize=8, va="top")
        ax.set(title=name, xlabel="Cars per hour (15-min count x 4)", ylabel="Readings")
    fig.suptitle("Hourly flow against the formula's capacity", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_flow_vs_capacity.png"))
    plt.close(fig)

    # ---- numbers
    zeros_night = int(((grid == 0) & ((tod < 24) | (tod >= 84))[None, :]).sum())
    app = scats.load_approaches()
    short = app[app["days"] < 31].sort_values(["site", "days"])
    lines = [
        "# Data summary (generated by `python -m tbrgs.data.summary`)", "",
        f"- Sites: {q['sites']}; detectors (site, approach): {q['detectors']}; detector-days: {q['detector_days']:,}",
        f"- Readings present: {q['readings']:,}; missing because whole days were removed: {q['missing_readings']:,} "
        f"({q['missing_readings'] / (q['readings'] + q['missing_readings']) * 100:.1f}%)",
        f"- Blank cells inside the sheet: 0. Largest single 15-minute count: {q['max_count']:.0f}",
        f"- Exact zeros: {q['zero_readings']:,}, of which {zeros_night:,} at night (21:00-06:00); "
        f"{q['suspect_zero_readings']} sit in daytime runs of 2 h or more on busy detectors (suspected sensor faults)",
        f"- Sites with removed days: {', '.join(map(str, q['sites_with_removed_days']))}",
        f"- Sites with one detector: {', '.join(map(str, q['single_detector_sites']))}. "
        "Site 4335 has two different detectors (5485 and 15722) with the same location name.",
        "- Detector numbers are not unique across sites: -1 at 2846, 4051, 4821 and 5485 at 4321, 4335. "
        "Key every detector by (site, approach).",
        f"- Repaired coordinate: site 4266 AUBURN_RD N of BURWOOD_RD was (0, 0); set to "
        f"({q['repaired_coordinates'][0]['lat']:.5f}, {q['repaired_coordinates'][0]['lon']:.5f}) by reflecting "
        "AUBURN_RD S through the centre of the site's other detectors.",
        "",
        "## Daily traffic (sum over all detectors present)",
        f"- Weekday mean {per_kind['Weekday'].mean() / 1e6:.2f} M (range {per_kind['Weekday'].min() / 1e6:.2f}-"
        f"{per_kind['Weekday'].max() / 1e6:.2f} M); Saturday mean {per_kind['Saturday'].mean() / 1e6:.2f} M; "
        f"Sunday mean {per_kind['Sunday'].mean() / 1e6:.2f} M",
        f"- Lowest day: {dates[daily.argmin()]:%a %d Oct} ({daily.min() / 1e6:.2f} M, "
        f"{present[daily.argmin()] * 100:.0f}% of readings present)",
        "",
        "## Flow against capacity (1,500 cars/h)",
        f"- One detector: {np.mean(det_h > CAPACITY) * 100:.1f}% of hourly readings above 1,500 "
        f"(99th percentile {np.percentile(det_h, 99):.0f} cars/h)",
        f"- Whole site summed: {np.mean(site_h > CAPACITY) * 100:.1f}% above 1,500 "
        f"(median {np.median(site_h):.0f}, 99th percentile {np.percentile(site_h, 99):.0f} cars/h)",
        "",
        "## Split (by target day)",
    ]
    tr = windows.make_windows("train")
    for sp in ("train", "val", "test"):
        ds = tr if sp == "train" else windows.make_windows(sp, scaler=tr.scaler, grid=None)
        a, b = windows.SPLITS[sp]
        lines.append(f"- {sp}: days {a}-{b}, {len(ds.y):,} windows (lookback 12, horizons 1 and 4, detector level)")
    lines += ["", "## Detectors with fewer than 31 days", "",
              "| site | approach | location | days |", "|---|---|---|---|"]
    lines += [f"| {r.site} | {r.approach} | {r.location} | {r.days} |" for r in short.itertuples()]
    with open(os.path.join(OUT, "data_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:22]))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
