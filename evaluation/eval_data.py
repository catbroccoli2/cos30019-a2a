"""Data tables used by the model comparison.

load_counts() is a TEMPORARY loader. When the team loader is merged, make it
return the same table (see its docstring) and nothing else needs to change.
"""
import numpy as np
import pandas as pd

SLOTS_PER_DAY = 96                      # 15-minute intervals in one day
FIRST_DAY = pd.Timestamp("2006-10-01")
DAYS = 31
LOOKBACK = 12                           # past counts given to a model (3 hours)
HORIZONS = {1: "15 minutes", 4: "1 hour"}   # intervals ahead of the last count
SPLITS = {"train": (1, 20), "val": (21, 24), "test": (25, 31)}  # days of October
LAG_COLUMNS = [f"lag{i}" for i in range(LOOKBACK)]  # lag0 is the latest count


def load_counts(path):
    """Read the VicRoads file into one row per interval, one column per detector.

    Columns are (site, approach) pairs, where approach is the detector's
    "HF VicRoads Internal" number. The location name is not unique: site 4335
    has two detectors with the same name. Days removed from the file stay NaN.
    """
    raw = pd.read_excel(path, sheet_name="Data", header=1).copy()  # defragment
    raw = raw.assign(
        site=raw["SCATS Number"].astype(int),
        approach=raw["HF VicRoads Internal"].astype(int),
        day=(pd.to_datetime(raw["Date"]).dt.normalize() - FIRST_DAY).dt.days,
    )
    if raw.duplicated(["site", "approach", "day"]).any():
        raise ValueError("Two rows describe the same detector and day.")

    value_columns = [f"V{i:02d}" for i in range(SLOTS_PER_DAY)]
    columns = {}
    for key, rows in raw.groupby(["site", "approach"]):
        grid = np.full((DAYS, SLOTS_PER_DAY), np.nan)
        grid[rows["day"].to_numpy()] = rows[value_columns].to_numpy(dtype=float)
        columns[key] = grid.ravel()

    times = pd.date_range(FIRST_DAY, periods=DAYS * SLOTS_PER_DAY, freq="15min")
    table = pd.DataFrame(columns, index=times)
    table.columns.names = ["site", "approach"]
    return table


def days_mask(times, split):
    """True for the timestamps that fall inside the named split."""
    first, last = SPLITS[split]
    return np.asarray((times.day >= first) & (times.day <= last))


def _delayed(values, steps):
    """Move every column down by `steps` rows, so row t holds the value at t-steps."""
    result = np.full_like(values, np.nan)
    result[steps:] = values[:len(values) - steps]
    return result


def weekday_average(counts):
    """Average training-day count for each detector, weekday and time of day."""
    train = counts[days_mask(counts.index, "train")]
    keys = [train.index.dayofweek, train.index.hour * 4 + train.index.minute // 15]
    means = train.groupby(keys).mean()
    wanted = pd.MultiIndex.from_arrays(
        [counts.index.dayofweek,
         counts.index.hour * 4 + counts.index.minute // 15])
    return means.reindex(wanted).to_numpy()


def make_rows(counts, horizon, split):
    """Build one row per (target time, detector) for a forecast `horizon` ahead.

    The row's lags end `horizon` intervals before the target time, so nothing
    measured after the forecast is made can leak into the inputs. Rows with a
    missing target or a missing lag are dropped. The baseline columns
    `yesterday` and `average` may still be NaN.
    """
    values = counts.to_numpy(dtype=float)
    n_times, n_detectors = values.shape
    sites = counts.columns.get_level_values("site").to_numpy()
    approaches = counts.columns.get_level_values("approach").to_numpy()
    site_codes = np.unique(sites, return_inverse=True)[1]
    times = counts.index
    slots = np.asarray(times.hour * 4 + times.minute // 15)

    layers = {"actual": values}
    for i, name in enumerate(LAG_COLUMNS):
        layers[name] = _delayed(values, horizon + i)
    layers["yesterday"] = _delayed(values, SLOTS_PER_DAY)
    layers["average"] = weekday_average(counts)

    keep = days_mask(times, split)[:, None] & np.isfinite(values)
    for name in LAG_COLUMNS:
        keep &= np.isfinite(layers[name])
    time_index, detector = np.nonzero(keep)

    rows = pd.DataFrame({name: layer[time_index, detector]
                         for name, layer in layers.items()})
    rows["time"] = times[time_index]
    rows["slot"] = slots[time_index]
    rows["weekday"] = np.asarray(times.dayofweek)[time_index]
    rows["site"] = sites[detector]
    rows["approach"] = approaches[detector]
    rows["site_code"] = site_codes[detector]
    rows["detector_code"] = np.arange(n_detectors)[detector]
    return rows


def scoring_rows(counts, horizon, split):
    """Rows that every model can answer, so that all are scored on the same set."""
    rows = make_rows(counts, horizon, split)
    return rows.dropna(subset=["yesterday", "average"]).reset_index(drop=True)
