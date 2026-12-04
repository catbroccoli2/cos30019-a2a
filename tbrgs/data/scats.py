"""Data processing for the VicRoads SCATS October 2006 file (COS30019 A2B, Mahesh).

Everything the rest of TBRGS needs from the raw .xls file goes through this module:

    load_counts()      long table: site, approach, location, time, count   (one row per 15 min)
    load_approaches()  one row per detector: site, approach, road, direction, lat, lon, days
    load_sites()       one row per SCATS site: name, corrected lat/lon, number of approaches
    load_flows()       wide table (time x detector, or time x site) for one or many sites
    to_grid()          detectors x 2,976 slots numpy grid with NaN for missing readings
    quality_report()   missing days, zero readings and suspected sensor failures

Conventions (agreed with Ramy and Faisal; same as lstm_gru.load_counts):
  * `approach` is the "HF VicRoads Internal" detector number. It is NOT unique on its own:
    -1 is used at sites 2846, 4051 and 4821, and 5485 at sites 4321 and 4335. Always key a
    detector by the pair (site, approach).
  * `time` is the START of the 15-minute interval: column V00 of 2006-10-05 is
    2006-10-05 00:00 to 00:15 (the sheet's "Start Time" header row says the same).
  * `count` is cars in that 15-minute interval. Multiply by 4 for cars per hour.
  * Days that VicRoads removed for poor quality are absent from the long table and are NaN
    in the grid / wide tables. Nothing is filled in here; filling is a modelling choice.

The first call parses the .xls (about 10 s) and writes a cache to data/processed/; later calls
read the cache (well under a second). Delete the processed folder to rebuild.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def _find_raw() -> str:
    """The SCATS .xls: $TBRGS_DATA if set, else the first file found among the usual places
    (tbrgs/data/raw/, the repo root as data.xls like Ramy's script, evaluation/data.xls like
    Faisal's). Falls back to tbrgs/data/raw/Scats_Data_October_2006.xls."""
    names = [os.environ.get("TBRGS_DATA", ""),
             os.path.join(HERE, "raw", "Scats_Data_October_2006.xls"),
             os.path.join(REPO, "Scats_Data_October_2006.xls"),
             os.path.join(REPO, "data.xls"),
             os.path.join(REPO, "evaluation", "data.xls")]
    for n in names:
        if n and os.path.exists(n):
            return n
    return names[1]


RAW_XLS = _find_raw()
LISTING_XLS = os.path.join(HERE, "raw", "SCATSSiteListingSpreadsheet_VicRoads.xls")
PROCESSED = os.path.join(HERE, "processed")

START = pd.Timestamp("2006-10-01")
STEPS_PER_DAY = 96
N_DAYS = 31
N_SLOTS = STEPS_PER_DAY * N_DAYS          # 2,976 fifteen-minute slots in October 2006
VCOLS = [f"V{k:02d}" for k in range(STEPS_PER_DAY)]

# Rough box around greater Melbourne; coordinates outside it are treated as errors.
LAT_RANGE = (-38.5, -37.4)
LON_RANGE = (144.4, 145.6)

_LOC_RE = re.compile(r"^(?P<road>.+?)\s+(?P<dir>NE|NW|SE|SW|N|S|E|W)\s+of\s+(?P<cross>.+)$", re.I)


# --------------------------------------------------------------------------- raw file
def _find_header_row(path: str, sheet: str) -> int:
    raw = pd.read_excel(path, sheet_name=sheet, header=None, nrows=10)
    for r in range(len(raw)):
        if raw.iloc[r].astype(str).str.strip().eq("SCATS Number").any():
            return r
    raise ValueError(f"No 'SCATS Number' header in the first 10 rows of sheet {sheet!r} in {path}")


def read_raw(path: str = RAW_XLS) -> pd.DataFrame:
    """The 'Data' sheet as given: one row per detector per day, 96 count columns.

    Only light cleaning: tidy column names, integer site/approach numbers, date without time.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"SCATS file not found: {path}. Put Scats_Data_October_2006.xls in "
                                f"{os.path.join(HERE, 'raw')} (or data.xls in the repo root), "
                                "or set TBRGS_DATA to its path")
    sheets = pd.ExcelFile(path).sheet_names
    sheet = "Data" if "Data" in sheets else sheets[0]
    df = pd.read_excel(path, sheet_name=sheet, header=_find_header_row(path, sheet))
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(subset=["SCATS Number", "Date"]).copy()
    df = df.rename(columns={"SCATS Number": "site", "HF VicRoads Internal": "approach",
                            "Location": "location", "NB_LATITUDE": "lat", "NB_LONGITUDE": "lon",
                            "CD_MELWAY": "melway"})
    df["site"] = df["site"].astype(int)
    df["approach"] = df["approach"].astype(int)
    df["location"] = df["location"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["Date"]).dt.normalize()   # sheet stores 00:15 on every row
    for c in VCOLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["site", "approach", "location", "melway", "lat", "lon", "date"] + VCOLS]


def parse_location(text: str) -> dict:
    """'BURKE_RD N of CANTERBURY_RD' -> road BURKE_RD, direction N, cross CANTERBURY_RD.

    The direction says on which side of the intersection the detector sits, so a detector
    'N of' counts cars arriving from the north (travelling south).
    """
    m = _LOC_RE.match(text.strip())
    if not m:
        return dict(road=text.strip(), direction="", cross_road="")
    return dict(road=m["road"].strip().upper(), direction=m["dir"].upper(),
                cross_road=m["cross"].strip().upper())


_DIR_VEC = {"N": (1, 0), "S": (-1, 0), "E": (0, 1), "W": (0, -1),
            "NE": (0.7071, 0.7071), "NW": (0.7071, -0.7071), "SE": (-0.7071, 0.7071), "SW": (-0.7071, -0.7071)}
_OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E", "NE": "SW", "SW": "NE", "NW": "SE", "SE": "NW"}


def _bad_coord(lat, lon) -> bool:
    return not (LAT_RANGE[0] <= lat <= LAT_RANGE[1] and LON_RANGE[0] <= lon <= LON_RANGE[1])


def repair_coordinates(app: pd.DataFrame) -> pd.DataFrame:
    """Fix detector coordinates that fall outside Melbourne (site 4266, AUBURN_RD N of BURWOOD_RD).

    In our copy of the file that detector is at (0, 0); other copies show (-28.37, 108.78). Either
    way, the fix is the same: reflect the opposite detector of the same road (AUBURN_RD S) through
    the centre of the site's good detectors, because detectors sit symmetrically around the
    intersection. If no opposite detector exists, use the site centre.
    Adds columns lat_raw, lon_raw and coord_fixed.
    """
    app = app.copy()
    app["lat_raw"], app["lon_raw"] = app["lat"], app["lon"]
    app["coord_fixed"] = False
    for i, r in app.iterrows():
        if not _bad_coord(r["lat"], r["lon"]):
            continue
        same = app[(app["site"] == r["site"]) & (app.index != i)]
        good = same[[not _bad_coord(a, b) for a, b in zip(same["lat"], same["lon"])]]
        if good.empty:
            raise ValueError(f"Site {r['site']}: no detector with a usable coordinate")
        c_lat, c_lon = good["lat"].mean(), good["lon"].mean()
        opp = good[(good["road"] == r["road"]) & (good["direction"] == _OPPOSITE.get(r["direction"], "?"))]
        if len(opp):
            lat, lon = 2 * c_lat - opp["lat"].iloc[0], 2 * c_lon - opp["lon"].iloc[0]
        else:
            lat, lon = c_lat, c_lon
        app.loc[i, ["lat", "lon", "coord_fixed"]] = [lat, lon, True]
    return app


def _site_names(path: str = LISTING_XLS) -> dict:
    """Site number -> name from the VicRoads site listing ('BURKE/CANTERBURY').

    That workbook has a defined name xlrd cannot parse, so name parsing is switched off while
    reading it. Returns {} if the file is missing or unreadable (names are then built from roads).
    """
    if not os.path.exists(path):
        return {}
    try:
        import xlrd
        import xlrd.book
        saved = xlrd.book.Book.names_epilogue
        xlrd.book.Book.names_epilogue = lambda self: None
        try:
            with open(os.devnull, "w") as quiet:
                book = xlrd.open_workbook(path, logfile=quiet)
        finally:
            xlrd.book.Book.names_epilogue = saved
        sheet = book.sheet_by_name("SCATS Site Numbers") if "SCATS Site Numbers" in book.sheet_names() \
            else book.sheet_by_index(book.nsheets - 1)
        names = {}
        for r in range(sheet.nrows):
            v = sheet.row_values(r)
            try:
                names.setdefault(int(float(v[0])), str(v[1]).strip())
            except (ValueError, TypeError, IndexError):
                continue
        return names
    except Exception:   # the listing is only cosmetic; never fail the loader because of it
        return {}


# --------------------------------------------------------------------------- build + cache
def _build(path: str) -> dict:
    raw = read_raw(path)

    # detector table
    app = (raw.groupby(["site", "approach"], as_index=False)
              .agg(location=("location", "first"), melway=("melway", "first"),
                   lat=("lat", "first"), lon=("lon", "first"), days=("date", "nunique")))
    app = pd.concat([app, pd.DataFrame([parse_location(x) for x in app["location"]])], axis=1)
    app = repair_coordinates(app)

    # long table; duplicated (site, approach, time) readings, if any, are averaged
    long = raw.melt(id_vars=["site", "approach", "location", "date"], value_vars=VCOLS,
                    var_name="v", value_name="count")
    long["time"] = long["date"] + pd.to_timedelta(long["v"].str[1:].astype(int) * 15, unit="m")
    long = (long.groupby(["site", "approach", "time"], as_index=False)
                .agg(location=("location", "first"), count=("count", "mean")))
    long = long[["site", "approach", "location", "time", "count"]].sort_values(["site", "approach", "time"])
    long = long.reset_index(drop=True)

    # site table
    names = _site_names()
    sites = (app.groupby("site")
                .agg(lat=("lat", "mean"), lon=("lon", "mean"), n_approaches=("approach", "size"),
                     days=("days", "max"), roads=("road", lambda s: "/".join(sorted(set(s)))))
                .reset_index())
    sites["name"] = [names.get(s, r) for s, r in zip(sites["site"], sites["roads"])]
    sites = sites[["site", "name", "lat", "lon", "n_approaches", "days", "roads"]]
    return dict(counts=long, approaches=app, sites=sites)


def _cache_paths():
    return {k: os.path.join(PROCESSED, f"{k}.csv.gz") for k in ("counts", "approaches", "sites")}


@lru_cache(maxsize=4)
def _tables(path: str = RAW_XLS) -> dict:
    paths = _cache_paths()
    use_cache = path == RAW_XLS and all(os.path.exists(p) for p in paths.values())
    if use_cache and os.path.getmtime(paths["counts"]) < os.path.getmtime(RAW_XLS):
        use_cache = False   # raw file is newer than the cache
    if use_cache:
        t = {k: pd.read_csv(p) for k, p in paths.items()}
        t["counts"]["time"] = pd.to_datetime(t["counts"]["time"])
        return t
    t = _build(path)
    if path == RAW_XLS:
        os.makedirs(PROCESSED, exist_ok=True)
        for k, p in paths.items():
            t[k].to_csv(p, index=False, date_format="%Y-%m-%d %H:%M:%S")
    return t


# --------------------------------------------------------------------------- public API
def load_counts(path: str = RAW_XLS) -> pd.DataFrame:
    """Long table, one row per detector per 15 minutes: site, approach, location, time, count.

    Same four key columns as lstm_gru.load_counts (site, approach, time, count), so Ramy's code
    can call this instead. Removed days are absent (not zero).
    """
    return _tables(path)["counts"].copy()


def load_approaches(path: str = RAW_XLS) -> pd.DataFrame:
    """One row per detector: site, approach, location, road, direction, cross_road, lat, lon,
    days (days with data), coord_fixed (True for the repaired 4266 detector)."""
    return _tables(path)["approaches"].copy()


def load_sites(path: str = RAW_XLS) -> pd.DataFrame:
    """One row per SCATS site: site, name, lat, lon (mean of its detectors, after repair),
    n_approaches, days, roads."""
    return _tables(path)["sites"].copy()


def slot_of(times) -> np.ndarray:
    """15-minute slot index (0 = 1 Oct 00:00, 2975 = 31 Oct 23:45) for one or many times."""
    t = pd.to_datetime(pd.Series([times] if np.isscalar(times) or isinstance(times, (str, pd.Timestamp))
                                 else list(times)))
    return ((t - START) / pd.Timedelta(minutes=15)).astype(int).to_numpy()


def time_of_slot(slots) -> pd.DatetimeIndex:
    return START + pd.to_timedelta(np.asarray(slots) * 15, unit="m")


def to_grid(counts: pd.DataFrame | None = None, level: str = "approach"):
    """Counts as a dense numpy grid over October 2006.

    level="approach": rows are detectors (site, approach); level="site": rows are sites, each the
    sum of its detectors (NaN if any detector of the site is missing at that time, so a sum is
    never silently too low).
    Returns (grid [n_rows x 2976] float, keys list).
    """
    counts = load_counts() if counts is None else counts
    slot = slot_of(counts["time"])
    if level == "approach":
        keys = sorted({(int(s), int(a)) for s, a in zip(counts["site"], counts["approach"])})
        index = {k: i for i, k in enumerate(keys)}
        rows = np.array([index[(int(s), int(a))] for s, a in zip(counts["site"], counts["approach"])])
        grid = np.full((len(keys), N_SLOTS), np.nan)
        grid[rows, slot] = counts["count"].to_numpy(dtype=float)
        return grid, keys
    if level == "site":
        g, dkeys = to_grid(counts, "approach")
        keys = sorted({s for s, _ in dkeys})
        # plain numpy sum: NaN if any detector of the site is NaN at that slot
        grid = np.vstack([g[[i for i, (s, _) in enumerate(dkeys) if s == site]].sum(axis=0)
                          for site in keys])
        return grid, keys
    raise ValueError("level must be 'approach' or 'site'")


def load_flows(site=None, approach=None, level: str = "approach", per_hour: bool = False,
               counts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Wide table indexed by time (all 2,976 slots of October 2006).

    site: None (all), one site number or a list.  approach: only with level="approach".
    level="approach": one column per detector, named (site, approach).
    level="site":     one column per site = sum over its detectors (the brief's "accumulated
                      volume" at a site).
    per_hour=True multiplies by 4 to give cars per hour (the unit of the speed formula).
    Missing readings (removed days) are NaN.
    """
    grid, keys = to_grid(counts, level)
    want = None if site is None else {int(s) for s in np.atleast_1d(site)}
    cols = []
    for i, k in enumerate(keys):
        s = k[0] if level == "approach" else k
        if want is not None and s not in want:
            continue
        if approach is not None and level == "approach" and k[1] != int(approach):
            continue
        cols.append(i)
    if not cols:
        raise ValueError(f"No data for site={site} approach={approach}")
    data = grid[cols] * (4 if per_hour else 1)
    columns = pd.MultiIndex.from_tuples([keys[i] for i in cols], names=["site", "approach"]) \
        if level == "approach" else pd.Index([keys[i] for i in cols], name="site")
    return pd.DataFrame(data.T, index=pd.Index(time_of_slot(np.arange(N_SLOTS)), name="time"), columns=columns)


# --------------------------------------------------------------------------- data quality
def zero_runs(series: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of every run of consecutive exact zeros in a 1-D array (NaN breaks a run)."""
    runs, start = [], None
    for i, v in enumerate(np.append(series, np.nan)):
        if v == 0:
            start = i if start is None else start
        elif start is not None:
            runs.append((start, i - start))
            start = None
    return runs


def suspect_zero_mask(grid: np.ndarray, min_run: int = 8, day_start: int = 24, day_end: int = 84) -> np.ndarray:
    """True where a zero is probably a sensor failure rather than a quiet road.

    Rule: a run of at least `min_run` consecutive zeros (default 8 = 2 hours) that includes at
    least one daytime slot (06:00-21:00 by default), on a detector whose median daytime count
    is above 5 cars per 15 minutes. Quiet-night zeros on a busy road and zeros on very quiet
    detectors are left alone.
    """
    mask = np.zeros_like(grid, dtype=bool)
    tod = np.arange(grid.shape[1]) % STEPS_PER_DAY
    daytime = (tod >= day_start) & (tod < day_end)
    for r in range(grid.shape[0]):
        busy = np.nanmedian(grid[r, daytime]) > 5
        if not busy:
            continue
        for s, n in zero_runs(grid[r]):
            if n >= min_run and daytime[s:s + n].any():
                mask[r, s:s + n] = True
    return mask


def quality_report(counts: pd.DataFrame | None = None) -> dict:
    """Numbers for the report's data section."""
    counts = load_counts() if counts is None else counts
    app = load_approaches()
    grid, keys = to_grid(counts, "approach")
    sus = suspect_zero_mask(grid)
    present = ~np.isnan(grid)
    per_site_days = app.groupby("site")["days"].min()
    single = app.groupby("site").size()
    return dict(
        detectors=len(keys), sites=len(set(k[0] for k in keys)),
        detector_days=int(present.sum() / STEPS_PER_DAY),
        readings=int(present.sum()), missing_readings=int((~present).sum()),
        zero_readings=int((grid == 0).sum()), suspect_zero_readings=int(sus.sum()),
        sites_with_removed_days=sorted(int(s) for s, d in per_site_days.items() if d < N_DAYS),
        single_detector_sites=sorted(int(s) for s, n in single.items() if n == 1),
        repaired_coordinates=app.loc[app["coord_fixed"], ["site", "approach", "location", "lat_raw",
                                                           "lon_raw", "lat", "lon"]].to_dict("records"),
        max_count=float(np.nanmax(grid)),
    )
