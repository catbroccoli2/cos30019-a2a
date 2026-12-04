# Data, road graph and research (Mahesh)

Everything below runs on a normal Windows or Mac laptop with no GPU, in about a minute in total.

```
pip install pandas numpy xlrd matplotlib networkx pytest
python -m tbrgs.data.summary              # data summary + figures   -> tbrgs/data/summary/
python -m tbrgs.graph.build_graph         # sites.csv, edges.csv -> tbrgs/data/ ; map figure -> tbrgs/graph/
python -m tbrgs.research.routes_experiment   # experiments 1-2       -> tbrgs/research/outputs/
python -m tbrgs.research.error_experiment --predictions outputs/lstm_gru_test.csv evaluation/outputs/<gbt test file>   # experiment 3
python -m unittest discover -s tests       # 22 tests
```

Run from the repository root (the folder that contains `tbrgs/`). The loader finds the SCATS
file in any of these places: `tbrgs/data/raw/Scats_Data_October_2006.xls`, `data.xls` in the
repo root (Ramy's layout), `evaluation/data.xls` (Faisal's), or the path in the environment
variable `TBRGS_DATA`. `SCATSSiteListingSpreadsheet_VicRoads.xls` in `tbrgs/data/raw/` is
optional; it only gives nicer site names. The first load parses the .xls in a few seconds
and caches CSVs in `tbrgs/data/processed/`.

## Interface for the team

```python
from tbrgs.data import scats, windows

counts = scats.load_counts()          # site, approach, location, time, count  (402,432 rows)
sites  = scats.load_sites()           # site, name, lat, lon (4266 repaired), n_approaches, ...
flows  = scats.load_flows(2000, level="site", per_hour=True)   # time x site, cars/h
grid, keys = scats.to_grid()          # 140 detectors x 2,976 slots, NaN = removed day

tr = windows.make_windows("train", lookback=12, horizons=(1, 4))
va = windows.make_windows("val",  scaler=tr.scaler)
te = windows.make_windows("test", scaler=tr.scaler)
windows.check_no_leakage(tr, te)
```

Conventions, identical to Ramy's `lstm_gru.load_counts`:

* `approach` = "HF VicRoads Internal". **Not unique by itself**: -1 is used at sites 2846, 4051
  and 4821, and 5485 at sites 4321 and 4335. Always key a detector by `(site, approach)`.
* `time` = start of the 15-minute interval (V00 = 00:00-00:15).
* Removed days are missing (absent / NaN), never 0. A site total is NaN if any of its
  detectors is missing, so it is never silently too low.
* Split by target day: train 1-20, validation 21-24, test 25-31 October.

`lstm_gru.py` and `evaluation/` keep their own temporary loaders (same conventions, and the
same 169,344 test rows); `from tbrgs.data.scats import load_counts` returns the same four key
columns, plus `location`, if anyone switches later.

The research uses the tutor's rule: the flow of link A -> B is taken at the starting
intersection A, as the average of A's approaches, capped at 1,500 cars/h only for the few
values still above it (sites 2825 and 4262).

## Road graph (`tbrgs/data/edges.csv`)

One row per directed link: `from_site, to_site, distance_km, road, kind, to_approach,
to_match, from_approach, from_match, note`.

* `to_approach` is the detector at B on A's side. It counts the cars that drive this link
  (A to B). This is the link-flow definition and the default for routing.
* `from_approach` is the detector at A on B's side (the opposite direction).
* For the brief's site-B reading, sum all detectors of `to_site`: `load_flows(b, level="site")`.
* `kind = inferred` marks 4 roads (8 directed links) that rely on a road-name change or a
  connecting road with no detector. Each one has a note, and they are listed in
  `graph_check.md` for review.
* Distances are straight-line (great-circle) distances between site centres, so the A*
  heuristic of straight-line distance / 60 km/h is admissible and consistent.

`build_graph.write_2a_problem(...)` writes the graph in the Assignment 2A text format
(Nodes / Edges / Origin / Destinations), so the unchanged 2A program can be tested on it.
