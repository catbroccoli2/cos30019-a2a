# Hand-over notes from Mahesh (3 Dec)

**Ahmed**
- `tbrgs/data/sites.csv` and `tbrgs/data/edges.csv` are where `load_network` expects them;
  `python -m tbrgs.graph.build_graph` rebuilds them.
- This PR has no `tbrgs/__init__.py`; your package provides it.
- The four inferred links were checked against the VicRoads map (table in the report's network
  paragraph): 3662-4324 confirmed, 970-2846 confirmed and sensible (one continuous High St / High
  Street Rd; four intersections without data between, so its delay is slightly underestimated),
  2846-4043 consistent, 4262-4812 can't be checked (4812 is off the map) and is the weakest.
- Dead ends: 2820, 4812, 4821.
- The research uses the average approach at the starting intersection, then the cap. Only 77
  readings (0.07%) are still above 1,500 after averaging, all at one-detector sites 2825 and 4262.
- Averaging Ramy's 3 seeds' predictions lowers test MAE from 10.52 to 10.23. Worth using the seed
  average in the router if it is cheap.

**Faisal**
- After your single test run, send me the GBT test predictions (model, seed, site, approach,
  time, horizon, prediction) and I'll add them to Experiment 3. My Experiment 3 uses exactly your
  169,344 test rows.

**Omar**
- `docs/Mahesh_report_sections.md`: Data section, the road-network paragraph for Integration,
  the Research section and my tracker row. Please add the citation to the tutor's reply.
- `tests/test_data_graph.py`: 22 unittest tests (26 checks), picked up by `python -m unittest discover -s tests`.
