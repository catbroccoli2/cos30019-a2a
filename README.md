# COS30019 Assignments 2A and 2B: Route Finding and Traffic-Based Route Guidance (TBRGS)

Assignment 2A is a Python implementation of six tree-based search methods (DFS, BFS, GBFS, A*,
CUS1, CUS2) for the Route Finding problem, written from scratch with the standard library only.
Assignment 2B (TBRGS) predicts traffic with an LSTM, a GRU and gradient-boosted trees, turns the
predicted flow into travel times, and returns the five fastest routes using the 2A search engine
(see "Assignment 2B: TBRGS routing" below).

## Run it

Assignment 2A (the search methods) needs Python 3.8 or newer and only the standard library. Assignment 2B (TBRGS) needs the packages in `requirements.txt` (see "Set up Assignment 2B" below). All commands are run from the repository root, the folder that contains `search.py`. On Windows, use `py` in place of `python` if `python` is not found.

### Run a search

    python search.py <filename> <method>
    search <filename> <method>              (Windows only, through search.bat)

`<method>` is one of `DFS`, `BFS`, `GBFS`, `AS` (A*), `CUS1` (iterative-deepening DFS) or `CUS2` (IDA* on number of moves). It is not case-sensitive.

Example:

    > python search.py tests/cases/PathFinder-test.txt BFS
    tests/cases/PathFinder-test.txt BFS
    4 10
    2 -> 1 -> 4

- Line 1 is the file name and method.
- Line 2 is `goal number_of_nodes`.
- Line 3 is the path from the origin to the goal.
- If no destination can be reached, line 2 is `No goal is reachable; number_of_nodes`.
- A malformed problem file prints an error naming the line, and the program exits with a non-zero code.

### Test and benchmark commands

| Command | What it does |
|---|---|
| `python tests/run_all.py` | Runs all six methods on all 20 files in `tests/cases/`. Checks each result against the hand-worked answers in `tests/expected_results.py`, prints PASS or FAIL per row, and writes `results/run_all.csv`. Exits with code 1 if any row fails. Add `--repeat 20` for steadier run times. |
| `python -m unittest discover -s tests` | Runs every unit test (2A and 2B) in one go, including the hand-worked results for every test file. |
| `python -m research <file> [auto\|perm\|dp\|ucs]` | Research feature: finds the cheapest walk that visits every destination. The optional last argument picks the solver. The default is `auto`. |
| `python -m research.benchmark [algorithms\|research]` | Regenerates the benchmark CSVs in `results/`, which are the data behind the report. With no argument it runs both. The `algorithms` run takes about 40 seconds. |

Research example:

    > python -m research tests/cases/PathFinder-test.txt
    tests/cases/PathFinder-test.txt RESEARCH (perm)
    visit_order 4 5  total_cost 17
    2 -> 1 -> 4 -> 5

## Assignment 2B: TBRGS routing

### Set up Assignment 2B

On Windows, double-click `setup.bat` to do steps 1, 3 and 4 below in one go (it installs the libraries, runs the tests and opens the window). The data file in step 2 is already in `evaluation/` in the submitted zip.

1. Install the libraries (a virtual environment is optional):

       pip install -r requirements.txt

   This installs numpy, pandas, xlrd, scikit-learn, joblib, matplotlib, networkx and PyTorch.
2. The VicRoads file `Scats_Data_October_2006.xls` is not stored in the repository. Save a copy as `data.xls` in the
   repository root (or in `evaluation/` or `tbrgs/data/raw/`), or set the `TBRGS_DATA` environment variable to its path.
   Tests that need it fail with a message that says where to put it.
3. The LSTM and GRU model files are in `models/`. The tree model file `evaluation/outputs/gbt_model.joblib` is not
   stored in git (it is large and depends on the pandas and scikit-learn versions); the submitted zip includes a copy.
   If the file is missing, or your library versions cannot read it, TBRGS trains the same model again from `data.xls`
   the first time `--model third` is used (about 20 seconds), so no extra step is needed. To make the file by hand:

       python evaluation/evaluate.py --data data.xls --out build_tmp

   then copy `build_tmp/gbt_model.joblib` to `evaluation/outputs/` and delete `build_tmp`. Do not leave out `--out`:
   the default folder holds the committed validation tables and would be overwritten.
4. Check the setup with `python tests/run_tbrgs.py` (prints PASS, FAIL or SKIP for each test).

### Run it

The route side of the Traffic-Based Route Guidance System lives in `tbrgs/` and reuses the 2A
engine in `route_finder/`. Settings (speed limit, intersection delay, number of routes, default
model, lookback, flow mode) are in `config.ini`. The road graph is in `tbrgs/data/`
(`sites.csv` with `site,lat,lon,name`; `edges.csv` with `from_site,to_site,distance_km,road`
and an optional `oneway` column; a missing reverse direction is added automatically).

    python -m tbrgs 2000 3002 --time "2006-10-24 08:00" --model baseline --flow 100
    python -m tbrgs 2000 3002 --time "2006-10-24 08:00" --model lstm

`--model` is `baseline`, `lstm`, `gru` or `third`. `baseline` is a constant stand-in
(`--flow` cars per 15 minutes) that ignores `--time`. The other three use the trained models
and are offered only when their files are in place:

| Model | Files needed |
|---|---|
| `lstm`, `gru` | `lstm_gru.py` in the repo root and `models/lstm_seed*.pt`, `models/gru_seed*.pt`. The file stays in the root because the saved models refer to it by the module name `lstm_gru`. |
| `third` | `evaluation/eval_models.py` and `evaluation/outputs/gbt_model.joblib` |

The LSTM and GRU need PyTorch, the third model needs scikit-learn and joblib. Times must be
inside October 2006 (the models read the real counts before the departure time).

`python -m tbrgs.examples 2000 3002 --model lstm` prints the table of the same trip at
different times and flow modes that the report uses.

`RouteService.find_routes(origin, destination, timestamp, model)` in `tbrgs/service.py` is the
call the GUI makes; `ModelLibrary` in `tbrgs/predictors.py` supplies the models.

`python -m tbrgs.gui` opens the window: choose origin, destination, date, time and model, press Find routes,
and click a route to see it on the map. `python tests/run_tbrgs.py` runs the 2B tests and prints PASS, FAIL
or SKIP for each (saved to `results/tbrgs_tests.csv`). Tests that need PyTorch, `gbt_model.joblib` or a
screen are skipped where those are missing.

`python -m unittest discover -s tests` runs the 2A tests and the TBRGS tests together.
