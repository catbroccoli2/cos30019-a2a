"""The three baselines and the third ML model (gradient-boosted trees)."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from eval_data import HORIZONS, LAG_COLUMNS, LOOKBACK, make_rows

# Baselines use no machine learning: each one is a column of the scoring rows.
BASELINES = {
    "Last value": "lag0",
    "Same time yesterday": "yesterday",
    "Weekday average": "average",
}

FEATURES = LAG_COLUMNS + ["slot", "weekday", "site_code", "detector_code"]
CATEGORICAL = [FEATURES.index("site_code"), FEATURES.index("detector_code")]

# Chosen with tune.py on the validation days (21 to 24 October).
BEST_PARAMS = {"learning_rate": 0.05, "max_iter": 1000, "max_leaf_nodes": 127}


class GradientBoostedTrees:
    """One boosted-tree model per horizon, trained on all detectors together."""

    name = "Gradient-boosted trees"

    def __init__(self, params=None, seed=0):
        """Set the model settings and the random seed; `fit` trains the models."""
        self.params = dict(params or BEST_PARAMS)
        self.seed = seed
        self.models = {}
        self.counts = None

    def fit(self, counts, horizons=tuple(HORIZONS)):
        """Train on the training days only."""
        self.counts = counts
        for horizon in horizons:
            rows = make_rows(counts, horizon, "train")
            model = HistGradientBoostingRegressor(
                categorical_features=CATEGORICAL,
                early_stopping=False,   # its default would split data randomly
                random_state=self.seed,
                **self.params,
            )
            model.fit(rows[FEATURES].to_numpy(), rows["actual"].to_numpy())
            self.models[horizon] = model
        return self

    def predict_rows(self, rows, horizon):
        """Predicted count for each row (never below zero)."""
        raw = self.models[horizon].predict(rows[FEATURES].to_numpy())
        return np.clip(raw, 0, None)

    def approaches(self, site):
        """Detector numbers ("HF VicRoads Internal") recorded at a site."""
        columns = self.counts.columns
        wanted = columns.get_level_values("site") == int(site)
        if not wanted.any():
            raise ValueError(f"Unknown site: {site}")
        return [int(a) for a in columns.get_level_values("approach")[wanted]]

    def predict(self, site, timestamp, horizon=1, approach=None):
        """Cars in the 15-minute interval that starts at `timestamp`.

        Uses only counts that ended `horizon - 1` intervals before that time.
        With approach=None the result is summed over all of the site's detectors.
        """
        timestamp = pd.Timestamp(timestamp).floor("15min")
        if timestamp not in self.counts.index:
            raise ValueError("The time must be inside October 2006.")
        target = self.counts.index.get_loc(timestamp)
        origin = target - horizon           # index of the latest count used
        if origin - LOOKBACK + 1 < 0:
            raise ValueError("Not enough history before this time.")

        columns = self.counts.columns
        wanted = columns.get_level_values("site") == int(site)
        if approach is not None:
            wanted &= columns.get_level_values("approach") == int(approach)
        detectors = np.flatnonzero(wanted)
        if len(detectors) == 0:
            raise ValueError(f"Unknown site or approach: {site}, {approach}")

        # lag0 is the latest count, so read the history backwards.
        history = self.counts.iloc[origin - LOOKBACK + 1:origin + 1, detectors]
        lags = history.to_numpy()[::-1].T
        if not np.isfinite(lags).all():
            raise ValueError("Counts are missing just before this time.")

        sites = columns.get_level_values("site").to_numpy()
        site_codes = np.unique(sites, return_inverse=True)[1]
        rows = pd.DataFrame(lags, columns=LAG_COLUMNS)
        rows["slot"] = timestamp.hour * 4 + timestamp.minute // 15
        rows["weekday"] = timestamp.dayofweek
        rows["site_code"] = site_codes[detectors]
        rows["detector_code"] = detectors
        return float(self.predict_rows(rows, horizon).sum())

    def save(self, path):
        """Write the trained model to `path` with joblib."""
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        """Only load model files made by your own team."""
        return joblib.load(path)
