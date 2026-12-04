"""Windowing and the chronological train / validation / test split (COS30019 A2B, Mahesh).

Split (team decision, by the day of the TARGET interval, never shuffled):
    train       1-20 October
    validation 21-24 October   (tune settings here only)
    test       25-31 October   (a full Wednesday-to-Tuesday week, used once)
Input windows may reach back into earlier days, but no training target falls on a validation
or test day. This is exactly what lstm_gru.Prepared.training_windows does, so Ramy's models,
Faisal's models and the baselines all see the same targets.

Main entry point:
    ds = make_windows(split="train", lookback=12, horizons=(1, 4))
    ds.X      (n, lookback)  past counts, oldest first, scaled 0-1 per detector if scale=True
    ds.static (n, 9)         sin/cos time of day + 7 weekday flags for the FIRST target interval
    ds.y      (n, len(horizons)) target counts (cars per 15 min, scaled like X if scale=True)
    ds.meta   DataFrame: site, approach, last_time (last known interval), and one target
              time per horizon (time_h1, time_h4)
A window is kept only if all its inputs and targets are real readings (no removed days).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import scats

SPLITS = {"train": (1, 20), "val": (21, 24), "test": (25, 31)}


def split_of_day(day: int) -> str:
    for name, (a, b) in SPLITS.items():
        if a <= day <= b:
            return name
    raise ValueError(f"day {day} is not in October 2006")


def split_of_slot(slots) -> np.ndarray:
    """'train' / 'val' / 'test' for each 15-minute slot index."""
    days = np.asarray(slots) // scats.STEPS_PER_DAY + 1
    return np.array([split_of_day(int(d)) for d in days])


def slot_range(split: str) -> tuple[int, int]:
    """First and last slot (inclusive) whose interval falls in the split."""
    a, b = SPLITS[split]
    return (a - 1) * scats.STEPS_PER_DAY, b * scats.STEPS_PER_DAY - 1


def time_features(slots) -> np.ndarray:
    """sin/cos of time of day and one-hot weekday (Mon=0) for each slot -> (n, 9)."""
    slots = np.asarray(slots)
    tod = slots % scats.STEPS_PER_DAY
    ang = 2 * np.pi * tod / scats.STEPS_PER_DAY
    weekday = (scats.START + pd.to_timedelta(slots // scats.STEPS_PER_DAY, unit="D")).day_of_week.to_numpy()
    return np.concatenate([np.sin(ang)[:, None], np.cos(ang)[:, None],
                           np.eye(7)[weekday]], axis=1).astype(np.float32)


class Scaler:
    """Per-row min-max scaler (0-1) fitted on TRAINING slots only.

    min is 0 for counts, so this is count / max_train. Rows with no training data use the
    global training maximum.
    """

    def fit(self, grid: np.ndarray):
        a, b = slot_range("train")
        train = grid[:, a:b + 1]
        with np.errstate(all="ignore"):
            mx = np.nanmax(np.where(np.isnan(train), -np.inf, train), axis=1)
        glob = np.nanmax(train)
        self.max_ = np.where(np.isfinite(mx) & (mx > 0), mx, glob).astype(float)
        return self

    def transform(self, values: np.ndarray, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows)
        scale = self.max_[rows]
        return values / (scale[:, None] if values.ndim == 2 else scale)

    def inverse(self, values: np.ndarray, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows)
        scale = self.max_[rows]
        return values * (scale[:, None] if values.ndim == 2 else scale)


@dataclass
class WindowSet:
    X: np.ndarray
    static: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame
    rows: np.ndarray            # row index into the grid (detector or site) for each window
    keys: list                  # grid row keys: (site, approach) or site
    scaler: Scaler | None
    lookback: int
    horizons: tuple


def make_windows(split: str = "train", lookback: int = 12, horizons=(1, 4), level: str = "approach",
                 scale: bool = True, grid=None, keys=None, scaler: Scaler | None = None) -> WindowSet:
    """Sliding windows for one split. See the module docstring for the shapes.

    The split is decided by the target of the LAST horizon (for training) or of each horizon
    being inside the split (all targets of a kept window lie in the split), so no training
    window ever has a target on a validation or test day.
    Pass grid/keys (from scats.to_grid) to avoid rebuilding, and scaler to reuse the one fitted
    for the training split.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}")
    horizons = tuple(int(h) for h in horizons)
    if grid is None:
        grid, keys = scats.to_grid(level=level)
    if scale and scaler is None:
        scaler = Scaler().fit(grid)
    a, b = slot_range(split)
    hmin, hmax = min(horizons), max(horizons)
    # last known slot i: all targets i+h in [a, b] and all inputs i-lookback+1 >= 0
    first_i = max(lookback - 1, a - hmin)
    last_i = b - hmax
    I = np.arange(first_i, last_i + 1)
    R, I = np.meshgrid(np.arange(grid.shape[0]), I, indexing="ij")
    R, I = R.ravel(), I.ravel()
    in_idx = I[:, None] + np.arange(-lookback + 1, 1)[None, :]
    out_idx = I[:, None] + np.array(horizons)[None, :]
    X = grid[R[:, None], in_idx]
    y = grid[R[:, None], out_idx]
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y).any(axis=1)
    X, y, R, I = X[ok], y[ok], R[ok], I[ok]
    if scale:
        X, y = scaler.transform(X, R), scaler.transform(y, R)
    meta = pd.DataFrame({"site": [keys[r][0] if level == "approach" else keys[r] for r in R]})
    meta["approach"] = [keys[r][1] for r in R] if level == "approach" else -1
    meta["last_time"] = scats.time_of_slot(I)
    for h in horizons:
        meta[f"time_h{h}"] = scats.time_of_slot(I + h)
    return WindowSet(X.astype(np.float32), time_features(I + hmin), y.astype(np.float32), meta,
                     R, keys, scaler if scale else None, lookback, horizons)


def check_no_leakage(train: WindowSet, other: WindowSet) -> None:
    """Raise if any training target time falls on a day of the other split."""
    last_train = scats.START + pd.Timedelta(days=SPLITS["train"][1])
    for h in train.horizons:
        if (train.meta[f"time_h{h}"] >= last_train).any():
            raise AssertionError("training target after 20 October")
    first_other = min(other.meta[f"time_h{h}"].min() for h in other.horizons)
    if first_other < last_train:
        raise AssertionError("validation/test target before 21 October")
