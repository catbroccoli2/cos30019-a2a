"""COS30019 Assignment 2B - Ramy (B): LSTM and GRU traffic-count models.

One global LSTM and one global GRU, trained on all sites together (not one model per site).
Inputs: the last N 15-minute counts of a detector (N = 12, i.e. 3 hours, by default), each
detector scaled to 0-1 with a scaler fitted on training days only, plus time of day, day of
week and a learned embedding of the detector (site + approach). Each model predicts the next
4 counts at once: output 1 is horizon 1 (next 15 minutes), output 4 is horizon 4 (the interval
ending one hour after the last known count), matching Faisal's evaluation rows.

Steps (Windows; run inside Faisal's folder, next to data.xls and the outputs folder):
    py lstm_gru.py --data data.xls --check          # 10 s alignment check, no PyTorch needed
    py lstm_gru.py --data data.xls --search         # optional: recorded hyperparameter search
    py lstm_gru.py --data data.xls                  # train LSTM + GRU (3 seeds), val predictions
    py lstm_gru.py --data data.xls --split test     # test predictions from the saved models

Files written to outputs/:
    lstm_gru_val.csv / lstm_gru_test.csv   predictions for Faisal (model, seed, site, approach,
                                           time, horizon, prediction)
    lstm_gru_times_<split>.csv             training and prediction seconds per model and seed
    lstm_gru_scores_val.csv                validation MAE/RMSE/WAPE/R2, mean and std over seeds
    lstm_gru_tuning_log.csv                one line per setting tried by --search
    lstm_gru_curves.csv / .png             learning curves (train loss and val MAE per epoch)

Using a trained model (Ahmed, Omar):
    from lstm_gru import TrafficRNN
    m = TrafficRNN.load("models/lstm_seed0.pt")
    m.predict(2000, "2006-10-22 08:00")                 # next 15 min, cars, sum of the site's detectors
    m.predict(2000, "2006-10-22 08:00", horizon=4)      # interval 08:45-09:00 (one hour ahead)
    m.predict(4335, "2006-10-22 08:00", approach=5485)  # one detector
  "timestamp" is the departure time: the model uses the counts that ended at that time.
  Only times inside October 2006 work (the model needs the real counts before them).

Rules (team brief and Faisal's README):
- Train 1-20 Oct, validate 21-24, test 25-31 (split by target day). Input windows may reach
  back into earlier days; no training target falls in validation or test days.
- Validation days pick the settings and the best epoch. Test days are used once; the
  `actual` column of rows_test.csv is never read.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

STEPS_PER_DAY = 96
N_DAYS = 31
START = pd.Timestamp("2006-10-01")
TRAIN_LAST_DAY = 20
OUT_STEPS = 4
EMB_DIM = 8
N_STATIC = 9                 # sin/cos time of day + 7 weekday flags

DEFAULTS = dict(hidden=64, layers=2, dropout=0.1, lr=1e-3, lags=12, batch=512, epochs=25, patience=4)

# Settings tried by --search: the default plus one change at a time (seed 0, validation days).
SEARCH = [
    {},
    dict(hidden=32),
    dict(hidden=128),
    dict(layers=1),
    dict(lr=3e-3),
    dict(lags=8),
    dict(lags=24),
]


# ----------------------------------------------------------------------------- data
def _find_header_row(path, sheet):
    """Row index of the 'SCATS Number' header in the first 10 rows of the sheet."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None, nrows=10)
    for r in range(len(raw)):
        if raw.iloc[r].astype(str).str.strip().eq("SCATS Number").any():
            return r
    raise ValueError("Could not find a 'SCATS Number' header in the first 10 rows.")


def load_counts(path):
    """VicRoads October 2006 file -> long table: site, approach, time, count.

    approach is the "HF VicRoads Internal" number, as in Faisal's README. Mahesh's team loader
    can replace this once merged, as long as it returns the same four columns.
    """
    sheets = pd.ExcelFile(path).sheet_names
    sheet = "Data" if "Data" in sheets else sheets[0]
    df = pd.read_excel(path, sheet_name=sheet, header=_find_header_row(path, sheet))
    df.columns = [str(c).strip() for c in df.columns]
    vcols = [f"V{k:02d}" for k in range(STEPS_PER_DAY)]
    need = ["SCATS Number", "HF VicRoads Internal", "Date"] + vcols
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in {path}: {missing[:5]}")
    df = df[need].dropna(subset=["SCATS Number", "Date"])
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    long = df.melt(id_vars=need[:3], value_vars=vcols, var_name="v", value_name="count")
    long["time"] = long["Date"] + pd.to_timedelta(long["v"].str[1:].astype(int) * 15, unit="m")
    long = long.rename(columns={"SCATS Number": "site", "HF VicRoads Internal": "approach"})
    long["site"] = long["site"].astype(int)
    long["approach"] = long["approach"].astype(int)
    long["count"] = pd.to_numeric(long["count"], errors="coerce")
    # the same detector and time listed twice: average them
    return long.groupby(["site", "approach", "time"], as_index=False)["count"].mean()


class Prepared:
    """Counts as a detectors x 15-minute-slots grid for October 2006.

    Gaps in the inputs (removed days, missing values) are filled with the detector's
    weekday-and-time average from training days and flagged in a mask channel.
    Each detector is scaled to 0-1 by its maximum on training days.
    """

    def __init__(self, long, lags):
        """Build the detector x time grid, fill gaps from training days, and fit the scaling."""
        self.lags = lags
        dets = long[["site", "approach"]].drop_duplicates().sort_values(["site", "approach"])
        self.dets = [tuple(map(int, x)) for x in dets.itertuples(index=False)]
        self.det_index = {d: k for k, d in enumerate(self.dets)}
        n_slots = N_DAYS * STEPS_PER_DAY
        C = np.full((len(self.dets), n_slots), np.nan, dtype=np.float32)
        slot = ((long["time"] - START) / pd.Timedelta(minutes=15)).astype(int).to_numpy()
        ok = (slot >= 0) & (slot < n_slots)
        rows = np.array([self.det_index[(s, a)] for s, a in zip(long["site"], long["approach"])])
        C[rows[ok], slot[ok]] = long["count"].to_numpy(dtype=np.float32)[ok]
        self.C = C

        n_train = TRAIN_LAST_DAY * STEPS_PER_DAY
        train = C[:, :n_train]
        slots = np.arange(n_slots)
        self.weekday = (START + pd.to_timedelta(slots // STEPS_PER_DAY, unit="D")).dayofweek.to_numpy()
        self.tod = slots % STEPS_PER_DAY

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prof = np.full((len(self.dets), 7, STEPS_PER_DAY), np.nan, dtype=np.float32)
            for wd in range(7):
                cols = np.where(self.weekday[:n_train] == wd)[0]
                if len(cols):
                    block = train[:, cols].reshape(len(self.dets), -1, STEPS_PER_DAY)
                    prof[:, wd, :] = np.nanmean(block, axis=1)
            det_mean = np.nanmean(train, axis=1)
            det_max = np.nanmax(np.where(np.isnan(train), -np.inf, train), axis=1)
        glob = float(np.nanmean(train))
        det_mean = np.where(np.isnan(det_mean), glob, det_mean)
        prof = np.where(np.isnan(prof), det_mean[:, None, None], prof)
        self.mask = np.isnan(C).astype(np.float32)
        self.F = np.where(np.isnan(C), prof[:, self.weekday, self.tod], C).astype(np.float32)
        self.scale = np.maximum(np.where(np.isfinite(det_max), det_max, glob), 1.0).astype(np.float32)

    def slot_of(self, times):
        """15-minute slot numbers (0 = 1 Oct 00:00) for one timestamp or a list of them."""
        t = pd.to_datetime(pd.Series(times) if not np.isscalar(times) else [times])
        return ((t - START) / pd.Timedelta(minutes=15)).astype(int).to_numpy()

    def features(self, d, i):
        """Inputs for windows whose last known count is slot i, for detectors d."""
        idx = i[:, None] + np.arange(-self.lags + 1, 1)[None, :]
        x = self.F[d[:, None], idx] / self.scale[d][:, None]
        m = self.mask[d[:, None], idx]
        nxt = i + 1
        ang = 2 * np.pi * self.tod[nxt] / STEPS_PER_DAY
        wd = np.eye(7, dtype=np.float32)[self.weekday[nxt]]
        static = np.concatenate([np.sin(ang)[:, None], np.cos(ang)[:, None], wd], axis=1).astype(np.float32)
        return np.stack([x, m], axis=2).astype(np.float32), static

    def targets(self, d, i):
        """Scaled counts of the next OUT_STEPS slots after slot i (NaN where missing)."""
        idx = i[:, None] + np.arange(1, OUT_STEPS + 1)[None, :]
        return self.C[d[:, None], idx] / self.scale[d][:, None]

    def training_windows(self):
        """Windows whose 4 targets all fall on training days, with at least half real inputs."""
        i = np.arange(self.lags - 1, TRAIN_LAST_DAY * STEPS_PER_DAY - OUT_STEPS)
        D, I = np.meshgrid(np.arange(len(self.dets)), i, indexing="ij")
        D, I = D.ravel(), I.ravel()
        has_target = ~np.isnan(self.targets(D, I)).all(axis=1)
        idx = I[:, None] + np.arange(-self.lags + 1, 1)[None, :]
        real = self.lags - self.mask[D[:, None], idx].sum(axis=1)
        keep = has_target & (real >= self.lags / 2)
        return D[keep], I[keep]

    def row_windows(self, rows):
        """Rows (horizon, site, approach, time = target interval) -> detector index, last-known slot."""
        keys = list(zip(rows["site"].astype(int), rows["approach"].astype(int)))
        d = np.array([self.det_index.get(k, -1) for k in keys])
        if (d < 0).any():
            bad = sorted({k for k, x in zip(keys, d) if x < 0})
            raise SystemExit(f"{(d < 0).sum()} rows use detectors not in the data file, e.g. {bad[:5]}. "
                             "Check that data.xls is the same file Faisal used.")
        i = self.slot_of(rows["time"]) - rows["horizon"].astype(int).to_numpy()
        if (i < self.lags - 1).any():
            raise SystemExit("Some rows need counts from before 1 October.")
        return d, i


# ----------------------------------------------------------------------------- model
def _build_net(kind, n_dets, hidden, layers, dropout):
    """Build the network: detector embedding + LSTM or GRU + a small output head."""
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        """Embedding and recurrent layers followed by a head that predicts OUT_STEPS counts."""
        def __init__(self):
            """Create the embedding, recurrent and output layers."""
            super().__init__()
            self.emb = nn.Embedding(n_dets, EMB_DIM)
            rnn = nn.LSTM if kind == "LSTM" else nn.GRU
            self.rnn = rnn(2 + EMB_DIM + N_STATIC, hidden, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, OUT_STEPS))

        def forward(self, seq, static, det):
            """Predict the next OUT_STEPS scaled counts from the last window of inputs."""
            ctx = torch.cat([self.emb(det), static], dim=1).unsqueeze(1).expand(-1, seq.shape[1], -1)
            out, _ = self.rnn(torch.cat([seq, ctx], dim=2))
            return self.head(out[:, -1])

    return Net()


class TrafficRNN:
    """One global LSTM or GRU for all detectors, with fit and predict(site, timestamp)."""

    def __init__(self, kind="LSTM", seed=0, device=None, **settings):
        """Choose LSTM or GRU, the seed and the settings; the network is built in fit or load."""
        if kind not in ("LSTM", "GRU"):
            raise ValueError("kind must be LSTM or GRU")
        self.kind, self.seed = kind, seed
        self.settings = {**DEFAULTS, **settings}
        self.device = device
        self.prep = self.net = None
        self.history, self.fit_seconds, self.best_epoch = [], None, None

    def _dev(self):
        """Device to run on: the GPU if PyTorch can see one, otherwise the CPU."""
        if self.device is None:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    # -- training
    def fit(self, counts, val_rows, verbose=True):
        """counts: long table from load_counts(). val_rows: Faisal's rows_val.csv (with actual)."""
        import torch
        s, dev = self.settings, self._dev()
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        if isinstance(counts, Prepared):
            if counts.lags != s["lags"]:
                raise ValueError("Prepared data was built with another number of lags")
            self.prep = counts
        else:
            self.prep = Prepared(counts, s["lags"])
        self.net = _build_net(self.kind, len(self.prep.dets), s["hidden"], s["layers"], s["dropout"]).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=s["lr"])
        D, I = self.prep.training_windows()
        actual = val_rows["actual"].to_numpy(dtype=float)
        best, best_state, bad, self.history = np.inf, None, 0, []
        t0 = time.perf_counter()
        for epoch in range(1, s["epochs"] + 1):
            self.net.train()
            order = rng.permutation(len(D))
            total = 0.0
            for b0 in range(0, len(order), s["batch"]):
                b = order[b0:b0 + s["batch"]]
                seq, static = self.prep.features(D[b], I[b])
                y = self.prep.targets(D[b], I[b])
                m = torch.from_numpy((~np.isnan(y)).astype(np.float32)).to(dev)
                y = torch.from_numpy(np.nan_to_num(y)).to(dev)
                pred = self.net(torch.from_numpy(seq).to(dev), torch.from_numpy(static).to(dev),
                                torch.from_numpy(D[b]).long().to(dev))
                loss = (((pred - y) ** 2) * m).sum() / m.sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(b)
            val_mae = float(np.abs(self.predict_rows(val_rows) - actual).mean())
            self.history.append(dict(epoch=epoch, train_loss=total / len(D), val_MAE=val_mae,
                                     seconds=time.perf_counter() - t0))
            if verbose:
                print(f"  {self.kind} seed {self.seed} epoch {epoch:2d}: train loss {total / len(D):.5f}"
                      f"  val MAE {val_mae:.3f}  ({time.perf_counter() - t0:.0f}s)", flush=True)
            if val_mae < best - 1e-4:
                best, self.best_epoch, bad = val_mae, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= s["patience"]:
                    break
        self.fit_seconds = time.perf_counter() - t0
        self.net.load_state_dict(best_state)
        self.best_val_MAE = best
        return self

    # -- prediction
    def _predict_windows(self, d, i, batch=8192):
        """Raw predictions (cars per 15 minutes, never below zero) for windows ending at slot i."""
        import torch
        dev = self._dev()
        self.net.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(d), batch):
                dd, ii = d[s:s + batch], i[s:s + batch]
                seq, static = self.prep.features(dd, ii)
                p = self.net(torch.from_numpy(seq).to(dev), torch.from_numpy(static).to(dev),
                             torch.from_numpy(dd).long().to(dev)).cpu().numpy()
                out.append(p * self.prep.scale[dd][:, None])
        return np.clip(np.concatenate(out), 0, None)

    def predict_rows(self, rows):
        """Predictions for Faisal's rows (cars per 15 minutes per detector)."""
        d, i = self.prep.row_windows(rows)
        h = rows["horizon"].astype(int).to_numpy()
        key = d.astype(np.int64) * 10_000 + i
        uniq, inv = np.unique(key, return_inverse=True)
        p = self._predict_windows((uniq // 10_000).astype(np.int64), (uniq % 10_000).astype(np.int64))
        return p[inv.ravel(), h - 1]

    def predict(self, site, timestamp, approach=None, horizon=1):
        """Cars in one 15-minute interval after departure time `timestamp`.

        horizon 1 = the 15 minutes starting at timestamp; horizon 4 = the interval ending one hour
        after it. Without approach, the site's detectors are summed.
        """
        if horizon not in range(1, OUT_STEPS + 1):
            raise ValueError("horizon must be 1, 2, 3 or 4")
        dets = [k for k, (s, a) in enumerate(self.prep.dets)
                if s == int(site) and (approach is None or a == int(approach))]
        if not dets:
            raise ValueError(f"No detector for site {site}" + (f", approach {approach}" if approach else ""))
        i = int(self.prep.slot_of(timestamp)[0]) - 1
        if i < self.prep.lags - 1 or i + OUT_STEPS >= self.prep.C.shape[1]:
            raise ValueError("timestamp must be inside October 2006, after the first "
                             f"{self.prep.lags * 15} minutes")
        d = np.array(dets, dtype=np.int64)
        p = self._predict_windows(d, np.full(len(d), i, dtype=np.int64))
        return float(p[:, horizon - 1].sum())

    # -- saving
    def save(self, path):
        """Save the weights, settings, training history and the October 2006 data the model needs."""
        import torch
        torch.save(dict(kind=self.kind, seed=self.seed, settings=self.settings, state=self.net.state_dict(),
                        prep=self.prep, history=self.history, fit_seconds=self.fit_seconds,
                        best_epoch=self.best_epoch, best_val_MAE=self.best_val_MAE), path)

    @classmethod
    def load(cls, path, device=None):
        """Load a saved model. It carries the October 2006 counts it needs, so no data file is needed."""
        import torch
        saved = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(saved["kind"], saved["seed"], device=device, **saved["settings"])
        m.prep = saved["prep"]
        m.net = _build_net(m.kind, len(m.prep.dets), m.settings["hidden"], m.settings["layers"],
                           m.settings["dropout"]).to(m._dev())
        m.net.load_state_dict(saved["state"])
        for k in ("history", "fit_seconds", "best_epoch", "best_val_MAE"):
            setattr(m, k, saved[k])
        return m


# ----------------------------------------------------------------------------- helpers
def scores(actual, pred):
    """MAE, RMSE, WAPE (%) and R-squared of predictions against actual counts."""
    err = pred - actual
    return dict(MAE=np.abs(err).mean(), RMSE=np.sqrt((err ** 2).mean()),
                WAPE=np.abs(err).sum() / np.abs(actual).sum() * 100,
                R2=1 - (err ** 2).sum() / ((actual - actual.mean()) ** 2).sum())


def load_rows(outputs, split):
    """Read Faisal's rows_<split>.csv from the outputs folder."""
    path = os.path.join(outputs, f"rows_{split}.csv")
    if not os.path.exists(path):
        raise SystemExit(f"Not found: {path}. Put Faisal's outputs folder next to this script.")
    rows = pd.read_csv(path)
    rows["time"] = pd.to_datetime(rows["time"])
    return rows


def write_predictions(path, rows, preds):
    """Write the predictions of every (model, seed) run next to their rows as one CSV."""
    parts = []
    for model, seed, p in preds:
        out = rows[["site", "approach", "time", "horizon"]].copy()
        out.insert(0, "seed", seed)
        out.insert(0, "model", model)
        out["prediction"] = np.round(np.asarray(p, dtype=float), 3)
        parts.append(out)
    out = pd.concat(parts, ignore_index=True)
    out["time"] = pd.to_datetime(out["time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    out = out[["model", "seed", "site", "approach", "time", "horizon", "prediction"]]
    out.to_csv(path, index=False)
    return out


def chosen_settings(outputs, kind, overrides):
    """Best setting per model from the tuning log if there is one, then command-line overrides."""
    s = dict(DEFAULTS)
    log = os.path.join(outputs, "lstm_gru_tuning_log.csv")
    if os.path.exists(log):
        t = pd.read_csv(log)
        t = t[t["model"] == kind]
        if len(t):
            best = t.sort_values("val_MAE").iloc[0]
            for k in ("hidden", "layers", "dropout", "lr", "lags"):
                s[k] = type(DEFAULTS[k])(best[k])
            print(f"{kind}: using the best setting from {log}: "
                  + ", ".join(f"{k}={s[k]}" for k in ("hidden", "layers", "lr", "lags")))
    s.update({k: v for k, v in overrides.items() if v is not None})
    return s


def save_curves(outputs, models):
    """Save the learning curves of the trained models as a CSV and, if possible, a PNG."""
    rows = [dict(model=m.kind, seed=m.seed, **h) for m in models for h in m.history]
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outputs, "lstm_gru_curves.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for (kind, seed), g in df.groupby(["model", "seed"]):
            ls = "-" if kind == "LSTM" else "--"
            axes[0].plot(g["epoch"], g["train_loss"], ls, label=f"{kind} seed {seed}")
            axes[1].plot(g["epoch"], g["val_MAE"], ls, label=f"{kind} seed {seed}")
        axes[0].set(title="Training loss (scaled MSE)", xlabel="epoch")
        axes[1].set(title="Validation MAE (cars per 15 min)", xlabel="epoch")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(outputs, "lstm_gru_curves.png"), dpi=150)
        plt.close(fig)
    except ImportError:
        pass


# ----------------------------------------------------------------------------- commands
def run_check(counts, outputs):
    """Last-value baseline on the validation rows; must equal Faisal's results_val.csv."""
    prep = Prepared(counts, DEFAULTS["lags"])
    rows = load_rows(outputs, "val")
    d, i = prep.row_windows(rows)
    last = prep.C[d, i]
    actual = rows["actual"].to_numpy(dtype=float)
    print(f"{len(rows)} validation rows, {len(prep.dets)} detectors in the data file")
    print(f"rows whose last known count is missing: {int(np.isnan(last).sum())} (should be 0)")
    for h in (1, 4):
        sel = (rows["horizon"].to_numpy() == h) & ~np.isnan(last)
        s = scores(actual[sel], last[sel])
        print(f"Last value, horizon {h}: MAE {s['MAE']:.4f}  RMSE {s['RMSE']:.4f}")
    print("Faisal's numbers:          h1 MAE 14.4285 RMSE 22.2342 | h4 MAE 24.9742 RMSE 38.6665")
    print("If these match, the windows line up with his rows and training is safe to start.")


def run_search(counts, outputs, models, epochs):
    """Hyperparameter search: the default setting plus one change at a time, on validation days."""
    val_rows = load_rows(outputs, "val")
    log_path = os.path.join(outputs, "lstm_gru_tuning_log.csv")
    log = []
    for kind in models:
        for change in SEARCH:
            s = {**DEFAULTS, **change, "epochs": epochs}
            print(f"Search {kind}: {change or 'default'}", flush=True)
            m = TrafficRNN(kind, seed=0, **s).fit(counts, val_rows, verbose=False)
            p = m.predict_rows(val_rows)
            h = val_rows["horizon"].to_numpy()
            a = val_rows["actual"].to_numpy(dtype=float)
            row = dict(model=kind, **{k: s[k] for k in ("hidden", "layers", "dropout", "lr", "lags")},
                       best_epoch=m.best_epoch, fit_seconds=round(m.fit_seconds, 1),
                       val_MAE=round(m.best_val_MAE, 4),
                       MAE_h1=round(scores(a[h == 1], p[h == 1])["MAE"], 4),
                       MAE_h4=round(scores(a[h == 4], p[h == 4])["MAE"], 4))
            print("   ", row, flush=True)
            log.append(row)
            pd.DataFrame(log).to_csv(log_path, index=False)   # saved after every run
    print(f"\nWrote {log_path}. The normal run now uses the best line per model.")


def main():
    """Command line: check alignment, search settings, or train and score LSTM and GRU."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data.xls")
    ap.add_argument("--outputs", default="outputs", help="folder with rows_val.csv / rows_test.csv")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--check", action="store_true", help="only run the alignment check")
    ap.add_argument("--search", action="store_true", help="run the recorded hyperparameter search")
    ap.add_argument("--search-epochs", type=int, default=15)
    ap.add_argument("--models", nargs="+", default=["LSTM", "GRU"], choices=["LSTM", "GRU"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--retrain", action="store_true", help="train even if saved models exist")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=type(v), default=None, help=f"default {v}")
    args = ap.parse_args()

    print(f"Loading {args.data} ...", flush=True)
    counts = load_counts(args.data)
    if args.check:
        return run_check(counts, args.outputs)

    import torch
    print(f"PyTorch {torch.__version__} on {'cuda' if torch.cuda.is_available() else 'cpu'}")
    if args.search:
        return run_search(counts, args.outputs, args.models, args.search_epochs)

    os.makedirs(args.models_dir, exist_ok=True)
    val_rows = load_rows(args.outputs, "val")
    rows = val_rows if args.split == "val" else load_rows(args.outputs, "test").drop(columns=["actual"])
    overrides = {k: getattr(args, k) for k in DEFAULTS}

    trained, preds, timing = [], [], []
    for kind in args.models:
        settings = chosen_settings(args.outputs, kind, overrides)
        prep = None
        for seed in args.seeds:
            path = os.path.join(args.models_dir, f"{kind.lower()}_seed{seed}.pt")
            if os.path.exists(path) and not args.retrain:
                m = TrafficRNN.load(path)
                if m.settings != settings:
                    raise SystemExit(f"{path} was trained with other settings; use --retrain.")
                print(f"{kind} seed {seed}: loaded {path}")
            else:
                print(f"Training {kind} seed {seed} ...", flush=True)
                if prep is None:
                    prep = Prepared(counts, settings["lags"])
                m = TrafficRNN(kind, seed, **settings).fit(prep, val_rows)
                m.save(path)
                trained.append(m)
            t0 = time.perf_counter()
            p = m.predict_rows(rows)
            predict_seconds = time.perf_counter() - t0
            preds.append((kind, seed, p))
            timing.append(dict(model=kind, seed=seed, split=args.split, device=m._dev(),
                               fit_seconds=round(m.fit_seconds, 2), predict_seconds=round(predict_seconds, 3),
                               rows=len(rows), best_epoch=m.best_epoch,
                               **{k: settings[k] for k in ("hidden", "layers", "lr", "lags")}))

    out_path = os.path.join(args.outputs, f"lstm_gru_{args.split}.csv")
    out = write_predictions(out_path, rows, preds)
    tpath = os.path.join(args.outputs, f"lstm_gru_times_{args.split}.csv")
    pd.DataFrame(timing).to_csv(tpath, index=False)
    save_curves(args.outputs, trained)
    print(f"\nWrote {out_path} ({len(out)} lines) and {tpath}")
    print(pd.DataFrame(timing).to_string(index=False))

    if args.split == "val":
        actual = rows["actual"].to_numpy(dtype=float)
        h = rows["horizon"].to_numpy()
        res = pd.DataFrame([dict(model=k, seed=s, horizon=hz, **scores(actual[h == hz], p[h == hz]))
                            for k, s, p in preds for hz in (1, 4)])
        summary = res.groupby(["model", "horizon"])[["MAE", "RMSE", "WAPE", "R2"]].agg(["mean", "std"])
        summary.columns = [f"{a}_{b}" for a, b in summary.columns]
        summary.round(4).to_csv(os.path.join(args.outputs, "lstm_gru_scores_val.csv"))
        print("\nValidation days (21-24 Oct), mean and std over seeds:")
        print(summary.round(3).to_string())
        print("Faisal's GBT for comparison: h1 MAE 9.944 RMSE 15.441 | h4 MAE 10.103 RMSE 15.755")


if __name__ == "__main__":
    # run through the imported module so saved models refer to lstm_gru.Prepared, not __main__
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import lstm_gru
    lstm_gru.main()
