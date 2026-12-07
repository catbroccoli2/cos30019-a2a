"""Loading the trained models and wrapping them for the router.

Folder layout the team agreed on (all next to each other, in the repo root):

    lstm_gru.py                 Ramy's models (must be importable under exactly this name,
                                because the saved .pt files refer to `lstm_gru.Prepared`)
    models/lstm_seed0.pt ...    saved LSTM and GRU models, three seeds each
    evaluation/eval_models.py   Faisal's code; the saved model refers to `eval_models`
    evaluation/outputs/gbt_model.joblib   Faisal's gradient-boosted trees

A model is loaded the first time it is asked for, because importing PyTorch is slow
and the constant stand-in needs none of it.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Union

from tbrgs.prediction import ConstantPredictor, FlowPredictor, RnnPredictor

PathLike = Union[str, Path]
LAST_TRAINING_DAY = 20      # October; later days are validation and test


class ModelLoadError(RuntimeError):
    """Raised when a trained model cannot be found or imported."""


class GbtPredictor:
    """Adapts Faisal's `GradientBoostedTrees` to `FlowPredictor`."""

    def __init__(self, model) -> None:
        """`model` offers `counts.columns` ((site, approach) pairs) and
        `predict(site, timestamp, approach=...)` in cars per 15 minutes."""
        self.model = model

    def predict_approaches(self, site: int, timestamp: datetime) -> List[float]:
        """Predicted cars per 15 minutes for every detector of `site`."""
        approaches = sorted({a for s, a in self.model.counts.columns if s == int(site)})
        if not approaches:
            raise ValueError(f"the model has no detectors for site {site}")
        stamp = timestamp.strftime("%Y-%m-%d %H:%M")
        return [self.model.predict(site, stamp, approach=a) for a in approaches]


def _fill_gaps(counts):
    """A copy of the tree model's count table with its missing inputs filled in.

    Removed days leave holes, and one hole at any of the 40 sites would stop the
    whole route search. As the LSTM and GRU already do, use the detector's
    training-day average for that weekday and time, then the detector's training
    average, then the average of all training counts.
    """
    train = counts[counts.index.day <= LAST_TRAINING_DAY]
    typical = train.groupby([train.index.dayofweek, train.index.time]).mean()
    typical = typical.reindex(list(zip(counts.index.dayofweek, counts.index.time)))
    typical.index = counts.index
    filled = counts.fillna(typical).fillna(train.mean())
    return filled.fillna(train.stack().mean())


def _import_from(folder: Path, module: str):
    """Import `module` from `folder`, which is added to the import path."""
    location = str(folder.resolve())
    if location not in sys.path:
        sys.path.insert(0, location)
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ModelLoadError(f"cannot import {module} from {folder}: {exc}") from None


class ModelLibrary(Mapping):
    """The predictors that are available, keyed by the names used in config.ini.

    Names: ``baseline`` (constant stand-in), ``lstm``, ``gru`` (only if their .pt files
    exist) and ``third`` (only if the gradient-boosted-trees file exists).
    """

    def __init__(self, models_dir: PathLike = "models", evaluation_dir: PathLike = "evaluation",
                 constant_flow: float = 100.0) -> None:
        """Remember where to look; nothing is loaded yet."""
        self.models_dir = Path(models_dir)
        self.evaluation_dir = Path(evaluation_dir)
        self.constant_flow = constant_flow
        self._loaded: Dict[str, FlowPredictor] = {}

    def _rnn_files(self, kind: str) -> List[Path]:
        """Saved seeds of one network type, for example models/lstm_seed0.pt."""
        return sorted(self.models_dir.glob(f"{kind}_seed*.pt"))

    @property
    def _gbt_file(self) -> Path:
        """Path of the saved tree model."""
        return self.evaluation_dir / "outputs" / "gbt_model.joblib"

    def _names(self) -> List[str]:
        """Names whose files are present, in a fixed order."""
        names = ["baseline"]
        names += [kind for kind in ("lstm", "gru") if self._rnn_files(kind)]
        if self._gbt_file.exists():
            names.append("third")
        return names

    def __iter__(self) -> Iterator[str]:
        """Iterate over the model names whose files are present."""
        return iter(self._names())

    def __len__(self) -> int:
        """Number of models available."""
        return len(self._names())

    def __contains__(self, name: object) -> bool:
        """Cheap membership test (Mapping's default would load the model)."""
        return name in self._names()

    def __getitem__(self, name: str) -> FlowPredictor:
        """Return the predictor for `name`, loading it on first use."""
        if name not in self._names():
            raise KeyError(name)
        if name not in self._loaded:
            self._loaded[name] = self._load(name)
        return self._loaded[name]

    def _load_trees(self, module):
        """The saved tree model; if this machine's pandas or scikit-learn cannot read the
        file (it was saved with other versions), train the same model again from the data."""
        try:
            return module.GradientBoostedTrees.load(self._gbt_file)
        except Exception:
            from tbrgs.data import scats       # imported here: only needed for this fallback
            data = Path(scats.RAW_XLS)
            if not data.exists():
                raise ModelLoadError(
                    f"cannot read {self._gbt_file} with the installed library versions, and "
                    "the VicRoads data file needed to train it again was not found "
                    "(see the README for where to put data.xls)") from None
            print("Note: the saved tree model was made with other library versions; "
                  "training it again from the data (about 20 s).", file=sys.stderr)
            counts = _import_from(self.evaluation_dir, "eval_data").load_counts(data)
            return module.GradientBoostedTrees().fit(counts)

    def _load(self, name: str) -> FlowPredictor:
        """Build one predictor from its files."""
        if name == "baseline":
            return ConstantPredictor(self.constant_flow)
        if name == "third":
            module = _import_from(self.evaluation_dir, "eval_models")
            model = self._load_trees(module)
            if hasattr(model.counts, "fillna"):     # a real count table
                model.counts = _fill_gaps(model.counts)
            return GbtPredictor(model)
        # lstm_gru.py sits next to the models folder, in the repo root.
        module = _import_from(self.models_dir.resolve().parent, "lstm_gru")
        try:
            models = [module.TrafficRNN.load(path) for path in self._rnn_files(name)]
        except ImportError as exc:       # PyTorch itself is missing
            raise ModelLoadError(f"cannot load the {name} models: {exc}") from None
        return RnnPredictor(models)
