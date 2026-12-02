"""The interface between the traffic models and the route finder.

Ramy's LSTM and GRU and Faisal's third model are wrapped so that the router
only needs one question answered: how many cars will pass each approach of a
site in the 15 minutes starting at a given time?
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Protocol


class FlowPredictor(Protocol):
    """Anything that can predict 15-minute car counts for a SCATS site."""

    def predict_approaches(self, site: int, timestamp: datetime) -> List[float]:
        """Predicted cars per 15 minutes for each approach of `site`."""


class ConstantPredictor:
    """Predicts the same count everywhere. A stand-in until real models exist,
    and a fixed input for tests."""

    def __init__(self, cars_per_15_min: float) -> None:
        """Store the count; a negative count is rejected."""
        if cars_per_15_min < 0:
            raise ValueError("a car count cannot be negative")
        self.cars_per_15_min = cars_per_15_min

    def predict_approaches(self, site: int, timestamp: datetime) -> List[float]:
        """One approach whose count is the constant, for any site and time."""
        return [self.cars_per_15_min]


class RnnPredictor:
    """Adapts Ramy's trained `TrafficRNN` models (lstm_gru.py) to `FlowPredictor`.

    `models` are loaded TrafficRNN objects of the same kind, usually one per
    seed. Their predictions are averaged, which is steadier than one seed.
    Each model must offer `prep.dets` (a list of (site, approach) pairs) and
    `predict(site, timestamp, approach=...)` giving cars per 15 minutes.
    """

    def __init__(self, models: list) -> None:
        """Keep the models; at least one is needed."""
        if not models:
            raise ValueError("RnnPredictor needs at least one trained model")
        self.models = models

    def predict_approaches(self, site: int, timestamp: datetime) -> List[float]:
        """Seed-averaged prediction for every detector (approach) of `site`."""
        approaches = sorted(a for s, a in self.models[0].prep.dets if s == int(site))
        if not approaches:
            raise ValueError(f"the model has no detectors for site {site}")
        stamp = timestamp.strftime("%Y-%m-%d %H:%M")
        return [sum(m.predict(site, stamp, approach=a) for m in self.models) / len(self.models)
                for a in approaches]
