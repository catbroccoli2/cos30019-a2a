"""What the window needs from the rest of TBRGS, with no widgets in it.

Keeping input checking and the call to `RouteService` here means the tests can
cover the GUI's behaviour on a machine that has no display.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Union

from tbrgs.config import Config, load_config
from tbrgs.prediction import ConstantPredictor, FlowPredictor
from tbrgs.predictors import ModelLibrary
from tbrgs.routing.network import RoadNetwork, load_network
from tbrgs.service import RouteAnswer, RouteService

ROOT = Path(__file__).resolve().parents[2]

# The models read the real counts before the departure time, so the first three
# hours of October and the very end of the month cannot be predicted.
FIRST_DEPARTURE = datetime(2006, 10, 1, 3, 0)
LAST_DEPARTURE = datetime(2006, 10, 31, 22, 45)
INTERVAL_MINUTES = 15
DEPARTURE_FORMAT = "%Y-%m-%d %H:%M"
MOST_ROUTES = 5


@dataclass(frozen=True)
class Request:
    """One thing the user asked for, already checked and converted."""

    origin: int
    destination: int
    departure: datetime
    model: str
    flow_mode: str
    k: int
    baseline_flow: float = 100.0


@dataclass(frozen=True)
class RouteRow:
    """One line of the results table."""

    rank: int
    minutes: float
    km: float
    path: List[int]


def date_choices() -> List[str]:
    """Every day of October 2006."""
    first = datetime(2006, 10, 1)
    return [(first + timedelta(days=d)).strftime("%Y-%m-%d") for d in range(31)]


def time_choices() -> List[str]:
    """Every 15-minute departure time of a day."""
    return [f"{m // 60:02d}:{m % 60:02d}" for m in range(0, 24 * 60, INTERVAL_MINUTES)]


def parse_departure(date_text: str, time_text: str) -> datetime:
    """Turn the two input fields into a departure time the models can serve."""
    try:
        departure = datetime.strptime(f"{date_text.strip()} {time_text.strip()}",
                                      DEPARTURE_FORMAT)
    except ValueError:
        raise ValueError("Enter the date as YYYY-MM-DD and the time as HH:MM.") from None
    if departure.minute % INTERVAL_MINUTES:
        raise ValueError("The time must be on a 15-minute step, for example 08:15.")
    if not FIRST_DEPARTURE <= departure <= LAST_DEPARTURE:
        raise ValueError("The departure must be from 2006-10-01 03:00 "
                         "to 2006-10-31 22:45.")
    return departure


def site_label(site_id: int, name: str) -> str:
    """Text shown in the origin and destination lists."""
    return f"{site_id} - {name}" if name else str(site_id)


def parse_site(label: str) -> int:
    """The SCATS number at the start of a list entry or typed by the user."""
    try:
        return int(label.split("-", 1)[0].strip())
    except ValueError:
        raise ValueError("Choose a site from the list.") from None


def route_km(network: RoadNetwork, path: List[int]) -> float:
    """Length of a route, using the shortest link between each pair of sites."""
    total = 0.0
    for source, target in zip(path, path[1:]):
        total += min(link.distance_km for link in network.links
                     if (link.source, link.target) == (source, target))
    return total


class Planner:
    """The loaded road network, settings and models behind the window."""

    def __init__(self, root: Union[str, Path] = ROOT, config: Optional[Config] = None,
                 models_dir: Optional[Union[str, Path]] = None,
                 evaluation_dir: Optional[Union[str, Path]] = None) -> None:
        """Read the network and note which model files are present under `root`."""
        root = Path(root)
        self.config = config or load_config(root / "config.ini")
        self.network = load_network(root / "tbrgs" / "data" / "sites.csv",
                                    root / "tbrgs" / "data" / "edges.csv")
        self.library = ModelLibrary(models_dir or root / "models",
                                    evaluation_dir or root / "evaluation")

    def site_labels(self) -> List[str]:
        """All sites in number order, ready for a drop-down list."""
        return [site_label(i, self.network.sites[i].name) for i in sorted(self.network.sites)]

    def model_names(self) -> List[str]:
        """Models whose files are present."""
        return list(self.library)

    def _predictor(self, request: Request) -> FlowPredictor:
        """The predictor for a request; the baseline takes the user's constant flow."""
        if request.model == "baseline":
            return ConstantPredictor(request.baseline_flow)
        if request.model not in self.library:
            raise ValueError(f"The {request.model} model files are not installed. "
                             f"Available: {', '.join(self.model_names())}.")
        return self.library[request.model]

    def find(self, request: Request) -> RouteAnswer:
        """Run one route search with the settings chosen in the window."""
        if request.origin == request.destination:
            raise ValueError("Origin and destination are the same site.")
        if not 1 <= request.k <= max(MOST_ROUTES, self.config.k):
            raise ValueError(f"Ask for 1 to {max(MOST_ROUTES, self.config.k)} routes.")
        config = replace(self.config, flow_mode=request.flow_mode, k=request.k)
        service = RouteService(self.network, {request.model: self._predictor(request)}, config)
        return service.find_routes(request.origin, request.destination,
                                   request.departure, request.model)

    def rows(self, answer: RouteAnswer) -> List[RouteRow]:
        """The results table for an answer, fastest route first."""
        return [RouteRow(rank, route.cost, route_km(self.network, route.path), route.path)
                for rank, route in enumerate(answer.routes.routes, start=1)]
