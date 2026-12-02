"""`find_routes`: the one call the GUI and the command line make.

Pipeline for one request:
    predicted counts -> hourly flow -> speed -> link travel time
    -> 2A Problem -> k cheapest routes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional

from route_finder.heuristics import straight_line_heuristic, underestimated_edges
from tbrgs.config import Config
from tbrgs.prediction import FlowPredictor
from tbrgs.routing.network import RoadNetwork
from tbrgs.routing.topk import RouteSet, top_k_routes
from tbrgs.travel.time_model import link_flow


@dataclass(frozen=True)
class RouteAnswer:
    """The routes for one request and how they were found."""

    routes: RouteSet
    heuristic: str        # "straight_line" or "none"
    model: str


def _no_heuristic(_state: int) -> float:
    """h(n) = 0, so the search becomes uniform-cost and always optimal."""
    return 0.0


class RouteService:
    """Holds the road network, the available predictors and the settings."""

    def __init__(self, network: RoadNetwork, predictors: Dict[str, FlowPredictor],
                 config: Config) -> None:
        """`predictors` maps a model name (as used in config.ini) to its predictor."""
        self.network = network
        self.predictors = predictors
        self.config = config

    def find_routes(self, origin: int, destination: int, timestamp: datetime,
                    model: Optional[str] = None) -> RouteAnswer:
        """Return the `config.k` fastest routes from origin to destination.

        `model` names a predictor (default from config.ini). Every link uses the
        flow predicted for `timestamp`, a known simplification: traffic is not
        re-predicted as the trip progresses.
        """
        name = model or self.config.default_model
        if name not in self.predictors:
            raise KeyError(f"model {name!r} is not available "
                           f"(have: {', '.join(sorted(self.predictors))})")
        predictor = self.predictors[name]

        def flow_at_site(site: int) -> float:
            """Hourly flow predicted for the links leaving `site` at `timestamp`."""
            counts = predictor.predict_approaches(site, timestamp)
            return link_flow(counts, self.config.flow_mode)

        problem = self.network.build_problem(
            origin, destination, flow_at_site,
            self.config.speed_limit_kmh, self.config.delay_seconds)

        # The straight-line heuristic is only safe when no edge is shorter than
        # the straight line between its ends (the brief warns coordinates may
        # not match the map). Otherwise fall back to h = 0, which is always safe.
        if underestimated_edges(problem.graph):
            heuristic, label = _no_heuristic, "none"
        else:
            heuristic, label = straight_line_heuristic(problem), "straight_line"

        routes = top_k_routes(problem, self.config.k, heuristic)
        return RouteAnswer(routes=routes, heuristic=label, model=name)
