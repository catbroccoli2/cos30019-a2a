"""Command line for TBRGS.

    python -m tbrgs <origin> <destination> [--time "2006-10-10 08:00"]
                    [--model baseline|lstm|gru|third] [--flow CARS_PER_15_MIN]
                    [--sites tbrgs/data/sites.csv] [--edges tbrgs/data/edges.csv]
                    [--models-dir models] [--evaluation-dir evaluation] [--config config.ini]

``baseline`` is a constant stand-in (cars per 15 minutes set with ``--flow``) that
ignores ``--time``. ``lstm``, ``gru`` and ``third`` use the trained models and are
offered only when their files exist (see tbrgs/predictors.py).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from typing import List, Optional

from tbrgs.config import ConfigError, load_config
from tbrgs.predictors import ModelLibrary, ModelLoadError
from tbrgs.routing.network import NetworkError, load_network
from tbrgs.service import RouteAnswer, RouteService

TIME_FORMAT = "%Y-%m-%d %H:%M"


def build_parser() -> argparse.ArgumentParser:
    """The argument parser, kept separate so tests can inspect it."""
    parser = argparse.ArgumentParser(prog="python -m tbrgs",
                                     description="Find the fastest routes between two SCATS sites.")
    parser.add_argument("origin", type=int, help="SCATS site number to start from")
    parser.add_argument("destination", type=int, help="SCATS site number to reach")
    parser.add_argument("--sites", default="tbrgs/data/sites.csv",
                        help="sites.csv (site,lat,lon,name)")
    parser.add_argument("--edges", default="tbrgs/data/edges.csv",
                        help="edges.csv (from_site,to_site,distance_km,road)")
    parser.add_argument("--models-dir", default="models", help="folder with the saved LSTM/GRU models")
    parser.add_argument("--evaluation-dir", default="evaluation",
                        help="folder with Faisal's code and outputs/gbt_model.joblib")
    parser.add_argument("--time", default="2006-10-10 08:00",
                        help='departure time as "YYYY-MM-DD HH:MM", inside October 2006')
    parser.add_argument("--model", default=None, help="baseline, lstm, gru or third (default from config.ini)")
    parser.add_argument("--flow", type=float, default=100.0,
                        help="cars per 15 minutes for the constant stand-in predictor")
    parser.add_argument("--config", default=None, help="path to config.ini")
    return parser


def format_answer(answer: RouteAnswer, origin: int, destination: int) -> str:
    """Render the routes as text, cheapest first."""
    lines = [f"{origin} -> {destination}  model={answer.model}  "
             f"heuristic={answer.heuristic}  nodes={answer.routes.nodes_created}"]
    if not answer.routes.routes:
        lines.append("No route found.")
    for rank, route in enumerate(answer.routes.routes, start=1):
        lines.append(f"{rank}. {route.cost:.2f} min: "
                     + " -> ".join(str(site) for site in route.path))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Run the command line; returns the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        departure = datetime.strptime(args.time, TIME_FORMAT)
        config = load_config(args.config)
        network = load_network(args.sites, args.edges)
        library = ModelLibrary(args.models_dir, args.evaluation_dir, args.flow)
        service = RouteService(network, library, config)
        answer = service.find_routes(args.origin, args.destination, departure, args.model)
    except (ValueError, ConfigError, NetworkError, ModelLoadError, KeyError) as exc:
        # str(KeyError) wraps the message in quotes; show the plain text.
        print(f"Error: {exc.args[0] if isinstance(exc, KeyError) else exc}", file=sys.stderr)
        return 1
    print(format_answer(answer, args.origin, args.destination))
    return 0


if __name__ == "__main__":
    sys.exit(main())
