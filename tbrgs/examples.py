"""Example-route table for the report: the same trip at different times and flow modes.

    python -m tbrgs.examples 2000 3002 --model lstm

Prints a Markdown table with the fastest and fifth-fastest route times and the best
route for each departure time and flow mode, so the report can show how traffic
changes the answer.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import datetime
from typing import List, Mapping, Optional, Sequence

from tbrgs.config import Config, ConfigError, load_config
from tbrgs.predictors import ModelLibrary, ModelLoadError
from tbrgs.prediction import FlowPredictor
from tbrgs.routing.network import NetworkError, RoadNetwork, load_network
from tbrgs.service import RouteService

# Tuesday 24 and Sunday 22 October 2006: a weekday peak, quiet night and a weekend.
DEFAULT_TIMES = (datetime(2006, 10, 24, 3, 0), datetime(2006, 10, 24, 8, 0),
                 datetime(2006, 10, 24, 17, 0), datetime(2006, 10, 22, 8, 0))
FLOW_MODES = ("per_approach", "summed")


def example_rows(network: RoadNetwork, predictors: Mapping[str, FlowPredictor], model: str,
                 origin: int, destination: int, times: Sequence[datetime],
                 config: Config) -> List[dict]:
    """One row per (time, flow mode): best and k-th route minutes and the best route."""
    rows = []
    for stamp in times:
        for mode in FLOW_MODES:
            service = RouteService(network, predictors, replace(config, flow_mode=mode))
            routes = service.find_routes(origin, destination, stamp, model).routes.routes
            rows.append(dict(time=stamp.strftime("%a %d %b %H:%M"), mode=mode,
                             best=routes[0].cost, last=routes[-1].cost, count=len(routes),
                             path=" -> ".join(str(site) for site in routes[0].path)))
    return rows


def format_table(rows: Sequence[dict]) -> str:
    """Markdown table of `example_rows`."""
    lines = ["| Departure | Flow mode | Fastest (min) | Slowest of the routes (min) | Best route |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['time']} | {r['mode']} | {r['best']:.2f} | "
                     f"{r['last']:.2f} ({r['count']} routes) | {r['path']} |")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """The argument parser, kept separate so tests can render its help text."""
    parser = argparse.ArgumentParser(prog="python -m tbrgs.examples")
    parser.add_argument("origin", type=int)
    parser.add_argument("destination", type=int)
    parser.add_argument("--model", default="baseline")
    parser.add_argument("--flow", type=float, default=100.0,
                        help="cars per 15 minutes for the baseline model")
    parser.add_argument("--sites", default="tbrgs/data/sites.csv")
    parser.add_argument("--edges", default="tbrgs/data/edges.csv")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--evaluation-dir", default="evaluation")
    parser.add_argument("--config", default=None)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Run from the command line; returns the exit code."""
    args = build_parser().parse_args(argv)
    try:
        library = ModelLibrary(args.models_dir, args.evaluation_dir, args.flow)
        rows = example_rows(load_network(args.sites, args.edges), library, args.model,
                            args.origin, args.destination, DEFAULT_TIMES, load_config(args.config))
    except (ValueError, ConfigError, NetworkError, ModelLoadError, KeyError) as exc:
        # str(KeyError) wraps the message in quotes; show the plain text.
        print(f"Error: {exc.args[0] if isinstance(exc, KeyError) else exc}", file=sys.stderr)
        return 1
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
