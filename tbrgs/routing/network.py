"""The road network of SCATS sites, and its conversion to a 2A Problem.

Two CSV files describe the network (written by hand from the VicRoads map):

``sites.csv``   columns ``site,lat,lon,name``
``edges.csv``   columns ``from_site,to_site,distance_km,road``, plus an optional
                ``oneway`` column (1 means only from_site -> to_site).

Every edge is a two-way road unless it is marked one-way. A file may list both
directions itself; the reverse is only added when it is missing.

To reuse the 2A engine, sites become graph nodes and each directed edge costs
the travel time in minutes at the flow predicted for the site it leaves. Node
coordinates are scaled so that straight-line distance equals the travel time
at the speed limit with no delay, which is exactly what 2A's
`straight_line_heuristic` needs.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple, Union

from route_finder.graph import Graph
from route_finder.problem import Problem
from tbrgs.travel.time_model import link_travel_minutes

KM_PER_DEGREE_LAT = 110.574
KM_PER_DEGREE_LON_AT_EQUATOR = 111.320


class NetworkError(ValueError):
    """Raised when the site or edge files are unusable."""


@dataclass(frozen=True)
class Site:
    """A SCATS intersection."""

    site_id: int
    lat: float
    lon: float
    name: str


@dataclass(frozen=True)
class Link:
    """One directed road link between two sites."""

    source: int
    target: int
    distance_km: float
    road: str


class RoadNetwork:
    """Sites and links, independent of any traffic prediction."""

    def __init__(self, sites: List[Site], links: List[Link]) -> None:
        """Check that every link joins known sites and has a positive length."""
        if not sites:
            raise NetworkError("the network needs at least one site")
        self.sites: Dict[int, Site] = {site.site_id: site for site in sites}
        if len(self.sites) != len(sites):
            raise NetworkError("a site number appears more than once")
        for link in links:
            for end in (link.source, link.target):
                if end not in self.sites:
                    raise NetworkError(f"link {link.source}->{link.target} uses "
                                       f"unknown site {end}")
            if link.distance_km <= 0:
                raise NetworkError(f"link {link.source}->{link.target} needs a "
                                   "positive distance")
        self.links = links
        self._centre_lat = sum(s.lat for s in sites) / len(sites)
        self._centre_lon = sum(s.lon for s in sites) / len(sites)

    def local_km(self, site_id: int) -> Tuple[float, float]:
        """Site position in km east and north of the network's centre.

        An equirectangular projection is accurate to well under 1% over a
        suburb the size of Boroondara.
        """
        site = self.sites[site_id]
        x = ((site.lon - self._centre_lon) * KM_PER_DEGREE_LON_AT_EQUATOR
             * math.cos(math.radians(self._centre_lat)))
        y = (site.lat - self._centre_lat) * KM_PER_DEGREE_LAT
        return x, y

    def build_problem(self, origin: int, destination: int,
                      flow_at_site: Callable[[int], float],
                      speed_limit_kmh: float = 60.0,
                      delay_seconds: float = 30.0) -> Problem:
        """Make a 2A Problem whose edge costs are travel times in minutes.

        `flow_at_site(site)` gives the hourly flow used for every link that
        leaves `site` (the conversion document takes the flow at the start).
        """
        for end in (origin, destination):
            if end not in self.sites:
                raise NetworkError(f"unknown site {end}")

        graph = Graph()
        # Minutes at the speed limit = km * 60 / limit, so scale km by that.
        scale = 60.0 / speed_limit_kmh
        for site_id in sorted(self.sites):
            x, y = self.local_km(site_id)
            graph.add_node(site_id, x * scale, y * scale)

        flows = {site_id: flow_at_site(site_id) for site_id in self.sites}
        for link in self.links:
            minutes = link_travel_minutes(link.distance_km, flows[link.source],
                                          speed_limit_kmh, delay_seconds)
            graph.add_edge(link.source, link.target, minutes)
        return Problem(graph, origin, [destination])


def _read_rows(path: Union[str, Path], required: List[str]) -> List[Dict[str, str]]:
    """Read a CSV file and check it has the required columns."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            missing = [name for name in required if name not in (reader.fieldnames or [])]
            if missing:
                raise NetworkError(f"{path}: missing column(s) {', '.join(missing)}")
            return list(reader)
    except OSError as exc:
        raise NetworkError(f"cannot read {path}: {exc.strerror}") from None


def load_network(sites_path: Union[str, Path], edges_path: Union[str, Path]) -> RoadNetwork:
    """Read `sites.csv` and `edges.csv` into a RoadNetwork."""
    try:
        sites = [Site(int(row["site"]), float(row["lat"]), float(row["lon"]),
                      row.get("name", ""))
                 for row in _read_rows(sites_path, ["site", "lat", "lon"])]
        rows = _read_rows(edges_path, ["from_site", "to_site", "distance_km"])
        listed = {(int(r["from_site"]), int(r["to_site"])) for r in rows}
        links: List[Link] = []
        for row in rows:
            a, b = int(row["from_site"]), int(row["to_site"])
            distance, road = float(row["distance_km"]), row.get("road", "")
            links.append(Link(a, b, distance, road))
            one_way = row.get("oneway", "0").strip() in ("1", "true", "True")
            # A file may list both directions itself; only add a missing reverse.
            if not one_way and (b, a) not in listed:
                links.append(Link(b, a, distance, road))
    except NetworkError:
        raise
    except ValueError as exc:
        raise NetworkError(f"bad number in the network files: {exc}") from None
    return RoadNetwork(sites, links)
