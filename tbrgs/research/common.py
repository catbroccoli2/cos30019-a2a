"""Shared pieces for the research experiments (COS30019 A2B, Mahesh).

travel_minutes() is a reference copy of the lecturer's conversion so the experiments can run
before Ahmed's travel-time module is merged; tests check both give the same numbers, and the
experiments import Ahmed's version instead once it exists (see _travel_impl).

Flow definitions (all in cars per hour, 15-minute count x 4). The tutor's answer: follow the
conversion document, so the flow is taken at the STARTING intersection A of link A -> B.
    "A_site"      all detectors of A summed (accumulated volume at A)
    "A_average"   A's summed volume divided by its number of detectors (average approach):
                  the team default, as the tutor asked to average before capping
    "A_approach"  the single detector at A on B's side (edges.csv from_approach): the link's
                  own road at A (it counts cars arriving at A from B, the opposite direction)
For comparison only (the brief's site-B reading):
    "B_approach"  detector at B facing A (counts the cars driving A -> B)
    "B_site"      all detectors of B summed
Whatever is still above 1,500 cars/h after that is capped (speed 32 km/h): the documented
assumption for the few values left.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

from ..data import scats
from ..graph import build_graph

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
DEFINITIONS = ["A_site", "A_average", "A_approach"]
REFERENCE = "A_average"          # the definition the router uses (tutor: average first, then cap)
DEF_LABEL = {"A_site": "Summed at A",
             "A_average": "Average approach at A",
             "A_approach": "Link detector at A",
             "B_approach": "Detector at B facing A",
             "B_site": "Summed at B (brief)"}

SPEED_LIMIT = 60.0      # km/h
DELAY_MIN = 0.5         # 30 s per intersection, added once per link (at the arriving intersection)
CAPACITY = 1500.0       # cars/h at 32 km/h, the top of the parabola
# flow = A*speed^2 + B*speed. The document prints A = -1.4648375; like the router
# (tbrgs/travel/time_model.py) we use -1.46484375, which puts the peak exactly at 1,500 veh/h
# and 32 km/h (A = -B^2 / (4 * 1500)). The two differ in the 7th digit.
A_COEF, B_COEF = -1.46484375, 93.75


def speed_from_flow(flow_per_hour):
    """Under-capacity branch of flow = -1.4648375 s^2 + 93.75 s, capped at 60 km/h.

    Flow above capacity is capped at 1,500 (team decision, waiting for the tutor), giving 32 km/h.
    """
    q = np.clip(np.asarray(flow_per_hour, dtype=float), 0, CAPACITY)
    disc = np.clip(B_COEF ** 2 + 4 * A_COEF * q, 0, None)       # b^2 - 4ac with c = -q
    s = (-B_COEF - np.sqrt(disc)) / (2 * A_COEF)                # the larger root (A < 0): under capacity
    return np.minimum(s, SPEED_LIMIT)


def travel_minutes(distance_km, flow_per_hour):
    """Minutes to cross a link: distance / speed + 30 s intersection delay."""
    return np.asarray(distance_km) / speed_from_flow(flow_per_hour) * 60 + DELAY_MIN


def _travel_impl():
    """The router's own function (tbrgs/travel/time_model.py) when it is present, so research and
    routing share one formula; else the reference copy above (identical numbers)."""
    try:
        from ..travel.time_model import link_travel_minutes
    except ImportError:
        return travel_minutes
    vec = np.vectorize(lambda d, q: link_travel_minutes(float(d), max(float(q), 0.0)), otypes=[float])
    return lambda distance_km, flow: vec(distance_km, flow)


# --------------------------------------------------------------------------- flows per link
def profile_fill(grid: np.ndarray, train_only: bool = False) -> np.ndarray:
    """Fill NaN (removed days) with the same row's average for that weekday and time of day.

    Used only to give every link a flow on every slot in the routing experiments; the
    prediction-error experiment never scores a filled value.
    """
    slots = np.arange(grid.shape[1])
    tod = slots % scats.STEPS_PER_DAY
    wd = (scats.START + pd.to_timedelta(slots // scats.STEPS_PER_DAY, unit="D")).day_of_week.to_numpy()
    use = slots < 20 * scats.STEPS_PER_DAY if train_only else np.ones_like(slots, dtype=bool)
    out = grid.copy()
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for w in range(7):
                for t in range(scats.STEPS_PER_DAY):
                    cols = (wd == w) & (tod == t)
                    mean = np.nanmean(grid[:, cols & use], axis=1)
                    block = out[:, cols]
                    out[:, cols] = np.where(np.isnan(block), mean[:, None], block)
    return np.nan_to_num(out, nan=0.0)


class LinkFlows:
    """Hourly flow on every directed link for every slot, under each flow definition."""

    def __init__(self, edges: pd.DataFrame | None = None, det_grid=None, det_keys=None):
        self.edges = build_graph.build_edges() if edges is None else edges
        if det_grid is None:
            det_grid, det_keys = scats.to_grid(level="approach")
        self.det_keys = det_keys
        self.det_index = {k: i for i, k in enumerate(det_keys)}
        self.set_detector_counts(det_grid)

    def set_detector_counts(self, det_grid: np.ndarray, fill: bool = True):
        """det_grid: detectors x slots counts per 15 min (observed or predicted)."""
        g = profile_fill(det_grid) if fill else np.nan_to_num(det_grid)
        sites = sorted({k[0] for k in self.det_keys})
        site_rows = {s: [i for i, k in enumerate(self.det_keys) if k[0] == s] for s in sites}
        site_sum = {s: g[r].sum(axis=0) for s, r in site_rows.items()}
        e = self.edges
        self.n_detectors = {s: len(r) for s, r in site_rows.items()}
        self.flow = {
            "A_average": np.vstack([site_sum[a] / len(site_rows[a]) for a in e.from_site]),
            "B_approach": np.vstack([g[self.det_index[(b, ap)]] for b, ap in zip(e.to_site, e.to_approach)]),
            "A_approach": np.vstack([g[self.det_index[(a, ap)]] for a, ap in zip(e.from_site, e.from_approach)]),
            "B_site": np.vstack([site_sum[b] for b in e.to_site]),
            "A_site": np.vstack([site_sum[a] for a in e.from_site]),
        }
        for k in self.flow:
            self.flow[k] = self.flow[k] * 4.0     # cars per hour
        return self

    def minutes(self, definition: str, slot: int) -> np.ndarray:
        """Travel minutes of every edge (row order of self.edges) at one departure slot."""
        return _travel_impl()(self.edges.distance_km.to_numpy(), self.flow[definition][:, slot])


# --------------------------------------------------------------------------- routing
def graph_with(edges: pd.DataFrame, minutes: np.ndarray):
    import networkx as nx
    g = nx.DiGraph()
    for (a, b), w in zip(zip(edges.from_site, edges.to_site), minutes):
        g.add_edge(int(a), int(b), w=float(w))
    return g


def top_k(g, origin: int, dest: int, k: int = 5):
    """k cheapest loop-free routes (Yen's algorithm via networkx). [(minutes, path), ...]"""
    import networkx as nx
    out = []
    for path in nx.shortest_simple_paths(g, origin, dest, weight="w"):
        out.append((nx.path_weight(g, path, "w"), tuple(path)))
        if len(out) == k:
            break
    return out


def path_cost(g, path) -> float:
    return float(sum(g[u][v]["w"] for u, v in zip(path, path[1:])))


def od_pairs(n: int = 20, seed: int = 7, include=((2000, 3002),)):
    """The brief's example plus n random origin-destination pairs at least 3 km apart (fixed seed)."""
    sites = scats.load_sites()
    pos = {int(r.site): (r.lat, r.lon) for r in sites.itertuples()}
    rng = np.random.default_rng(seed)
    ids = sorted(pos)
    pairs = list(include)
    while len(pairs) < n + len(include):
        a, b = map(int, rng.choice(ids, 2, replace=False))
        if (a, b) not in pairs and build_graph.haversine_km(*pos[a], *pos[b]) >= 3:
            pairs.append((a, b))
    return pairs


def hhmm(slot: int) -> str:
    t = slot % scats.STEPS_PER_DAY
    return f"{t // 4:02d}:{t % 4 * 15:02d}"


def ensure_out():
    os.makedirs(OUT, exist_ok=True)
    return OUT


def fmt(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"
