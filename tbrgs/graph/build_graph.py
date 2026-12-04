"""Road graph for the 40 SCATS sites (COS30019 A2B, Mahesh).

    python -m tbrgs.graph.build_graph

Writes tbrgs/data/sites.csv and tbrgs/data/edges.csv (where the router loads them:
load_network("tbrgs/data/sites.csv", "tbrgs/data/edges.csv")), plus graph_check.md and
fig_graph.png in this folder.

No edge list was provided, so the graph is built by hand from three sources:
  1. the road names inside each detector description ("BURKE_RD N of CANTERBURY_RD"): sites
     that share a road are linked to their nearest neighbours along that road;
  2. the VicRoads Boroondara map (IBM_data_Bor.pdf) to check the order of sites along a road;
  3. Melbourne geography for the few places where a road changes name (Victoria St becomes
     Barkers Rd over the Yarra, Union Rd becomes Warrigal Rd, Whitehorse Rd becomes Maroondah
     Hwy, Burwood Rd continues as Camberwell Rd at Camberwell Junction, High St Glen Iris
     becomes High Street Rd at Warrigal Rd).
Only the 40 sites with data are nodes. A link may pass intersections that have no data;
that is a stated simplification.

Each corridor below is an ordered list of sites along one road; consecutive sites become a
two-way link. `kind` is "road" when every site on the corridor names that road in its detector
descriptions, and "inferred" when the link relies on point 3 or on a short connecting road
that has no detector; inferred links carry a note so they can be reviewed (Ahmed).

edges.csv has one row per DIRECTED link A -> B:
    from_site, to_site, distance_km, road, kind, note,
    to_approach    detector at B on A's side: it counts cars arriving at B from A, i.e. the
                   traffic on this link in this direction (the brief's "volume at site B",
                   per approach)
    from_approach  detector at A on B's side: it counts cars arriving at A from B (the
                   opposite direction of the same link; the conversion document's "starting
                   site", per approach)
    to_match / from_match  how the detector was chosen: "road+side" (same road, facing the
                   other site), "side" (facing the other site, different road name) or
                   "only" (the site has one detector)
distance_km is the straight-line (great-circle) distance between site centres. Straight-line
distance keeps the A* heuristic (straight line / 60 km/h) admissible and consistent.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

from ..data import scats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), "data")      # tbrgs/data

# (display road name, detector road names that count as this road, ordered sites, kind, note)
CORRIDORS = [
    ("BURKE_RD", {"BURKE_RD"}, [2825, 4030, 4032, 4034, 4035, 3120, 4040, 4043], "road", ""),
    ("UNION_RD/WARRIGAL_RD", {"UNION_RD", "WARRIGAL_RD"}, [2200, 3126, 3682, 2000, 3685, 970], "road",
     "Union Rd continues south as Warrigal Rd at Canterbury Rd (2200-3126)"),
    ("CANTERBURY_RD", {"CANTERBURY_RD"}, [3120, 3122, 3127, 3126], "road", ""),
    ("BALWYN_RD", {"BALWYN_RD"}, [3180, 4057, 4063, 3127], "road", ""),
    ("DONCASTER_RD", {"DONCASTER_RD"}, [4030, 4051, 3180], "road", ""),
    ("BULLEEN_RD", {"BULLEEN_RD"}, [4051, 2827], "road", ""),
    ("EASTERN_FWY", {"EASTERN_FWY", "OFFRAMP_EASTERN_FWY", "BURKE_RD"}, [2825, 2827], "road",
     "freeway between the Burke Rd and Bulleen Rd interchanges"),
    ("HIGH_ST (Kew)", {"HIGH_ST"}, [3001, 3662, 4335, 4321, 4030], "road", ""),
    ("HARP_RD/BELMORE_RD", {"HARP_RD", "BELMORE_RD"}, [4321, 4032, 4057], "road",
     "Harp Rd becomes Belmore Rd at Burke Rd (4032)"),
    ("WHITEHORSE_RD/MAROONDAH_HWY", {"WHITEHORSE_RD", "MAROONDAH_HWY"}, [4034, 4063, 2200], "road",
     "Whitehorse Rd becomes Maroondah Hwy at Union Rd (2200)"),
    ("BARKERS_RD", {"BARKERS_RD", "VICTORIA_ST"}, [4821, 3001, 3002, 4035], "road",
     "Victoria St crosses the Yarra (Victoria Bridge) and becomes Barkers Rd (4821-3001)"),
    ("PRINCESS_ST", {"PRINCESS_ST"}, [2820, 3662], "road", ""),
    ("DENMARK_ST/POWER_ST", {"DENMARK_ST", "POWER_ST"}, [3662, 3002, 4263], "road",
     "Denmark St continues south of Barkers Rd as Power St"),
    ("CHURCH_ST", {"CHURCH_ST", "BRIDGE_RD"}, [3001, 4262], "road",
     "Church St (Hawthorn) runs from Barkers Rd to Burwood Rd/Bridge Rd"),
    ("BURWOOD_RD/CAMBERWELL_RD", {"BURWOOD_RD", "CAMBERWELL_RD", "BRIDGE_RD"},
     [4262, 4263, 4264, 4266, 4040, 3812], "road",
     "Burwood Rd meets Camberwell Rd at Camberwell Junction (4040)"),
    ("GLENFERRIE_RD", {"GLENFERRIE_RD"}, [4324, 4264, 4270], "road", ""),
    ("RIVERSDALE_RD", {"RIVERSDALE_RD"}, [4270, 4272, 4040, 3804, 3682], "road", ""),
    ("TRAFALGAR_RD", {"TRAFALGAR_RD"}, [3804, 3812], "road", ""),
    ("TOORONGA_RD", {"TOORONGA_RD"}, [4272, 4273], "road", ""),
    ("TOORAK_RD/BURWOOD_HWY", {"TOORAK_RD", "BURWOOD_HWY"}, [4273, 4043, 2000], "road",
     "Toorak Rd becomes Burwood Hwy at Warrigal Rd (2000)"),
    ("COTHAM_RD", {"COTHAM_RD"}, [4324, 4034], "road", ""),
    # inferred links: no detector names the connecting road at one end
    ("COTHAM_RD", {"COTHAM_RD", "HIGH_ST", "STUDLEY PARK_RD"}, [3662, 4324], "inferred",
     "Cotham Rd starts at Kew Junction (3662); no Cotham Rd detector there"),
    ("HIGH_ST (Glen Iris)/HIGH STREET_RD", {"HIGH_ST", "HIGH STREET_RD"}, [2846, 970], "inferred",
     "High St (Glen Iris) becomes High Street Rd at Warrigal Rd; long link, no data sites between"),
    ("HIGH_ST/BURKE_RD (Glen Iris)", {"HIGH_ST", "S.E.ARTERIAL"}, [2846, 4043], "inferred",
     "High St west to Burke Rd, then Burke Rd north to Toorak Rd; detector-less intersection on the way"),
    ("MADDEN_GV/BRIDGE_RD", {"MADDEN_GV", "SWAN_ST", "BRIDGE_RD"}, [4812, 4262], "inferred",
     "4812 (Swan St/Madden Gv) shares no road with any other data site; joined to the nearest site "
     "so that it is reachable"),
]


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _unit(dlat, dlon, lat):
    """Unit vector (north, east) in km-space from a lat/lon difference."""
    n, e = dlat * 111.32, dlon * 111.32 * math.cos(math.radians(lat))
    norm = math.hypot(n, e) or 1.0
    return n / norm, e / norm


def facing_detector(app: pd.DataFrame, site: int, toward: tuple, at: tuple, roads: set):
    """Detector of `site` that sits on the side facing the point `toward` (lat, lon).

    A detector "N of" the intersection sits north of it and counts traffic arriving from the
    north, so the right detector for traffic coming from a site to the north is the "N" one.
    Score = cosine between the detector's side and the direction to the other site, +0.5 if the
    detector's road is one of the corridor's road names.
    Returns (approach, match) where match is "road+side", "side" or "only".
    """
    dets = app[app["site"] == site]
    if len(dets) == 1:
        return int(dets["approach"].iloc[0]), "only"
    want = _unit(toward[0] - at[0], toward[1] - at[1], at[0])
    best, best_score, best_road = None, -9.0, False
    for r in dets.itertuples():
        vec = scats._DIR_VEC.get(r.direction)
        if vec is None:   # no direction in the description: use its offset from the site centre
            vec = _unit(r.lat - at[0], r.lon - at[1], at[0])
        on_road = r.road in roads
        score = vec[0] * want[0] + vec[1] * want[1] + (0.5 if on_road else 0.0)
        if score > best_score:
            best, best_score, best_road = int(r.approach), score, on_road
    return best, "road+side" if best_road else "side"


def build_edges(sites: pd.DataFrame | None = None, app: pd.DataFrame | None = None) -> pd.DataFrame:
    sites = scats.load_sites() if sites is None else sites
    app = scats.load_approaches() if app is None else app
    pos = {int(r.site): (r.lat, r.lon) for r in sites.itertuples()}
    missing = {s for _, _, seq, _, _ in CORRIDORS for s in seq} - set(pos)
    if missing:
        raise ValueError(f"Corridors use sites with no data: {sorted(missing)}")
    rows, seen = [], set()
    for road, names, seq, kind, note in CORRIDORS:
        for a, b in zip(seq, seq[1:]):
            for u, v in ((a, b), (b, a)):
                if (u, v) in seen:
                    raise ValueError(f"Link {u}->{v} defined twice")
                seen.add((u, v))
                to_app, to_match = facing_detector(app, v, pos[u], pos[v], names)
                from_app, from_match = facing_detector(app, u, pos[v], pos[u], names)
                rows.append(dict(from_site=u, to_site=v,
                                 distance_km=round(haversine_km(*pos[u], *pos[v]), 4),
                                 road=road, kind=kind, to_approach=to_app, to_match=to_match,
                                 from_approach=from_app, from_match=from_match, note=note))
    return pd.DataFrame(rows)


def to_networkx(edges: pd.DataFrame, weight: str = "distance_km"):
    import networkx as nx
    g = nx.DiGraph()
    for r in edges.itertuples():
        g.add_edge(int(r.from_site), int(r.to_site), **{weight: getattr(r, weight)}, road=r.road)
    return g


def write_2a_problem(path: str, sites: pd.DataFrame, edges: pd.DataFrame, cost: dict,
                     origin: int, destinations: list[int]) -> None:
    """Write a problem in the Assignment 2A text format (Nodes / Edges / Origin / Destinations).

    Node coordinates are (lon, lat) and `cost` maps (from_site, to_site) -> edge cost (e.g. minutes).
    Lets the unchanged 2A program be run on a Boroondara graph for testing.
    """
    lines = ["Nodes:"]
    lines += [f"{int(r.site)}: ({r.lon:.5f},{r.lat:.5f})" for r in sites.itertuples()]
    lines.append("Edges:")
    lines += [f"({int(r.from_site)},{int(r.to_site)}): {cost[(int(r.from_site), int(r.to_site))]:.4f}"
              for r in edges.itertuples()]
    lines += ["Origin:", str(origin), "Destinations:", "; ".join(str(d) for d in destinations)]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def check(edges: pd.DataFrame, sites: pd.DataFrame) -> list[str]:
    """Sanity checks; returns report lines and raises on a hard failure."""
    import networkx as nx
    g = to_networkx(edges)
    out = []
    nodes = set(sites["site"].astype(int))
    if set(g.nodes) != nodes:
        raise AssertionError(f"Sites without links: {sorted(nodes - set(g.nodes))}")
    if not nx.is_strongly_connected(g):
        raise AssertionError("Graph is not strongly connected")
    for r in edges.itertuples():
        if not ((edges.from_site == r.to_site) & (edges.to_site == r.from_site)).any():
            raise AssertionError(f"Link {r.from_site}->{r.to_site} has no reverse")
    deg = dict(g.out_degree())
    out.append(f"- {g.number_of_nodes()} sites, {g.number_of_edges()} directed links "
               f"({g.number_of_edges() // 2} two-way roads), strongly connected: yes")
    out.append(f"- Links per site: min {min(deg.values())}, median {int(np.median(list(deg.values())))}, "
               f"max {max(deg.values())}; dead ends (one neighbour): "
               f"{', '.join(str(s) for s, d in sorted(deg.items()) if d == 1)}")
    out.append(f"- Link length: min {edges.distance_km.min():.2f} km, median {edges.distance_km.median():.2f} km, "
               f"max {edges.distance_km.max():.2f} km")
    p = nx.shortest_path(g, 2000, 3002, weight="distance_km")
    km = nx.path_weight(g, p, "distance_km")
    out.append(f"- Brief's example 2000 -> 3002 exists. Shortest by distance: {' - '.join(map(str, p))} "
               f"({km:.2f} km)")
    n5 = []
    for k, path in enumerate(nx.shortest_simple_paths(g, 2000, 3002, weight="distance_km")):
        n5.append(f"  {k + 1}. {' - '.join(map(str, path))} ({nx.path_weight(g, path, 'distance_km'):.2f} km)")
        if k == 4:
            break
    out.append("- Five shortest loop-free routes 2000 -> 3002 by distance (Yen's algorithm, for Ahmed to compare):")
    out += n5
    weak = edges[(edges.to_match != "road+side")][["from_site", "to_site", "to_approach", "to_match"]]
    out.append(f"- Directed links whose B-side detector is not on the same road: {len(weak)} "
               "(single-detector sites or a road-name change); listed in edges.csv")
    return out


def plot(edges: pd.DataFrame, sites: pd.DataFrame, path: str):
    from .. import plotstyle as ps
    ps.setup()
    plt = ps.plt
    pos = {int(r.site): (r.lon, r.lat) for r in sites.itertuples()}
    fig, ax = plt.subplots(figsize=(7.5, 6.8))
    done = set()
    for r in edges.itertuples():
        key = tuple(sorted((r.from_site, r.to_site)))
        if key in done:
            continue
        done.add(key)
        (x1, y1), (x2, y2) = pos[r.from_site], pos[r.to_site]
        ax.plot([x1, x2], [y1, y2], color=ps.SERIES[0] if r.kind == "road" else ps.SERIES[1],
                linewidth=1.6, linestyle="-" if r.kind == "road" else "--", zorder=1)
    xs, ys = zip(*pos.values())
    ax.scatter(xs, ys, s=22, color=ps.TEXT, zorder=2, edgecolor="white", linewidth=0.8)
    for s, (x, y) in pos.items():
        ax.annotate(str(s), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7, color=ps.TEXT)
    ax.plot([], [], color=ps.SERIES[0], label="Link along a named road")
    ax.plot([], [], color=ps.SERIES[1], linestyle="--", label="Inferred link (see note in edges.csv)")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_aspect(1 / math.cos(math.radians(-37.82)))
    ax.ticklabel_format(useOffset=False)
    ax.set(xlabel="Longitude", ylabel="Latitude")
    ax.set_title("TBRGS road graph: 40 SCATS sites with data")
    fig.savefig(path)
    plt.close(fig)


def main():
    sites = scats.load_sites()
    edges = build_edges(sites)
    sites[["site", "name", "lat", "lon", "n_approaches"]].to_csv(os.path.join(DATA_DIR, "sites.csv"), index=False)
    edges.to_csv(os.path.join(DATA_DIR, "edges.csv"), index=False)
    lines = ["# Road graph check (generated by `python -m tbrgs.graph.build_graph`)", ""] + check(edges, sites)
    lines += ["", "## Inferred links (please review)", ""]
    inf = edges[(edges.kind == "inferred") & (edges.from_site < edges.to_site)]
    lines += [f"- {r.from_site} - {r.to_site} ({r.distance_km:.2f} km): {r.note}" for r in inf.itertuples()]
    with open(os.path.join(HERE, "graph_check.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    plot(edges, sites, os.path.join(HERE, "fig_graph.png"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
