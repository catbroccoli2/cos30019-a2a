"""The Tkinter window: inputs on the left, five routes and a map on the right."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import List, Optional

from tbrgs.config import FLOW_MODES
from tbrgs.gui.planner import (MOST_ROUTES, Planner, Request, RouteRow, date_choices,
                               parse_departure, parse_site, time_choices)

DEFAULT_ORIGIN = 2000
DEFAULT_DESTINATION = 3002
DEFAULT_DATE = "2006-10-24"
DEFAULT_TIME = "08:00"

ROAD_COLOUR = "#c8c8c8"
SITE_COLOUR = "#555555"
ROUTE_COLOUR = "#1f6fd1"
ORIGIN_COLOUR = "#1a8f3c"
DESTINATION_COLOUR = "#c0392b"
MAP_MARGIN = 28


class RouteApp(ttk.Frame):
    """The whole window. `planner` does the work; this class only shows it."""

    def __init__(self, master: tk.Misc, planner: Planner) -> None:
        """Build the widgets and fill them with the defaults from config.ini."""
        super().__init__(master, padding=10)
        self.planner = planner
        self.rows: List[RouteRow] = []
        self.pack(fill="both", expand=True)
        self._build_inputs()
        self._build_results()

    def _build_inputs(self) -> None:
        """The form on the left."""
        form = ttk.LabelFrame(self, text="Trip and settings", padding=10)
        form.pack(side="left", fill="y", padx=(0, 10))
        labels = self.planner.site_labels()
        config = self.planner.config

        def label_for(site: int) -> str:
            """Return the drop-down label for `site` (the first label if it is not found)."""
            return next((text for text in labels if parse_site(text) == site), labels[0])

        self.origin = tk.StringVar(value=label_for(DEFAULT_ORIGIN))
        self.destination = tk.StringVar(value=label_for(DEFAULT_DESTINATION))
        self.date = tk.StringVar(value=DEFAULT_DATE)
        self.time = tk.StringVar(value=DEFAULT_TIME)
        models = self.planner.model_names()
        default = config.default_model if config.default_model in models else models[0]
        self.model = tk.StringVar(value=default)
        self.flow_mode = tk.StringVar(value=config.flow_mode)
        self.k = tk.StringVar(value=str(config.k))
        self.baseline_flow = tk.StringVar(value="100")

        fields = (("Origin", self.origin, labels),
                  ("Destination", self.destination, labels),
                  ("Date (October 2006)", self.date, date_choices()),
                  ("Departure time", self.time, time_choices()),
                  ("Prediction model", self.model, models),
                  ("Link flow", self.flow_mode, list(FLOW_MODES)))
        for text, variable, choices in fields:
            ttk.Label(form, text=text).pack(anchor="w")
            ttk.Combobox(form, textvariable=variable, values=choices,
                         state="readonly", width=38).pack(anchor="w", pady=(0, 8))

        ttk.Label(form, text="Number of routes").pack(anchor="w")
        ttk.Spinbox(form, textvariable=self.k, from_=1, to=max(MOST_ROUTES, config.k),
                    width=6).pack(anchor="w", pady=(0, 8))
        ttk.Label(form, text="Baseline only: cars per 15 minutes").pack(anchor="w")
        ttk.Entry(form, textvariable=self.baseline_flow, width=9).pack(anchor="w", pady=(0, 8))
        ttk.Label(form, text=f"From config.ini: speed limit {config.speed_limit_kmh:g} km/h, "
                             f"{config.delay_seconds:g} s per intersection",
                  wraplength=260).pack(anchor="w", pady=(0, 10))
        ttk.Button(form, text="Find routes", command=self.find_routes).pack(fill="x")
        self.status = ttk.Label(form, text="Ready.", wraplength=260)
        self.status.pack(anchor="w", pady=(10, 0))

    def _build_results(self) -> None:
        """The route table and the map on the right."""
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True)
        columns = (("rank", "#", 36), ("minutes", "Minutes", 75),
                   ("km", "km", 60), ("path", "Sites visited", 520))
        self.table = ttk.Treeview(right, columns=[c[0] for c in columns],
                                  show="headings", height=MOST_ROUTES)
        for name, title, width in columns:
            self.table.heading(name, text=title)
            self.table.column(name, width=width, stretch=name == "path")
        self.table.pack(fill="x")
        self.table.bind("<<TreeviewSelect>>", lambda _event: self.draw_map())
        self.map = tk.Canvas(right, background="white", highlightthickness=0)
        self.map.pack(fill="both", expand=True, pady=(10, 0))
        self.map.bind("<Configure>", lambda _event: self.draw_map())

    def read_request(self) -> Request:
        """Collect and check the form's values."""
        try:
            k = int(self.k.get())
            flow = float(self.baseline_flow.get())
        except ValueError:
            raise ValueError("Number of routes and baseline flow must be numbers.") from None
        return Request(origin=parse_site(self.origin.get()),
                       destination=parse_site(self.destination.get()),
                       departure=parse_departure(self.date.get(), self.time.get()),
                       model=self.model.get(), flow_mode=self.flow_mode.get(),
                       k=k, baseline_flow=flow)

    def find_routes(self) -> None:
        """Handle the button: search, then show the routes or the reason it failed."""
        self.status.config(text="Searching (the first use of a model takes a few seconds)...")
        self.update_idletasks()
        self.rows = []
        self.table.delete(*self.table.get_children())
        try:
            answer = self.planner.find(self.read_request())
            self.rows = self.planner.rows(answer)
        except (ValueError, KeyError, RuntimeError, OSError, ImportError) as exc:
            self.status.config(text=f"Could not find routes: {exc}")
            self.draw_map()
            return
        for row in self.rows:
            self.table.insert("", "end", iid=str(row.rank),
                              values=(row.rank, f"{row.minutes:.2f}", f"{row.km:.2f}",
                                      " > ".join(str(site) for site in row.path)))
        if self.rows:
            self.table.selection_set("1")
        self.status.config(text=f"{len(self.rows)} route(s) with the {answer.model} model. "
                                "Click a row to see it on the map.")
        self.draw_map()

    def _selected_row(self) -> Optional[RouteRow]:
        """The route highlighted in the table, if any."""
        chosen = self.table.selection()
        if not chosen or not self.rows:
            return None
        return self.rows[int(chosen[0]) - 1]

    def draw_map(self) -> None:
        """Draw the road graph to scale, with the selected route on top."""
        self.map.delete("all")
        width, height = self.map.winfo_width(), self.map.winfo_height()
        if width < 2 * MAP_MARGIN or height < 2 * MAP_MARGIN:
            return
        network = self.planner.network
        points = {site: network.local_km(site) for site in network.sites}
        xs, ys = [p[0] for p in points.values()], [p[1] for p in points.values()]
        scale = min((width - 2 * MAP_MARGIN) / (max(xs) - min(xs)),
                    (height - 2 * MAP_MARGIN) / (max(ys) - min(ys)))

        def screen(site: int):
            """Convert a site's map coordinates to canvas pixels."""
            x, y = points[site]
            return (MAP_MARGIN + (x - min(xs)) * scale,
                    height - MAP_MARGIN - (y - min(ys)) * scale)

        for link in network.links:
            self.map.create_line(*screen(link.source), *screen(link.target),
                                 fill=ROAD_COLOUR, width=2)
        row = self._selected_row()
        path = row.path if row else []
        for source, target in zip(path, path[1:]):
            self.map.create_line(*screen(source), *screen(target),
                                 fill=ROUTE_COLOUR, width=5)
        ends = {path[0]: ORIGIN_COLOUR, path[-1]: DESTINATION_COLOUR} if path else {}
        for site in network.sites:
            x, y = screen(site)
            radius = 7 if site in ends else 3
            self.map.create_oval(x - radius, y - radius, x + radius, y + radius,
                                 fill=ends.get(site, SITE_COLOUR), outline="")
            self.map.create_text(x + 5, y - 8, text=str(site), anchor="w",
                                 font=("TkDefaultFont", 8))
