"""Start the window: python -m tbrgs.gui [--config config.ini]"""

from __future__ import annotations

import argparse
import sys
import tkinter as tk
from typing import List, Optional

from tbrgs.config import load_config
from tbrgs.gui.app import RouteApp
from tbrgs.gui.planner import ROOT, Planner


def main(argv: Optional[List[str]] = None) -> int:
    """Load the settings and network, then run until the window is closed."""
    parser = argparse.ArgumentParser(prog="python -m tbrgs.gui")
    parser.add_argument("--config", default=ROOT / "config.ini", help="settings file")
    args = parser.parse_args(argv)
    try:
        planner = Planner(config=load_config(args.config))
    except ValueError as exc:       # bad config or network file
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    window = tk.Tk()
    window.title("TBRGS - Traffic-Based Route Guidance System (Group 6)")
    window.geometry("1120x720")
    RouteApp(window, planner)
    window.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
