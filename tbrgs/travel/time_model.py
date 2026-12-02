"""Flow -> speed -> travel time, following the lecturer's conversion document.

The document models flow (vehicles per hour) as a downward parabola in speed:

    flow = A * speed^2 + B * speed        (A < 0)

* Below capacity there are two speeds for one flow; we take the faster,
  "under capacity" branch, because the slow branch means a traffic jam.
* The parabola peaks at capacity (1,500 veh/h at 32 km/h) and has no answer
  above it, so flow is capped at capacity (speed 32 km/h).
* Drivers never exceed the 60 km/h speed limit, so speed is capped at 60 km/h.
  That cap applies up to 351.5625 veh/h, where the parabola crosses 60 km/h.

Travel time on one link is distance / speed plus a fixed 30 s intersection
delay. All times in this module are in MINUTES.
"""

from __future__ import annotations

import math
from typing import Sequence

# The PDF prints A as -1.4648375. The exact value that puts the parabola's peak
# at 1,500 veh/h and 32 km/h (A = -B^2 / (4 * 1500)) is -1.46484375, so we use
# that. The two differ in the 7th digit.
PARABOLA_A = -1.46484375
PARABOLA_B = 93.75

CAPACITY_FLOW = 1500.0                      # veh/h at the parabola's peak
CAPACITY_SPEED = -PARABOLA_B / (2 * PARABOLA_A)   # 32 km/h

MINUTES_PER_HOUR = 60.0


def flow_at_speed(speed_kmh: float) -> float:
    """Flow (veh/h) the parabola gives for a speed (km/h)."""
    return PARABOLA_A * speed_kmh ** 2 + PARABOLA_B * speed_kmh


def free_flow_threshold(speed_limit_kmh: float) -> float:
    """Highest flow at which traffic still moves at the speed limit."""
    return flow_at_speed(speed_limit_kmh)


def speed_from_flow(flow_per_hour: float, speed_limit_kmh: float = 60.0) -> float:
    """Speed in km/h for a flow in veh/h (under-capacity branch).

    Negative flow is rejected. Flow above capacity is treated as capacity.
    """
    if flow_per_hour < 0:
        raise ValueError(f"flow cannot be negative, got {flow_per_hour}")
    if flow_per_hour <= free_flow_threshold(speed_limit_kmh):
        return speed_limit_kmh

    flow = min(flow_per_hour, CAPACITY_FLOW)
    # Solve A*s^2 + B*s - flow = 0. A is negative, so subtracting the square
    # root gives the faster root. max() absorbs a tiny negative discriminant
    # caused by rounding at exactly capacity.
    discriminant = max(PARABOLA_B ** 2 + 4 * PARABOLA_A * flow, 0.0)
    return (-PARABOLA_B - math.sqrt(discriminant)) / (2 * PARABOLA_A)


def link_travel_minutes(distance_km: float, flow_per_hour: float,
                        speed_limit_kmh: float = 60.0,
                        delay_seconds: float = 30.0) -> float:
    """Minutes to drive one link: distance / speed plus the intersection delay."""
    if distance_km < 0:
        raise ValueError(f"distance cannot be negative, got {distance_km}")
    if delay_seconds < 0:
        raise ValueError(f"delay cannot be negative, got {delay_seconds}")
    speed = speed_from_flow(flow_per_hour, speed_limit_kmh)
    return distance_km / speed * MINUTES_PER_HOUR + delay_seconds / 60.0


def link_flow(counts_per_15_min: Sequence[float], mode: str = "per_approach") -> float:
    """Hourly flow for a link leaving a site, from its approaches' 15-minute counts.

    * ``per_approach``: the average approach's count x 4. We do not know which
      approach feeds which outgoing link, so the average is the fair choice.
    * ``summed``: all approaches' counts added up x 4 (the brief's reading).

    The result is NOT capped here; `speed_from_flow` applies the capacity cap,
    so reports can still show how often the raw flow exceeded capacity.
    """
    if not counts_per_15_min:
        raise ValueError("a site must have at least one approach")
    if mode == "per_approach":
        return 4.0 * sum(counts_per_15_min) / len(counts_per_15_min)
    if mode == "summed":
        return 4.0 * sum(counts_per_15_min)
    raise ValueError(f"unknown flow mode {mode!r} (use per_approach or summed)")
