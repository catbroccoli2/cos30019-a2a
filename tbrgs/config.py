"""Loading and checking `config.ini`.

Every setting has a default, so a missing file or a missing option still gives
a working configuration. A bad value stops the program with a ConfigError that
names the section and option.
"""

from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config.ini"

FLOW_MODES = ("per_approach", "summed")
MODEL_NAMES = ("baseline", "lstm", "gru", "third")

MIN_SPEED_LIMIT = 32.0
MAX_SPEED_LIMIT = 64.0


class ConfigError(ValueError):
    """Raised when config.ini holds a value the program cannot use."""


@dataclass(frozen=True)
class Config:
    """All TBRGS settings in one immutable object."""

    speed_limit_kmh: float = 60.0
    delay_seconds: float = 30.0
    flow_mode: str = "per_approach"
    k: int = 5
    default_model: str = "baseline"
    lookback_steps: int = 12


def _read_number(parser: configparser.ConfigParser, section: str, option: str,
                 default: float, cast, minimum: float):
    """Read one numeric option and check it is at least `minimum`."""
    if not parser.has_option(section, option):
        return default
    raw = parser.get(section, option).strip()
    try:
        value = cast(raw)
    except ValueError:
        raise ConfigError(f"[{section}] {option} = {raw!r} is not a valid "
                          f"{cast.__name__}") from None
    if value < minimum:
        raise ConfigError(f"[{section}] {option} = {raw} must be at least {minimum}")
    return value


def _read_choice(parser: configparser.ConfigParser, section: str, option: str,
                 default: str, choices) -> str:
    """Read one text option and check it is one of `choices`."""
    value = parser.get(section, option, fallback=default).strip().lower()
    if value not in choices:
        raise ConfigError(f"[{section}] {option} = {value!r} must be one of "
                          f"{', '.join(choices)}")
    return value


def load_config(path: Optional[Union[str, Path]] = None) -> Config:
    """Read `config.ini` (or `path`) and return a validated Config."""
    source = Path(path) if path is not None else DEFAULT_PATH
    parser = configparser.ConfigParser(inline_comment_prefixes=(";",))
    if source.exists():
        parser.read(source, encoding="utf-8")
    elif path is not None:
        raise ConfigError(f"config file not found: {source}")

    defaults = Config()
    speed = _read_number(parser, "travel", "speed_limit_kmh",
                         defaults.speed_limit_kmh, float, 0.0)
    # The flow parabola only has an under-capacity branch for speeds between
    # its capacity speed (32 km/h) and its zero-flow speed (64 km/h).
    if not MIN_SPEED_LIMIT < speed <= MAX_SPEED_LIMIT:
        raise ConfigError(f"[travel] speed_limit_kmh = {speed:g} must be above "
                          f"{MIN_SPEED_LIMIT:g} and at most {MAX_SPEED_LIMIT:g}")
    return Config(
        speed_limit_kmh=speed,
        delay_seconds=_read_number(parser, "travel", "delay_seconds",
                                   defaults.delay_seconds, float, 0.0),
        flow_mode=_read_choice(parser, "travel", "flow_mode",
                               defaults.flow_mode, FLOW_MODES),
        k=_read_number(parser, "routing", "k", defaults.k, int, 1),
        default_model=_read_choice(parser, "model", "default_model",
                                   defaults.default_model, MODEL_NAMES),
        lookback_steps=_read_number(parser, "model", "lookback_steps",
                                    defaults.lookback_steps, int, 1),
    )
