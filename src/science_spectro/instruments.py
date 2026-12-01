"""Instrument profiles. Models read binning from here, not from a device name."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Instrument:
    name: str
    default_bin_nm: float
    wavelength_min_nm: float | None = None
    wavelength_max_nm: float | None = None
    fwhm_nm: float | None = None
    channels: int | None = None
    bin_start_nm: float | None = None
    bin_stop_nm: float | None = None
    analysis_min_nm: float | None = None
    analysis_max_nm: float | None = None


def load_instruments(path: Path) -> dict[str, Instrument]:
    """Load every profile in a TOML file, keyed by section name."""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if not raw:
        raise ValueError(f"No instrument profiles in {path}")
    profiles: dict[str, Instrument] = {}
    for name, section in raw.items():
        if not isinstance(section, dict):
            raise ValueError(f"Instrument profile {name!r} must be a table")
        if "default_bin_nm" not in section:
            raise ValueError(f"Instrument {name!r} is missing default_bin_nm")
        profiles[name] = Instrument(
            name=name,
            default_bin_nm=float(section["default_bin_nm"]),
            wavelength_min_nm=_optional_float(section, "wavelength_min_nm"),
            wavelength_max_nm=_optional_float(section, "wavelength_max_nm"),
            fwhm_nm=_optional_float(section, "fwhm_nm"),
            channels=_optional_int(section, "channels"),
            bin_start_nm=_optional_float(section, "bin_start_nm"),
            bin_stop_nm=_optional_float(section, "bin_stop_nm"),
            analysis_min_nm=_optional_float(section, "analysis_min_nm"),
            analysis_max_nm=_optional_float(section, "analysis_max_nm"),
        )
    return profiles


def bin_edges(
    instrument: Instrument,
    grid_nm: float | None = None,
    data_min_nm: float | None = None,
    data_max_nm: float | None = None,
) -> np.ndarray | None:
    """Return bin edges, or None when the native wavelength grid should be kept.

    ``grid_nm`` replaces the profile step and is the shared-grid hook for a
    later mixed-instrument run. A step of 0 keeps native wavelengths.
    """
    step = instrument.default_bin_nm if grid_nm is None else float(grid_nm)
    if step <= 0:
        return None
    start = instrument.bin_start_nm
    stop = instrument.bin_stop_nm
    if start is None:
        start = data_min_nm
    if stop is None:
        if data_max_nm is None:
            raise ValueError(
                f"Instrument {instrument.name!r} has no bin window. "
                "Set bin_start_nm and bin_stop_nm, or pass spectra so the "
                "grid can span their wavelengths."
            )
        stop = float(data_max_nm) + step
    if start is None:
        raise ValueError(
            f"Instrument {instrument.name!r} has no bin_start_nm and the "
            "spectra have no wavelengths to span."
        )
    edges = np.arange(float(start), float(stop), step)
    if len(edges) < 2:
        raise ValueError(
            f"Bin step {step} nm on [{start}, {stop}) produced fewer than two edges."
        )
    return edges


def _optional_float(section: dict, key: str) -> float | None:
    value = section.get(key)
    if value is None:
        return None
    return float(value)


def _optional_int(section: dict, key: str) -> int | None:
    value = section.get(key)
    if value is None:
        return None
    return int(value)
