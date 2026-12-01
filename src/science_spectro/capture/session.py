"""Calibration state and measurement modes for Thunder Optics capture."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from science_spectro.capture.spectrum import (
    WavelengthCalibration,
    absorbance_from_counts,
    apply_savgol,
    dark_subtracted,
    reflectance,
    wavelength_axis,
)


class MeasureMode(str, Enum):
    ABSOLUTE = "absolute"
    REFLECTION = "reflection"
    ABSORPTION = "absorption"


@dataclass
class FilterSettings:
    """Savitzky–Golay settings. Prefer values from ``load_thunder_config().filter``."""

    enabled: bool = True
    window_length: int = 11
    polyorder: int = 3


@dataclass
class CaptureSession:
    """Holds dark / reference spectra and turns a raw frame into a result.

    Prefer constructing with ``load_thunder_config()`` defaults in the app.
    """

    mode: MeasureMode = MeasureMode.ABSOLUTE
    wavelength: WavelengthCalibration = field(default_factory=WavelengthCalibration)
    filter: FilterSettings = field(default_factory=FilterSettings)
    dark: np.ndarray | None = None
    white: np.ndarray | None = None
    blank: np.ndarray | None = None
    last_signal: np.ndarray | None = None
    last_processed: np.ndarray | None = None

    def set_dark(self, spectrum: np.ndarray) -> None:
        self.dark = np.asarray(spectrum, dtype=float).copy()

    def set_white(self, spectrum: np.ndarray) -> None:
        self.white = np.asarray(spectrum, dtype=float).copy()

    def set_blank(self, spectrum: np.ndarray) -> None:
        self.blank = np.asarray(spectrum, dtype=float).copy()

    def clear_references(self) -> None:
        self.dark = None
        self.white = None
        self.blank = None
        self.last_signal = None
        self.last_processed = None

    def process(self, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
        """Return ``(x_axis, y_values, y_label)`` for the active mode."""
        counts = np.asarray(signal, dtype=float)
        self.last_signal = counts.copy()

        if self.mode is MeasureMode.ABSOLUTE:
            values = dark_subtracted(counts, self.dark)
            if self.filter.enabled:
                values = apply_savgol(values, self.filter.window_length, self.filter.polyorder)
            label = "Intensity (dark subtracted)" if self.dark is not None else "Intensity (raw)"
        elif self.mode is MeasureMode.REFLECTION:
            if self.dark is None or self.white is None:
                raise ValueError("Reflection mode needs a dark spectrum and a white-plane reference.")
            values = reflectance(counts, self.dark, self.white)
            if self.filter.enabled:
                values = _savgol_nan_safe(values, self.filter)
            label = "Reflectance R"
        elif self.mode is MeasureMode.ABSORPTION:
            if self.dark is None or self.blank is None:
                raise ValueError("Absorption mode needs a dark spectrum and a blank-cuvette reference.")
            values = absorbance_from_counts(counts, self.dark, self.blank)
            if self.filter.enabled:
                values = _savgol_nan_safe(values, self.filter)
            label = "Absorbance A"
        else:
            raise ValueError(f"Unknown mode {self.mode!r}")

        self.last_processed = values.copy()
        x_axis = wavelength_axis(len(values), self.wavelength)
        return x_axis, values, label

    def ready_message(self) -> str | None:
        """Human-readable blocker, or None when a measurement can run."""
        if self.mode is MeasureMode.REFLECTION:
            if self.dark is None:
                return "Capture a dark spectrum first."
            if self.white is None:
                return "Capture a white-plane reference first."
        if self.mode is MeasureMode.ABSORPTION:
            if self.dark is None:
                return "Capture a dark spectrum first."
            if self.blank is None:
                return "Capture a blank-cuvette reference first."
        return None

    def formula(self) -> tuple[str, str]:
        """Return ``(title, latex)`` for the active optical mode."""
        return mode_formula(self.mode)

    def calibration_curves(self) -> list[tuple[str, np.ndarray]]:
        """Named reference spectra used by the current mode (when captured)."""
        if self.mode is MeasureMode.ABSOLUTE:
            wanted = (("dark", self.dark),)
        elif self.mode is MeasureMode.REFLECTION:
            wanted = (("dark", self.dark), ("white", self.white))
        else:
            wanted = (("dark", self.dark), ("blank", self.blank))
        return [(name, curve) for name, curve in wanted if curve is not None]


def mode_formula(mode: MeasureMode) -> tuple[str, str]:
    """Return ``(title, latex)`` describing how the result spectrum is computed."""
    if mode is MeasureMode.ABSOLUTE:
        return (
            "Absolute (dark-subtracted intensity)",
            r"I_{\mathrm{corr}}(\lambda) = I(\lambda) - I_{\mathrm{dark}}(\lambda)",
        )
    if mode is MeasureMode.REFLECTION:
        return (
            "Reflection (white-plane reference)",
            r"R(\lambda) = \dfrac{I(\lambda) - I_{\mathrm{dark}}(\lambda)}"
            r"{I_{\mathrm{white}}(\lambda) - I_{\mathrm{dark}}(\lambda)}",
        )
    return (
        "Absorption (blank cuvette)",
        r"A(\lambda) = -\log_{10}\!\left("
        r"\dfrac{I(\lambda) - I_{\mathrm{dark}}(\lambda)}"
        r"{I_{\mathrm{blank}}(\lambda) - I_{\mathrm{dark}}(\lambda)}"
        r"\right)",
    )


def _savgol_nan_safe(values: np.ndarray, settings: FilterSettings) -> np.ndarray:
    finite = np.isfinite(values)
    if not np.any(finite):
        return values
    filled = values.copy()
    if not np.all(finite):
        index = np.arange(len(values))
        filled[~finite] = np.interp(index[~finite], index[finite], values[finite])
    smoothed = apply_savgol(filled, settings.window_length, settings.polyorder)
    smoothed[~finite] = np.nan
    return smoothed
