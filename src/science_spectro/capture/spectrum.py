"""Spectrum extraction, wavelength mapping, averaging, and optical modes."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import savgol_filter

from science_spectro.preprocess import beer_lambert_absorbance


@dataclass(frozen=True)
class WavelengthCalibration:
    """Third-order map ``λ(x) = a0 + a1·x + a2·x² + a3·x³`` (nm).

    ``a3`` is the cubic coefficient often written ``D`` on Thunder Optics devices.
    """

    a0: float = 0.0
    a1: float = 1.0
    a2: float = 0.0
    a3: float = 0.0
    enabled: bool = False

    @classmethod
    def from_polynomial(
        cls,
        a0: float,
        a1: float,
        a2: float,
        a3: float,
        *,
        enabled: bool = True,
    ) -> WavelengthCalibration:
        return cls(a0=float(a0), a1=float(a1), a2=float(a2), a3=float(a3), enabled=enabled)

    def to_nm(self, pixels: np.ndarray) -> np.ndarray:
        x = np.asarray(pixels, dtype=float)
        return self.a0 + self.a1 * x + self.a2 * x**2 + self.a3 * x**3


def pixel_axis(n_pixels: int) -> np.ndarray:
    return np.arange(n_pixels, dtype=float)


def wavelength_axis(n_pixels: int, calibration: WavelengthCalibration) -> np.ndarray:
    pixels = pixel_axis(n_pixels)
    if calibration.enabled:
        return calibration.to_nm(pixels)
    return pixels


def extract_spectrum(frame_bgr: np.ndarray, roi_y_start: int, roi_y_end: int) -> np.ndarray:
    """Mean intensity along the vertical ROI for each sensor column."""
    if frame_bgr.ndim != 3:
        raise ValueError("Expected a BGR frame with shape (H, W, 3).")
    height = frame_bgr.shape[0]
    if not (0 <= roi_y_start < roi_y_end <= height):
        raise ValueError(
            f"ROI [{roi_y_start}:{roi_y_end}] is outside frame height {height}."
        )
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return np.mean(gray[roi_y_start:roi_y_end, :], axis=0).astype(float)


def draw_roi_overlay(
    frame_rgb: np.ndarray,
    roi_y_start: int,
    roi_y_end: int,
    *,
    color: tuple[int, int, int] = (220, 40, 40),
    thickness: int = 2,
) -> np.ndarray:
    """Copy of an RGB frame with horizontal ROI start/end lines and labels."""
    image = np.ascontiguousarray(frame_rgb.copy())
    height, width = image.shape[:2]
    y0 = int(np.clip(roi_y_start, 0, max(height - 1, 0)))
    y1 = int(np.clip(roi_y_end, 0, max(height - 1, 0)))
    cv2.line(image, (0, y0), (width - 1, y0), color, thickness)
    cv2.line(image, (0, y1), (width - 1, y1), color, thickness)
    label_color = color
    cv2.putText(
        image,
        f"ROI_Y start={y0}",
        (8, max(y0 - 8, 16)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        label_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        f"ROI_Y end={y1}",
        (8, min(y1 + 20, height - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        label_color,
        1,
        cv2.LINE_AA,
    )
    return image


def average_spectra(spectra: list[np.ndarray] | np.ndarray) -> np.ndarray:
    stack = np.asarray(spectra, dtype=float)
    if stack.ndim == 1:
        return stack.copy()
    if stack.ndim != 2 or stack.shape[0] < 1:
        raise ValueError("Need at least one spectrum to average.")
    return np.mean(stack, axis=0)


def apply_savgol(
    spectrum: np.ndarray,
    window_length: int,
    polyorder: int,
) -> np.ndarray:
    """Savitzky–Golay smooth. Window is forced odd and clipped to the length."""
    values = np.asarray(spectrum, dtype=float)
    n = len(values)
    if n < 3 or window_length < 3:
        return values.copy()
    window = min(window_length, n if n % 2 == 1 else n - 1)
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return values.copy()
    order = min(polyorder, window - 1)
    if order < 1:
        return values.copy()
    return savgol_filter(values, window_length=window, polyorder=order)


def dark_subtracted(signal: np.ndarray, dark: np.ndarray | None) -> np.ndarray:
    signal = np.asarray(signal, dtype=float)
    if dark is None:
        return signal.copy()
    return signal - np.asarray(dark, dtype=float)


def reflectance(
    signal: np.ndarray,
    dark: np.ndarray,
    white: np.ndarray,
) -> np.ndarray:
    """``R = (I - dark) / (white - dark)``; invalid bins stay NaN."""
    signal = np.asarray(signal, dtype=float)
    dark = np.asarray(dark, dtype=float)
    white = np.asarray(white, dtype=float)
    numerator = signal - dark
    denominator = white - dark
    result = np.full(signal.shape, np.nan, dtype=float)
    valid = np.abs(denominator) > 1e-9
    result[valid] = numerator[valid] / denominator[valid]
    return result


def absorbance_from_counts(
    signal: np.ndarray,
    dark: np.ndarray,
    blank: np.ndarray,
) -> np.ndarray:
    """Beer–Lambert on dark-corrected counts through a blank cuvette."""
    return beer_lambert_absorbance(signal, dark, blank)
