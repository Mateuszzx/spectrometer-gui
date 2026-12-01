"""Write Thunder Optics captures and calibration bundles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from science_spectro.capture.camera import CameraConfig
from science_spectro.capture.session import CaptureSession, MeasureMode
from science_spectro.capture.spectrum import wavelength_axis
from science_spectro.sources import canonical_frame

INSTRUMENT = "thunderoptics"
CALIBRATION_SCHEMA = "1.0"


def measurement_frame(
    session: CaptureSession,
    sample: str,
    signal: np.ndarray | None = None,
) -> pl.DataFrame:
    """Build one table of raw counts, dark, blank, and unsmoothed absorbance."""
    raw = signal if signal is not None else session.last_signal
    if raw is None:
        raise ValueError("No measurement to save. Capture a spectrum first.")
    if not session.wavelength.enabled:
        raise ValueError(
            "Wavelength calibration is required before save. "
            "Enable the 3rd-order polynomial so wavelength_nm is in nanometres."
        )

    wavelength_nm = wavelength_axis(len(raw), session.wavelength)
    background = session.dark
    if session.mode is MeasureMode.REFLECTION:
        reference = session.white
        absorbance = None
    elif session.mode is MeasureMode.ABSORPTION:
        reference = session.blank
        absorbance = None  # canonical_frame / with_absorbance fills it
    else:
        reference = None
        absorbance = None

    frame = canonical_frame(
        sample=sample,
        instrument=INSTRUMENT,
        wavelength_nm=wavelength_nm,
        signal=raw,
        background=background,
        reference=reference,
        absorbance=absorbance,
    )
    count = frame.height
    return frame.with_columns(
        pl.Series("dark", _named_curve(session.dark, count)),
        pl.Series("blank", _named_curve(session.blank, count)),
    )


def save_measurement(
    path: Path,
    session: CaptureSession,
    sample: str,
    signal: np.ndarray | None = None,
) -> pl.DataFrame:
    """Write CSV or parquet and return the frame."""
    path = Path(path)
    frame = measurement_frame(session, sample, signal=signal)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame.write_csv(path)
    elif suffix == ".parquet":
        frame.write_parquet(path)
    else:
        raise ValueError(f"Unsupported suffix {path.suffix!r}. Use .csv or .parquet.")
    return frame


def calibration_frame(session: CaptureSession) -> pl.DataFrame:
    """Pixel / wavelength table with dark, white, and blank columns when present."""
    length = _calibration_length(session)
    if length is None:
        raise ValueError(
            "Nothing to export. Capture a dark, white, or blank spectrum first."
        )
    pixels = np.arange(length, dtype=float)
    wavelength_nm = wavelength_axis(length, session.wavelength)
    data: dict[str, Any] = {
        "pixel": pixels,
        "wavelength_nm": wavelength_nm,
        "dark": _padded(session.dark, length),
        "white": _padded(session.white, length),
        "blank": _padded(session.blank, length),
    }
    return pl.DataFrame(data)


def export_calibration(
    stem: Path,
    session: CaptureSession,
    *,
    camera: CameraConfig | None = None,
    average_frames: int | None = None,
) -> tuple[Path, Path]:
    """Write ``{stem}.yaml`` metadata and ``{stem}.csv`` reference spectra.

    Returns ``(yaml_path, csv_path)``.
    """
    stem = Path(stem)
    if stem.suffix.lower() in {".yaml", ".yml", ".csv"}:
        stem = stem.with_suffix("")
    frame = calibration_frame(session)
    meta = _calibration_metadata(
        session,
        n_bins=frame.height,
        camera=camera,
        average_frames=average_frames,
    )
    stem.parent.mkdir(parents=True, exist_ok=True)
    yaml_path = stem.with_suffix(".yaml")
    csv_path = stem.with_suffix(".csv")
    yaml_path.write_text(
        yaml.safe_dump(meta, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    frame.write_csv(csv_path)
    return yaml_path, csv_path


def _calibration_length(session: CaptureSession) -> int | None:
    for spectrum in (session.dark, session.white, session.blank):
        if spectrum is not None:
            return int(len(spectrum))
    return None


def _named_curve(spectrum: np.ndarray | None, length: int) -> list[float | None]:
    """Raw dark or blank counts, or nulls when that reference was not captured."""
    return _padded(spectrum, length)


def _padded(spectrum: np.ndarray | None, length: int) -> list[float | None]:
    if spectrum is None:
        return [None] * length
    values = np.asarray(spectrum, dtype=float)
    if len(values) != length:
        raise ValueError(
            f"Calibration spectrum length {len(values)} does not match {length}."
        )
    return [None if not np.isfinite(value) else float(value) for value in values]


def _calibration_metadata(
    session: CaptureSession,
    *,
    n_bins: int,
    camera: CameraConfig | None,
    average_frames: int | None,
) -> dict[str, Any]:
    wl = session.wavelength
    filt = session.filter
    meta: dict[str, Any] = {
        "schema_version": CALIBRATION_SCHEMA,
        "instrument": INSTRUMENT,
        "mode": session.mode.value,
        "n_bins": n_bins,
        "has_dark": session.dark is not None,
        "has_white": session.white is not None,
        "has_blank": session.blank is not None,
        "wavelength": {
            "enabled": bool(wl.enabled),
            "a0": float(wl.a0),
            "a1": float(wl.a1),
            "a2": float(wl.a2),
            "a3": float(wl.a3),
        },
        "filter": {
            "enabled": bool(filt.enabled),
            "window_length": int(filt.window_length),
            "polyorder": int(filt.polyorder),
        },
    }
    if average_frames is not None:
        meta["average_frames"] = int(average_frames)
    if camera is not None:
        meta["camera"] = {
            "device_index": camera.device_index,
            "frame_width": camera.frame_width,
            "frame_height": camera.frame_height,
            "roi_y_start": camera.roi_y_start,
            "roi_y_end": camera.roi_y_end,
            "exposure": camera.exposure,
            "gain": camera.gain,
            "fps": camera.fps,
            "auto_exposure": camera.auto_exposure,
            "buffer_size": camera.buffer_size,
            "live_flush_frames": camera.live_flush_frames,
            "prefer_mjpg": camera.prefer_mjpg,
        }
    return meta
