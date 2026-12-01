"""Load Thunder Optics defaults from ``config/thunderoptics.yaml``.

The YAML file is the single source of default values. Callers may pass another
path to overlay selected keys on top of those defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from science_spectro.capture.camera import CameraConfig
from science_spectro.capture.session import FilterSettings, MeasureMode
from science_spectro.capture.spectrum import WavelengthCalibration

DEFAULT_CONFIG_PATH = Path("config/thunderoptics.yaml")

_CAMERA_KEYS = (
    "device_index",
    "frame_width",
    "frame_height",
    "roi_y_start",
    "roi_y_end",
    "exposure",
    "gain",
    "fps",
    "auto_exposure",
    "buffer_size",
    "live_flush_frames",
    "prefer_mjpg",
)
_ACQUISITION_KEYS = (
    "average_frames",
    "average_frames_min",
    "average_frames_max",
    "synthetic_demo",
    "default_mode",
    "live_interval_ms",
    "preview_max_width",
)
_FILTER_KEYS = ("enabled", "window_length", "polyorder")
_WAVELENGTH_KEYS = ("enabled", "a0", "a1", "a2", "a3")
_SAVE_KEYS = ("sample_id", "output_path", "calibration_path")


@dataclass(frozen=True)
class WavelengthDefaults:
    """Third-order pixel→nm coefficients from YAML (``a3`` is often called ``D``)."""

    enabled: bool
    a0: float
    a1: float
    a2: float
    a3: float

    def calibration(self) -> WavelengthCalibration:
        return WavelengthCalibration.from_polynomial(
            self.a0,
            self.a1,
            self.a2,
            self.a3,
            enabled=self.enabled,
        )


@dataclass(frozen=True)
class SaveDefaults:
    sample_id: str
    output_path: str
    calibration_path: str


@dataclass(frozen=True)
class ThunderConfig:
    """Typed capture defaults loaded from YAML."""

    camera: CameraConfig
    average_frames: int
    average_frames_min: int
    average_frames_max: int
    synthetic_demo: bool
    default_mode: MeasureMode
    live_interval_ms: int
    preview_max_width: int
    filter: FilterSettings
    wavelength: WavelengthDefaults
    save: SaveDefaults
    source_path: Path


def default_config_path() -> Path:
    """Prefer cwd ``config/thunderoptics.yaml``, else the repo copy next to ``src/``."""
    cwd_path = Path.cwd() / DEFAULT_CONFIG_PATH
    if cwd_path.is_file():
        return cwd_path
    repo_path = Path(__file__).resolve().parents[3] / DEFAULT_CONFIG_PATH
    if repo_path.is_file():
        return repo_path
    return cwd_path


def load_thunder_config(path: Path | None = None) -> ThunderConfig:
    """Load defaults from ``config/thunderoptics.yaml``, optionally merged with ``path``."""
    defaults_path = default_config_path()
    if not defaults_path.is_file():
        raise FileNotFoundError(
            f"Thunder Optics defaults not found at {defaults_path}. "
            "Expected config/thunderoptics.yaml."
        )
    raw = _read_mapping(defaults_path)
    source_path = defaults_path
    if path is not None:
        overlay_path = Path(path)
        if overlay_path.resolve() != defaults_path.resolve():
            if not overlay_path.is_file():
                raise FileNotFoundError(f"Thunder Optics config not found at {overlay_path}")
            raw = _deep_merge(raw, _read_mapping(overlay_path))
            source_path = overlay_path
    return _parse_thunder_config(raw, source_path)


def _parse_thunder_config(raw: dict[str, Any], source_path: Path) -> ThunderConfig:
    camera_raw = _require_section(raw, "camera", _CAMERA_KEYS, source_path)
    acquisition = _require_section(raw, "acquisition", _ACQUISITION_KEYS, source_path)
    filter_raw = _require_section(raw, "filter", _FILTER_KEYS, source_path)
    wavelength_raw = _require_section(raw, "wavelength", _WAVELENGTH_KEYS, source_path)
    save_raw = _require_section(raw, "save", _SAVE_KEYS, source_path)

    camera = CameraConfig(
        device_index=int(camera_raw["device_index"]),
        frame_width=int(camera_raw["frame_width"]),
        frame_height=int(camera_raw["frame_height"]),
        roi_y_start=int(camera_raw["roi_y_start"]),
        roi_y_end=int(camera_raw["roi_y_end"]),
        exposure=float(camera_raw["exposure"]),
        gain=float(camera_raw["gain"]),
        fps=float(camera_raw["fps"]),
        auto_exposure=int(camera_raw["auto_exposure"]),
        buffer_size=int(camera_raw["buffer_size"]),
        live_flush_frames=int(camera_raw["live_flush_frames"]),
        prefer_mjpg=bool(camera_raw["prefer_mjpg"]),
    )
    mode_name = str(acquisition["default_mode"]).lower()
    try:
        mode = MeasureMode(mode_name)
    except ValueError as exc:
        raise ValueError(
            f"default_mode must be one of {[m.value for m in MeasureMode]}, got {mode_name!r}"
        ) from exc

    # Accept legacy key ``D`` as an alias for ``a3`` if present in overlays.
    a3 = wavelength_raw["a3"] if "a3" in wavelength_raw else wavelength_raw.get("D")
    if a3 is None:
        raise ValueError(f"{source_path}: wavelength section needs a3 (or D).")

    average_frames = int(acquisition["average_frames"])
    average_min = int(acquisition["average_frames_min"])
    average_max = int(acquisition["average_frames_max"])
    if average_min < 1:
        raise ValueError(f"{source_path}: average_frames_min must be >= 1.")
    if average_max < average_min:
        raise ValueError(f"{source_path}: average_frames_max must be >= average_frames_min.")
    if not (average_min <= average_frames <= average_max):
        raise ValueError(
            f"{source_path}: average_frames={average_frames} must be between "
            f"{average_min} and {average_max}."
        )

    live_interval_ms = int(acquisition["live_interval_ms"])
    preview_max_width = int(acquisition["preview_max_width"])
    if live_interval_ms < 50:
        raise ValueError(f"{source_path}: live_interval_ms must be >= 50.")
    if preview_max_width < 160:
        raise ValueError(f"{source_path}: preview_max_width must be >= 160.")

    return ThunderConfig(
        camera=camera,
        average_frames=average_frames,
        average_frames_min=average_min,
        average_frames_max=average_max,
        synthetic_demo=bool(acquisition["synthetic_demo"]),
        default_mode=mode,
        live_interval_ms=live_interval_ms,
        preview_max_width=preview_max_width,
        filter=FilterSettings(
            enabled=bool(filter_raw["enabled"]),
            window_length=int(filter_raw["window_length"]),
            polyorder=int(filter_raw["polyorder"]),
        ),
        wavelength=WavelengthDefaults(
            enabled=bool(wavelength_raw["enabled"]),
            a0=float(wavelength_raw["a0"]),
            a1=float(wavelength_raw["a1"]),
            a2=float(wavelength_raw["a2"]),
            a3=float(a3),
        ),
        save=SaveDefaults(
            sample_id=str(save_raw["sample_id"]),
            output_path=str(save_raw["output_path"]),
            calibration_path=str(save_raw["calibration_path"]),
        ),
        source_path=source_path,
    )


def _read_mapping(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping.")
    return raw


def _require_section(
    raw: dict[str, Any],
    name: str,
    keys: tuple[str, ...],
    source_path: Path,
) -> dict[str, Any]:
    value = raw.get(name)
    if value is None or not isinstance(value, dict):
        raise ValueError(f"{source_path}: missing mapping section {name!r}.")
    # Allow D as stand-in for a3 in the wavelength section.
    present = set(value)
    if name == "wavelength" and "D" in present and "a3" not in present:
        present.add("a3")
    missing = [key for key in keys if key not in present and not (key == "a3" and "D" in value)]
    if missing:
        raise ValueError(f"{source_path}: section {name!r} is missing keys {missing}.")
    return value


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Merge overlay onto a copy of base. Nested dicts are merged; other values replace."""
    merged: dict[str, Any] = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
