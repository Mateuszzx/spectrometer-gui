"""Thunder Optics camera capture: dark / absolute / reflection / absorption."""

from science_spectro.capture.camera import CameraConfig, SpectrumCamera
from science_spectro.capture.config import ThunderConfig, load_thunder_config
from science_spectro.capture.session import CaptureSession, MeasureMode
from science_spectro.capture.spectrum import (
    WavelengthCalibration,
    apply_savgol,
    average_spectra,
    draw_roi_overlay,
    extract_spectrum,
    pixel_axis,
    reflectance,
    wavelength_axis,
)

__all__ = [
    "CameraConfig",
    "CaptureSession",
    "MeasureMode",
    "SpectrumCamera",
    "ThunderConfig",
    "WavelengthCalibration",
    "apply_savgol",
    "average_spectra",
    "draw_roi_overlay",
    "extract_spectrum",
    "load_thunder_config",
    "pixel_axis",
    "reflectance",
    "wavelength_axis",
]
