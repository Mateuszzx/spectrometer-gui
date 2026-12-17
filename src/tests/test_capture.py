"""Unit tests for Thunder Optics capture math (no camera required)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import polars as pl
import pytest

from science_spectro.capture import camera as camera_module
from science_spectro.capture.camera import (
    CameraConfig,
    CameraDevice,
    SpectrumCamera,
    default_camera_index,
    dshow_exposure,
)
from science_spectro.capture.config import load_thunder_config
from science_spectro.capture.io import export_calibration, measurement_frame, save_measurement
from science_spectro.capture.session import (
    CaptureSession,
    FilterSettings,
    MeasureMode,
    mode_formula,
)
from science_spectro.capture.spectrum import (
    WavelengthCalibration,
    apply_savgol,
    average_spectra,
    dark_subtracted,
    draw_roi_overlay,
    extract_spectrum,
    reflectance,
    wavelength_axis,
)
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_extract_spectrum_roi_mean() -> None:
    frame = np.zeros((100, 40, 3), dtype=np.uint8)
    frame[10:20, :, :] = 100
    spectrum = extract_spectrum(frame, 10, 20)
    assert spectrum.shape == (40,)
    assert spectrum.shape[0] == frame.shape[1]  # full horizontal resolution
    assert np.allclose(spectrum, 100.0)


def test_measurement_spectrum_keeps_configured_width() -> None:
    """UI preview may shrink images; the spectrum must stay one bin per column."""
    width, height = 1800, 1200
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[280:330, :, :] = 80
    spectrum = extract_spectrum(frame, 280, 330)
    assert spectrum.shape == (width,)
    preview = draw_roi_overlay(frame[:, :, ::-1], 280, 330)
    # Even if a UI path downscales a copy for display, the scientific vector is untouched.
    assert preview.shape[1] == width
    assert spectrum.shape[0] == width


def test_wavelength_third_order_polynomial() -> None:
    cal = WavelengthCalibration.from_polynomial(
        359.983773, 0.26482365, 2.445666e-6, -8.555e-9, enabled=True
    )
    assert cal.enabled
    x = np.array([0.0, 1.0, 100.0])
    expected = (
        359.983773
        + 0.26482365 * x
        + 2.445666e-6 * x**2
        + (-8.555e-9) * x**3
    )
    assert cal.to_nm(x).tolist() == pytest.approx(expected.tolist())
    axis = wavelength_axis(2, cal)
    assert axis[0] == pytest.approx(359.983773)
    assert axis[1] == pytest.approx(expected[1])


def test_draw_roi_overlay_marks_bounds() -> None:
    frame = np.zeros((80, 120, 3), dtype=np.uint8)
    marked = draw_roi_overlay(frame, 20, 40)
    assert marked.shape == frame.shape
    assert not np.array_equal(marked[20], frame[20])
    assert not np.array_equal(marked[40], frame[40])


def test_average_and_savgol() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([3.0, 4.0, 5.0, 6.0, 7.0])
    mean = average_spectra([a, b])
    assert mean.tolist() == pytest.approx([2.0, 3.0, 4.0, 5.0, 6.0])
    smooth = apply_savgol(mean, window_length=5, polyorder=2)
    assert smooth.shape == mean.shape
    assert np.all(np.isfinite(smooth))


def test_reflectance_and_absolute() -> None:
    dark = np.array([1.0, 1.0, 1.0])
    white = np.array([11.0, 11.0, 11.0])
    signal = np.array([6.0, 6.0, 6.0])
    assert reflectance(signal, dark, white).tolist() == pytest.approx([0.5, 0.5, 0.5])
    assert dark_subtracted(signal, dark).tolist() == pytest.approx([5.0, 5.0, 5.0])


def test_absorption_session_and_save(tmp_path: Path) -> None:
    session = CaptureSession(
        mode=MeasureMode.ABSORPTION,
        wavelength=WavelengthCalibration.from_polynomial(400.0, 10.0, 0.0, 0.0, enabled=True),
        filter=FilterSettings(enabled=False),
    )
    dark = np.full(11, 2.0)
    blank = np.full(11, 102.0)
    signal = np.full(11, 52.0)
    session.set_dark(dark)
    session.set_blank(blank)
    x_axis, values, label = session.process(signal)
    assert "Absorbance" in label
    assert np.all(np.isfinite(values))
    assert values[0] == pytest.approx(-np.log10(0.5))
    assert x_axis[0] == pytest.approx(400.0)
    assert x_axis[1] == pytest.approx(410.0)

    path = tmp_path / "sample.csv"
    frame = save_measurement(path, session, "rock_a", signal=signal)
    assert path.is_file()
    assert frame["sample"][0] == "rock_a"
    assert frame["instrument"][0] == "thunderoptics"
    assert "absorbance" in frame.columns
    assert frame["absorbance"].drop_nulls().len() == 11
    reloaded = pl.read_csv(path)
    assert reloaded.height == 11
    assert reloaded["signal"].to_list() == pytest.approx(signal.tolist())
    assert reloaded["dark"].to_list() == pytest.approx(dark.tolist())
    assert reloaded["blank"].to_list() == pytest.approx(blank.tolist())


def test_absorption_smooths_the_result_once_and_saves_raw_counts(tmp_path: Path) -> None:
    session = CaptureSession(
        mode=MeasureMode.ABSORPTION,
        wavelength=WavelengthCalibration.from_polynomial(400.0, 10.0, 0.0, 0.0, enabled=True),
        filter=FilterSettings(enabled=True, window_length=5, polyorder=2),
    )
    dark = np.full(11, 2.0)
    blank = np.full(11, 102.0)
    signal = np.full(11, 52.0)
    signal[5] = 80.0
    session.set_dark(dark)
    session.set_blank(blank)
    _, displayed, _ = session.process(signal)
    raw_absorbance = -np.log10((signal - dark) / (blank - dark))
    assert displayed[5] != pytest.approx(raw_absorbance[5])
    path = tmp_path / "dye.csv"
    frame = save_measurement(path, session, "dye")
    assert frame["signal"].to_list() == pytest.approx(signal.tolist())
    assert frame["dark"].to_list() == pytest.approx(dark.tolist())
    assert frame["blank"].to_list() == pytest.approx(blank.tolist())
    assert frame["absorbance"].to_list() == pytest.approx(raw_absorbance.tolist())
    assert frame["background"].to_list() == pytest.approx(dark.tolist())
    assert frame["reference"].to_list() == pytest.approx(blank.tolist())


def test_mode_formula_and_calibration_curves() -> None:
    title, latex = mode_formula(MeasureMode.ABSORPTION)
    assert "Absorption" in title
    assert r"\log" in latex
    session = CaptureSession(mode=MeasureMode.REFLECTION, filter=FilterSettings(enabled=False))
    session.set_dark(np.zeros(4))
    session.set_white(np.ones(4))
    names = [name for name, _ in session.calibration_curves()]
    assert names == ["dark", "white"]
    abs_title, abs_latex = mode_formula(MeasureMode.ABSOLUTE)
    assert r"I_{\mathrm{corr}}" in abs_latex
    assert "Absolute" in abs_title


def test_reflection_requires_references() -> None:
    session = CaptureSession(mode=MeasureMode.REFLECTION, filter=FilterSettings(enabled=False))
    assert session.ready_message() is not None
    session.set_dark(np.zeros(5))
    assert "white" in (session.ready_message() or "").lower()
    session.set_white(np.ones(5) * 10)
    assert session.ready_message() is None
    _, values, _ = session.process(np.ones(5) * 6)
    assert values.tolist() == pytest.approx([0.6, 0.6, 0.6, 0.6, 0.6])


def test_save_requires_wavelength_calibration() -> None:
    session = CaptureSession(mode=MeasureMode.ABSOLUTE, filter=FilterSettings(enabled=False))
    session.last_signal = np.ones(5)
    with pytest.raises(ValueError, match="Wavelength calibration"):
        measurement_frame(session, "x")


def test_export_calibration_yaml_and_csv(tmp_path: Path) -> None:
    session = CaptureSession(
        mode=MeasureMode.ABSORPTION,
        wavelength=WavelengthCalibration.from_polynomial(
            359.983773, 0.26482365, 2.445666e-6, -8.555e-9, enabled=True
        ),
        filter=FilterSettings(enabled=True, window_length=11, polyorder=3),
    )
    session.set_dark(np.linspace(1.0, 2.0, 8))
    session.set_blank(np.linspace(10.0, 20.0, 8))
    camera = CameraConfig(
        device_index=4,
        frame_width=1800,
        frame_height=1200,
        roi_y_start=280,
        roi_y_end=330,
        exposure=1500.0,
        gain=30.0,
        fps=2.0,
        auto_exposure=1,
        buffer_size=1,
        live_flush_frames=4,
        prefer_mjpg=True,
    )
    yaml_path, csv_path = export_calibration(
        tmp_path / "thunder_calibration",
        session,
        camera=camera,
        average_frames=10,
    )
    assert yaml_path.is_file()
    assert csv_path.is_file()
    meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert meta["schema_version"] == "1.0"
    assert meta["has_dark"] is True
    assert meta["has_blank"] is True
    assert meta["has_white"] is False
    assert meta["wavelength"]["a0"] == pytest.approx(359.983773)
    assert meta["camera"]["roi_y_start"] == 280
    assert meta["average_frames"] == 10
    table = pl.read_csv(csv_path)
    assert table.columns == ["pixel", "wavelength_nm", "dark", "white", "blank"]
    assert table.height == 8
    assert table["dark"].null_count() == 0
    assert table["blank"].null_count() == 0
    assert table["white"].null_count() == 8
    assert table["wavelength_nm"][0] == pytest.approx(359.983773)


def test_load_thunderoptics_yaml() -> None:
    cfg = load_thunder_config(ROOT / "config" / "thunderoptics.yaml")
    assert cfg.camera.device_index == 4
    assert cfg.camera.frame_width == 1920
    assert cfg.camera.frame_height == 1080
    assert cfg.camera.roi_y_start == 280
    assert cfg.camera.roi_y_end == 600
    assert cfg.camera.fps == pytest.approx(2.0)
    assert cfg.camera.buffer_size == 1
    assert cfg.camera.live_flush_frames == 4
    assert cfg.camera.prefer_mjpg is True
    assert cfg.average_frames == 10
    assert cfg.average_frames_min == 1
    assert cfg.average_frames_max == 120
    assert cfg.live_interval_ms == 150
    assert cfg.preview_max_width == 640
    assert cfg.default_mode is MeasureMode.ABSOLUTE
    assert cfg.filter.window_length == 11
    assert cfg.wavelength.enabled is True
    assert cfg.wavelength.a0 == pytest.approx(359.983773)
    assert cfg.wavelength.a1 == pytest.approx(0.26482365)
    assert cfg.wavelength.a2 == pytest.approx(2.445666e-6)
    assert cfg.wavelength.a3 == pytest.approx(-8.555e-9)
    assert cfg.save.output_path.endswith("thunder_capture.csv")
    cal = cfg.wavelength.calibration()
    assert cal.enabled
    assert cal.to_nm(np.array([0.0]))[0] == pytest.approx(359.983773)


def test_load_thunderoptics_yaml_overrides(tmp_path: Path) -> None:
    """Partial overlay merges onto defaults from config/thunderoptics.yaml."""
    path = tmp_path / "custom.yaml"
    path.write_text(
        "\n".join(
            [
                "camera:",
                "  device_index: 2",
                "  fps: 1.0",
                "acquisition:",
                "  average_frames: 5",
                "  default_mode: reflection",
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_thunder_config(path)
    assert cfg.camera.device_index == 2
    assert cfg.camera.fps == pytest.approx(1.0)
    assert cfg.camera.frame_width == 1920  # kept from defaults YAML
    assert cfg.average_frames == 5
    assert cfg.default_mode is MeasureMode.REFLECTION
    assert cfg.filter.window_length == 11


def test_default_camera_index() -> None:
    webcam, thunder = CameraDevice(0, "Integrated Camera"), CameraDevice(1, "Thunder Optics")
    assert default_camera_index([webcam, thunder], 0) == 0
    assert default_camera_index([webcam, thunder], 4) == 1
    assert default_camera_index([webcam], 4) == 0
    assert default_camera_index([], 4) == 4


def test_dshow_exposure_is_log2_seconds() -> None:
    assert dshow_exposure(1500.0) == -3  # 150 ms -> 1/8 s
    assert dshow_exposure(10000.0) == 0


class _FakeCapture:
    def __init__(self) -> None:
        self.calls: list[tuple[int, float]] = []

    def set(self, prop: int, value: float) -> bool:
        self.calls.append((prop, value))
        return True


@pytest.mark.parametrize(
    ("platform", "backend", "auto", "exposure"),
    [("linux", cv2.CAP_V4L2, 1, 1500.0), ("win32", cv2.CAP_DSHOW, 0, -3)],
)
def test_apply_mode_per_platform(
    monkeypatch: pytest.MonkeyPatch, platform: str, backend: int, auto: int, exposure: float
) -> None:
    monkeypatch.setattr(camera_module.sys, "platform", platform)
    assert camera_module.capture_backend() == backend
    cap = _FakeCapture()
    SpectrumCamera._apply_mode(cap, load_thunder_config().camera, "MJPG", 1920, 1080)
    values = dict(cap.calls)
    assert values[cv2.CAP_PROP_AUTO_EXPOSURE] == auto
    assert values[cv2.CAP_PROP_EXPOSURE] == exposure
    order = [prop for prop, _ in cap.calls]
    fourcc_last = order.index(cv2.CAP_PROP_FOURCC) > order.index(cv2.CAP_PROP_FRAME_HEIGHT)
    assert fourcc_last is (platform == "win32")
