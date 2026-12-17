"""Streamlit UI for Thunder Optics capture.

Prefer::

    uv run spectro-thunder

Or::

    uv run streamlit run src/thunder_gui/app.py
"""

from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from science_spectro.capture.camera import (
    CameraConfig,
    CameraDevice,
    SpectrumCamera,
    default_camera_index,
    list_cameras,
)
from science_spectro.capture.config import ThunderConfig, load_thunder_config
from science_spectro.capture.io import export_calibration, save_measurement
from science_spectro.capture.session import CaptureSession, FilterSettings, MeasureMode
from science_spectro.capture.spectrum import (
    WavelengthCalibration,
    dark_subtracted,
    draw_roi_overlay,
    extract_spectrum,
    wavelength_axis,
)

try:
    _LIVE_INTERVAL_MS = load_thunder_config().live_interval_ms
except Exception:  # noqa: BLE001 — fall back before UI starts
    _LIVE_INTERVAL_MS = 150


def _init_state(defaults: ThunderConfig) -> None:
    if "session" not in st.session_state:
        st.session_state.session = CaptureSession(
            mode=defaults.default_mode,
            wavelength=defaults.wavelength.calibration(),
            filter=FilterSettings(
                enabled=defaults.filter.enabled,
                window_length=defaults.filter.window_length,
                polyorder=defaults.filter.polyorder,
            ),
        )
    if "camera" not in st.session_state:
        st.session_state.camera = None
    if "last_frame_rgb" not in st.session_state:
        st.session_state.last_frame_rgb = None
    if "live" not in st.session_state:
        st.session_state.live = False
    if "status" not in st.session_state:
        st.session_state.status = "Idle"
    if "plot_x" not in st.session_state:
        st.session_state.plot_x = None
    if "plot_y" not in st.session_state:
        st.session_state.plot_y = None
    if "plot_label" not in st.session_state:
        st.session_state.plot_label = "Intensity"


@st.cache_data(show_spinner=False)
def _connected_cameras() -> list[CameraDevice]:
    """Cached so ordinary reruns do not query the OS; "Refresh cameras" clears it."""
    return list_cameras()


def _select_camera(configured: int) -> int:
    """Pick a connected camera by name; fall back to a raw index if none can be listed."""
    if st.button("Refresh cameras", width="stretch"):
        _connected_cameras.clear()
    try:
        devices = _connected_cameras()
    except Exception as exc:  # noqa: BLE001 — a manual index still works
        st.warning(f"Could not list cameras: {exc}")
        devices = []
    if not devices:
        st.caption("No cameras detected. Enter an index, or connect one and refresh.")
        return int(st.number_input("Device index", min_value=0, value=configured, step=1))
    labels = {device.index: device.label for device in devices}
    indices = list(labels)
    return st.selectbox(
        "Camera",
        options=indices,
        index=indices.index(default_camera_index(devices, configured)),
        format_func=lambda index: labels.get(index, f"Camera {index}"),
    )


def _synthetic_frame(config: CameraConfig, t: float = 0.0) -> np.ndarray:
    """BGR demo frame with a Gaussian band in the ROI (no camera needed)."""
    height, width = config.frame_height, config.frame_width
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    xs = np.arange(width, dtype=float)
    peak = 0.35 * width + 0.05 * width * np.sin(t)
    band = 40.0 * np.exp(-0.5 * ((xs - peak) / (0.04 * width)) ** 2)
    continuum = 20.0 + 10.0 * (xs / width)
    row = np.clip(continuum + band, 0, 255).astype(np.uint8)
    frame[config.roi_y_start : config.roi_y_end, :, :] = row[:, None]
    return frame


def _ensure_camera(config: CameraConfig) -> SpectrumCamera:
    camera: SpectrumCamera | None = st.session_state.camera
    if camera is not None and camera.is_open and camera.config == config:
        return camera
    if camera is not None:
        camera.close()
    camera = SpectrumCamera(config)
    camera.open()
    st.session_state.camera = camera
    if camera.resolution_note:
        st.session_state.status = camera.resolution_note
    elif camera.actual_width and camera.actual_height:
        st.session_state.status = (
            f"Camera ready at {camera.actual_width}×{camera.actual_height} "
            "(full negotiated width for measurements)"
        )
    return camera


def _read_once(
    *,
    use_synthetic: bool,
    config: CameraConfig,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Capture at full configured resolution. UI preview may downscale for display only."""
    if use_synthetic:
        spectra = []
        frame = None
        for i in range(n_frames):
            frame = _synthetic_frame(config, t=time.time() + i)
            spectrum = extract_spectrum(frame, config.roi_y_start, config.roi_y_end)
            if spectrum.shape[0] != config.frame_width:
                raise RuntimeError(
                    f"Synthetic spectrum length {spectrum.shape[0]} != "
                    f"configured width {config.frame_width}."
                )
            spectra.append(spectrum)
            if i + 1 < n_frames:
                time.sleep(config.frame_interval_s)
        assert frame is not None
        return frame, np.mean(np.stack(spectra, axis=0), axis=0)
    camera = _ensure_camera(config)
    frame, spectrum = camera.read_averaged(n_frames)
    if spectrum.shape[0] != frame.shape[1]:
        raise RuntimeError("Measurement spectrum is not full frame width.")
    if camera.actual_width is not None and spectrum.shape[0] != camera.actual_width:
        raise RuntimeError(
            f"Measurement spectrum length {spectrum.shape[0]} != "
            f"negotiated width {camera.actual_width}."
        )
    return frame, spectrum


def _capture_resolution_label(frame: np.ndarray, spectrum: np.ndarray) -> str:
    height, width = frame.shape[:2]
    return f"{width}×{height} px, {len(spectrum)} spectral bins (full width)"


def _read_live(*, use_synthetic: bool, config: CameraConfig) -> tuple[np.ndarray, np.ndarray]:
    """Single freshest frame for the live view (flush driver backlog)."""
    if use_synthetic:
        frame = _synthetic_frame(config, t=time.time())
        spectrum = extract_spectrum(frame, config.roi_y_start, config.roi_y_end)
        return frame, spectrum
    return _ensure_camera(config).read_frame(latest=True)


def _update_plot(session: CaptureSession, signal: np.ndarray) -> None:
    x_axis, values, label = session.process(signal)
    st.session_state.plot_x = x_axis
    st.session_state.plot_y = values
    st.session_state.plot_label = label


def _update_live_plot(session: CaptureSession, signal: np.ndarray) -> None:
    """Always feed the live chart. Fall back to dark-subtracted intensity if mode is blocked."""
    try:
        _update_plot(session, signal)
        return
    except ValueError:
        pass
    values = dark_subtracted(np.asarray(signal, dtype=float), session.dark)
    st.session_state.plot_x = wavelength_axis(len(values), session.wavelength)
    st.session_state.plot_y = values
    st.session_state.plot_label = (
        "Intensity (dark subtracted)" if session.dark is not None else "Intensity (raw)"
    )


def _downscale_rgb(frame_rgb: np.ndarray, max_width: int) -> np.ndarray:
    height, width = frame_rgb.shape[:2]
    if width <= max_width:
        return frame_rgb
    scale = max_width / float(width)
    size = (max_width, max(1, int(round(height * scale))))
    return cv2.resize(frame_rgb, size, interpolation=cv2.INTER_AREA)


def _roi_preview(
    frame_rgb: np.ndarray,
    config: CameraConfig,
    *,
    max_width: int,
) -> np.ndarray:
    marked = draw_roi_overlay(frame_rgb, config.roi_y_start, config.roi_y_end)
    return _downscale_rgb(marked, max_width)


def _spectrum_figure(session: CaptureSession, *, live: bool = False) -> go.Figure:
    fig = go.Figure()
    x_axis = st.session_state.plot_x
    y_axis = st.session_state.plot_y
    if x_axis is not None and y_axis is not None:
        xs = np.asarray(x_axis, dtype=float)
        ys = np.asarray(y_axis, dtype=float)
        if live and len(xs) > 320:
            step = max(1, len(xs) // 320)
            xs = xs[::step]
            ys = ys[::step]
        fig.add_trace(
            go.Scattergl(
                x=xs,
                y=ys,
                mode="lines",
                line={"color": "#1f4e79", "width": 2},
                name=st.session_state.plot_label or "spectrum",
            )
        )
    fig.update_layout(
        margin={"l": 40, "r": 20, "t": 30, "b": 40},
        height=300 if live else 360,
        xaxis_title="Wavelength [nm]" if session.wavelength.enabled else "Pixel index",
        yaxis_title=st.session_state.plot_label or "Signal",
        template="plotly_white",
        uirevision="thunder-live" if live else "thunder-static",
        showlegend=False,
    )
    fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="#888888")
    return fig


_CALIBRATION_COLORS = {
    "dark": "#555555",
    "white": "#c4a35a",
    "blank": "#2a9d8f",
}


def _calibration_figure(session: CaptureSession) -> go.Figure | None:
    curves = session.calibration_curves()
    if not curves:
        return None
    fig = go.Figure()
    for name, curve in curves:
        values = np.asarray(curve, dtype=float)
        x_axis = wavelength_axis(len(values), session.wavelength)
        fig.add_trace(
            go.Scattergl(
                x=x_axis,
                y=values,
                mode="lines",
                name=name,
                line={"color": _CALIBRATION_COLORS.get(name, "#1f4e79"), "width": 2},
            )
        )
    fig.update_layout(
        margin={"l": 40, "r": 20, "t": 30, "b": 40},
        height=280,
        xaxis_title="Wavelength [nm]" if session.wavelength.enabled else "Pixel index",
        yaxis_title="Raw intensity",
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        uirevision="thunder-calibration",
    )
    return fig


def _render_mode_calibration_panel(session: CaptureSession) -> None:
    """Formula + dark/white/blank reference plots for the active mode."""
    title, latex = session.formula()
    st.divider()
    st.subheader("Mode calibration")
    st.markdown(f"**{title}**")
    st.latex(latex)
    if session.mode is MeasureMode.ABSOLUTE:
        st.caption("Uses the dark spectrum when captured; otherwise raw intensity is shown.")
    elif session.mode is MeasureMode.REFLECTION:
        st.caption("Needs dark + white-plane reference before reflectance can be computed.")
    else:
        st.caption("Needs dark + blank-cuvette reference before absorbance can be computed.")

    fig = _calibration_figure(session)
    if fig is None:
        st.info("No calibration spectra yet. Capture dark / white / blank for this mode.")
        return
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    missing = []
    if session.mode is MeasureMode.ABSOLUTE and session.dark is None:
        missing.append("dark")
    if session.mode is MeasureMode.REFLECTION:
        if session.dark is None:
            missing.append("dark")
        if session.white is None:
            missing.append("white")
    if session.mode is MeasureMode.ABSORPTION:
        if session.dark is None:
            missing.append("dark")
        if session.blank is None:
            missing.append("blank")
    if missing:
        st.warning("Still missing: " + ", ".join(missing))


@st.fragment(run_every=timedelta(milliseconds=_LIVE_INTERVAL_MS))
def _live_panel(
    *,
    use_synthetic: bool,
    config: CameraConfig,
    preview_max_width: int,
) -> None:
    """Low-latency live ROI + spectrum refresh."""
    if not st.session_state.live:
        st.caption("Live mode off.")
        return
    session: CaptureSession = st.session_state.session
    try:
        frame, spectrum = _read_live(use_synthetic=use_synthetic, config=config)
        st.session_state.last_frame_rgb = frame[:, :, ::-1]
        _update_live_plot(session, spectrum)
        st.session_state.status = f"Live (~{_LIVE_INTERVAL_MS} ms refresh, buffer flushed)"
        left, right = st.columns([1, 1.4])
        with left:
            st.image(
                _roi_preview(
                    st.session_state.last_frame_rgb,
                    config,
                    max_width=preview_max_width,
                ),
                channels="RGB",
                width="stretch",
            )
            st.caption(f"ROI_Y start={config.roi_y_start} · ROI_Y end={config.roi_y_end}")
        with right:
            st.plotly_chart(
                _spectrum_figure(session, live=True),
                width="stretch",
                config={"displayModeBar": False, "staticPlot": False},
                key="live_spectrum_plot",
            )
    except Exception as exc:  # noqa: BLE001 — surface in UI
        st.session_state.live = False
        st.session_state.status = f"Live stopped: {exc}"
        st.error(str(exc))


def run() -> None:
    st.set_page_config(page_title="Thunder Optics Capture", layout="wide")
    defaults = load_thunder_config()
    cam0 = defaults.camera
    _init_state(defaults)
    session: CaptureSession = st.session_state.session

    st.title("Thunder Optics capture")
    st.caption(
        f"{cam0.fps:g} Hz acquisition · dark / absolute / reflection / absorption · "
        "Savitzky–Golay · Polars tabular export"
    )
    if defaults.source_path is not None:
        st.sidebar.caption(f"Defaults: `{defaults.source_path}`")

    with st.sidebar:
        st.header("Camera")
        use_synthetic = st.checkbox(
            "Synthetic demo (no camera)", value=defaults.synthetic_demo
        )
        device_index = _select_camera(cam0.device_index)
        frame_width = st.number_input(
            "Frame width", min_value=160, value=cam0.frame_width, step=16
        )
        frame_height = st.number_input(
            "Frame height", min_value=120, value=cam0.frame_height, step=16
        )
        roi_y_start = st.number_input(
            "ROI Y start", min_value=0, value=cam0.roi_y_start, step=1
        )
        roi_y_end = st.number_input(
            "ROI Y end", min_value=1, value=cam0.roi_y_end, step=1
        )
        exposure = st.number_input(
            "Exposure [×100 µs]",
            min_value=1.0,
            value=float(cam0.exposure),
            step=50.0,
            help="On Windows this is rounded to the nearest power of two in seconds (1/4, 1/8, …).",
        )
        gain = st.number_input("Gain", min_value=0.0, value=float(cam0.gain), step=1.0)
        fps = st.number_input(
            "Acquisition rate [Hz]", min_value=0.1, value=float(cam0.fps), step=0.1
        )

        st.header("Mode")
        mode_options = [
            MeasureMode.ABSOLUTE,
            MeasureMode.REFLECTION,
            MeasureMode.ABSORPTION,
        ]
        mode_index = mode_options.index(defaults.default_mode)
        mode_choice = st.selectbox(
            "Measurement mode",
            options=mode_options,
            index=mode_index,
            format_func=lambda mode: {
                MeasureMode.ABSOLUTE: "Absolute (dark-subtracted intensity)",
                MeasureMode.REFLECTION: "Reflection (white-plane reference)",
                MeasureMode.ABSORPTION: "Absorption (blank cuvette)",
            }[mode],
        )
        session.mode = mode_choice

        st.header("Savitzky–Golay")
        sg_on = st.checkbox("Enable filter", value=defaults.filter.enabled)
        sg_window = st.slider(
            "Window length (odd)",
            min_value=5,
            max_value=51,
            value=int(defaults.filter.window_length),
            step=2,
        )
        sg_poly = st.slider(
            "Polynomial order",
            min_value=1,
            max_value=5,
            value=int(defaults.filter.polyorder),
        )
        session.filter = FilterSettings(enabled=sg_on, window_length=sg_window, polyorder=sg_poly)

        st.header("Wavelength calibration")
        st.caption("λ(x) = a0 + a1·x + a2·x² + a3·x³  (a3 = D)")
        wl = defaults.wavelength
        use_wl = st.checkbox("Use 3rd-order polynomial (nm)", value=wl.enabled)
        col_a, col_b = st.columns(2)
        with col_a:
            a0 = st.number_input("a0", value=float(wl.a0), format="%.8f")
            a1 = st.number_input("a1", value=float(wl.a1), format="%.8f")
        with col_b:
            a2 = st.number_input("a2", value=float(wl.a2), format="%.8e")
            a3 = st.number_input("a3 (D)", value=float(wl.a3), format="%.8e")
        if use_wl:
            session.wavelength = WavelengthCalibration.from_polynomial(
                a0, a1, a2, a3, enabled=True
            )
        else:
            session.wavelength = WavelengthCalibration.from_polynomial(
                a0, a1, a2, a3, enabled=False
            )

        st.header("Save")
        sample_id = st.text_input("Sample id", value=defaults.save.sample_id)
        out_path = st.text_input("Measurement CSV path", value=defaults.save.output_path)
        calib_path = st.text_input(
            "Calibration export stem",
            value=defaults.save.calibration_path,
            help="Writes <stem>.yaml (coeffs / ROI / mode) and <stem>.csv (dark / white / blank).",
        )

    if int(roi_y_end) <= int(roi_y_start):
        st.error("ROI Y end must be greater than ROI Y start.")
        return

    config = CameraConfig(
        device_index=int(device_index),
        frame_width=int(frame_width),
        frame_height=int(frame_height),
        roi_y_start=int(roi_y_start),
        roi_y_end=int(roi_y_end),
        exposure=float(exposure),
        gain=float(gain),
        fps=float(fps),
        auto_exposure=cam0.auto_exposure,
        buffer_size=cam0.buffer_size,
        live_flush_frames=cam0.live_flush_frames,
        prefer_mjpg=cam0.prefer_mjpg,
    )

    st.info(st.session_state.status)
    blocker = session.ready_message()
    if blocker:
        st.warning(blocker)

    avg_col, _ = st.columns([1, 3])
    with avg_col:
        n_avg = st.number_input(
            "Average images",
            min_value=int(defaults.average_frames_min),
            max_value=int(defaults.average_frames_max),
            value=int(defaults.average_frames),
            step=1,
            help=(
                "Number of camera frames averaged for each dark, white/blank, and measure. "
                f"Default from config: {defaults.average_frames}."
            ),
        )
    st.caption(
        f"Each capture averages {int(n_avg)} frame(s) at {float(fps):g} Hz "
        f"(~{int(n_avg) / float(fps):.1f} s) at full {int(frame_width)}×{int(frame_height)} "
        "resolution — preview downscaling never affects dark / reference / measure."
    )

    cols = st.columns(5)
    with cols[0]:
        if st.button("Capture dark", width="stretch"):
            try:
                frame, spectrum = _read_once(
                    use_synthetic=use_synthetic, config=config, n_frames=int(n_avg)
                )
                session.set_dark(spectrum)
                st.session_state.last_frame_rgb = frame[:, :, ::-1]
                st.session_state.status = (
                    f"Dark stored ({n_avg} frames) · {_capture_resolution_label(frame, spectrum)}"
                )
                if session.mode is MeasureMode.ABSOLUTE:
                    _update_plot(session, spectrum)
            except Exception as exc:  # noqa: BLE001
                st.session_state.status = f"Dark failed: {exc}"
                st.error(str(exc))
    with cols[1]:
        ref_label = (
            "Capture white"
            if session.mode is MeasureMode.REFLECTION
            else "Capture blank"
        )
        if st.button(
            ref_label,
            width="stretch",
            disabled=session.mode is MeasureMode.ABSOLUTE,
        ):
            try:
                frame, spectrum = _read_once(
                    use_synthetic=use_synthetic, config=config, n_frames=int(n_avg)
                )
                res = _capture_resolution_label(frame, spectrum)
                if session.mode is MeasureMode.REFLECTION:
                    session.set_white(spectrum)
                    st.session_state.status = f"White reference stored ({n_avg} frames) · {res}"
                else:
                    session.set_blank(spectrum)
                    st.session_state.status = f"Blank reference stored ({n_avg} frames) · {res}"
                st.session_state.last_frame_rgb = frame[:, :, ::-1]
            except Exception as exc:  # noqa: BLE001
                st.session_state.status = f"Reference failed: {exc}"
                st.error(str(exc))
    with cols[2]:
        if st.button("Measure", width="stretch", disabled=blocker is not None):
            try:
                frame, spectrum = _read_once(
                    use_synthetic=use_synthetic, config=config, n_frames=int(n_avg)
                )
                _update_plot(session, spectrum)
                st.session_state.last_frame_rgb = frame[:, :, ::-1]
                st.session_state.status = (
                    f"Measured ({n_avg} frames @ {fps:g} Hz) · "
                    f"{_capture_resolution_label(frame, spectrum)}"
                )
            except Exception as exc:  # noqa: BLE001
                st.session_state.status = f"Measure failed: {exc}"
                st.error(str(exc))
    with cols[3]:
        if st.button("Save CSV", width="stretch"):
            try:
                saved = save_measurement(Path(out_path), session, sample_id)
                st.session_state.status = f"Wrote {out_path} ({saved.height} rows)"
                st.success(st.session_state.status)
            except Exception as exc:  # noqa: BLE001
                st.session_state.status = f"Save failed: {exc}"
                st.error(str(exc))
    with cols[4]:
        if st.button("Export calibration", width="stretch"):
            try:
                yaml_path, csv_path = export_calibration(
                    Path(calib_path),
                    session,
                    camera=config,
                    average_frames=int(n_avg),
                )
                st.session_state.status = f"Calibration → {yaml_path.name} + {csv_path.name}"
                st.success(st.session_state.status)
            except Exception as exc:  # noqa: BLE001
                st.session_state.status = f"Calibration export failed: {exc}"
                st.error(str(exc))

    live_cols = st.columns([1, 1, 2])
    with live_cols[0]:
        if st.button("Start live", width="stretch"):
            st.session_state.live = True
    with live_cols[1]:
        if st.button("Stop live", width="stretch"):
            st.session_state.live = False
            st.session_state.status = "Live stopped"
    with live_cols[2]:
        if st.button("Clear calibrations", width="stretch"):
            session.clear_references()
            st.session_state.plot_x = None
            st.session_state.plot_y = None
            st.session_state.status = "Calibrations cleared"

    st.caption(
        f"Dark: {'yes' if session.dark is not None else 'no'} · "
        f"White: {'yes' if session.white is not None else 'no'} · "
        f"Blank: {'yes' if session.blank is not None else 'no'}"
    )

    if st.session_state.live:
        st.subheader("Live view")
        _live_panel(
            use_synthetic=use_synthetic,
            config=config,
            preview_max_width=int(defaults.preview_max_width),
        )
    else:
        left, right = st.columns([1, 1.4])
        with left:
            st.subheader("Sensor ROI")
            st.caption(f"ROI_Y start={config.roi_y_start} · ROI_Y end={config.roi_y_end}")
            if st.session_state.last_frame_rgb is not None:
                st.image(
                    _roi_preview(
                        st.session_state.last_frame_rgb,
                        config,
                        max_width=int(defaults.preview_max_width),
                    ),
                    channels="RGB",
                    width="stretch",
                )
            else:
                st.write("No frame yet. Capture or start live to see the ROI bounds.")
        with right:
            st.subheader("Spectrum")
            st.plotly_chart(_spectrum_figure(session), width="stretch")

    _render_mode_calibration_panel(session)


run()
