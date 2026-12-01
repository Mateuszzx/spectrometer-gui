"""OpenCV V4L2 capture for the Thunder Optics camera spectrometer."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from science_spectro.capture.spectrum import extract_spectrum


@dataclass(frozen=True)
class CameraConfig:
    """Hardware and ROI settings. Build via ``load_thunder_config().camera``."""

    device_index: int
    frame_width: int
    frame_height: int
    roi_y_start: int
    roi_y_end: int
    exposure: float
    gain: float
    fps: float
    auto_exposure: int
    buffer_size: int = 1
    live_flush_frames: int = 4
    prefer_mjpg: bool = True

    @property
    def frame_interval_s(self) -> float:
        return 1.0 / self.fps if self.fps > 0 else 0.5


class SpectrumCamera:
    """Read grayscale frames and the vertical-ROI mean spectrum at full frame width."""

    def __init__(self, config: CameraConfig | None = None) -> None:
        if config is None:
            from science_spectro.capture.config import load_thunder_config

            config = load_thunder_config().camera
        self.config = config
        self._cap: cv2.VideoCapture | None = None
        self.actual_width: int | None = None
        self.actual_height: int | None = None
        self.resolution_note: str | None = None

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> None:
        if self.is_open:
            return
        cfg = self.config
        cap = cv2.VideoCapture(cfg.device_index, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open /dev/video{cfg.device_index}")
        self._cap = cap

        width, height = self._request_native_resolution(cap, cfg)
        self.actual_width = width
        self.actual_height = height

        if width == cfg.frame_width and height == cfg.frame_height:
            self.resolution_note = f"Camera at native {width}×{height}."
        else:
            self.resolution_note = (
                f"Requested {cfg.frame_width}×{cfg.frame_height} but driver gave "
                f"{width}×{height}. Check that prefer_mjpg is true and no other app "
                "holds the device; measurements still use the full negotiated width."
            )

        if cfg.roi_y_end > height:
            self.close()
            raise RuntimeError(
                f"ROI Y end={cfg.roi_y_end} is outside negotiated frame height {height}. "
                "Lower roi_y_end in config/thunderoptics.yaml or the sidebar."
            )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.actual_width = None
        self.actual_height = None
        self.resolution_note = None

    def __enter__(self) -> SpectrumCamera:
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def flush(self, n_frames: int | None = None) -> None:
        """Discard queued frames so the next read is closer to real time."""
        if not self.is_open:
            return
        assert self._cap is not None
        count = self.config.live_flush_frames if n_frames is None else n_frames
        for _ in range(max(0, int(count))):
            self._cap.grab()

    def read_frame(self, *, latest: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Return full-resolution BGR frame and ROI-averaged spectrum (one bin per column)."""
        if not self.is_open:
            raise RuntimeError("Camera is not open.")
        assert self._cap is not None
        if latest:
            self.flush()
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to grab a frame from the camera.")
        return frame, self._spectrum_full_resolution(frame)

    def read_averaged(
        self,
        n_frames: int,
        *,
        settle_s: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Average ``n_frames`` full-resolution spectra at the configured frame interval.

        Preview downscaling is never applied here — only the UI display path may resize.
        Flushes the driver queue once, then samples without further backlog.
        Returns the last BGR frame and the mean spectrum (length = frame width).
        """
        import time

        if n_frames < 1:
            raise ValueError("n_frames must be >= 1")
        interval = settle_s if settle_s is not None else self.config.frame_interval_s
        self.flush()
        buffer: list[np.ndarray] = []
        frame = None
        for index in range(n_frames):
            frame, spectrum = self.read_frame(latest=False)
            buffer.append(spectrum)
            if index + 1 < n_frames and interval > 0:
                time.sleep(interval)
        assert frame is not None
        stacked = np.stack(buffer, axis=0)
        if stacked.shape[1] != frame.shape[1]:
            raise RuntimeError("Averaged spectra lost full horizontal resolution.")
        return frame, np.mean(stacked, axis=0)

    def _request_native_resolution(
        self,
        cap: cv2.VideoCapture,
        cfg: CameraConfig,
    ) -> tuple[int, int]:
        """Ask V4L2 for the configured native size; try MJPEG then raw if needed."""
        attempts: list[tuple[str | None, int, int]] = []
        if cfg.prefer_mjpg:
            attempts.append(("MJPG", cfg.frame_width, cfg.frame_height))
        attempts.append((None, cfg.frame_width, cfg.frame_height))
        # Fallbacks if the driver rejects the native mode.
        if (cfg.frame_width, cfg.frame_height) != (1800, 1200):
            attempts.append(("MJPG", 1800, 1200))
            attempts.append((None, 1800, 1200))
        attempts.extend(
            [
                ("MJPG", 1280, 720),
                (None, 1280, 720),
            ]
        )

        best: tuple[int, int] | None = None
        for fourcc_name, req_w, req_h in attempts:
            self._apply_mode(cap, cfg, fourcc_name, req_w, req_h)
            width, height = self._probe_resolution(cap)
            if best is None or width * height > best[0] * best[1]:
                best = (width, height)
            if width >= cfg.frame_width and height >= cfg.frame_height:
                return width, height
            if width == req_w and height == req_h:
                return width, height

        assert best is not None
        return best

    @staticmethod
    def _apply_mode(
        cap: cv2.VideoCapture,
        cfg: CameraConfig,
        fourcc_name: str | None,
        width: int,
        height: int,
    ) -> None:
        if fourcc_name is not None:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_name))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, max(1, int(cfg.buffer_size)))
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, cfg.auto_exposure)
        cap.set(cv2.CAP_PROP_EXPOSURE, cfg.exposure)
        cap.set(cv2.CAP_PROP_GAIN, cfg.gain)

    def _probe_resolution(self, cap: cv2.VideoCapture) -> tuple[int, int]:
        """Read a few frames / properties until a valid size is known."""
        self.flush(max(self.config.live_flush_frames, 2))
        probe = None
        for _ in range(8):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                probe = frame
                break
        if probe is not None:
            height, width = int(probe.shape[0]), int(probe.shape[1])
        else:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            raise RuntimeError(
                "Opened the camera but could not determine frame size. "
                "Check the device index and that another app is not holding the camera."
            )
        return width, height

    def _spectrum_full_resolution(self, frame: np.ndarray) -> np.ndarray:
        """Extract the spectrum and require one sample per sensor column."""
        cfg = self.config
        height, width = frame.shape[:2]
        if width <= 0 or height <= 0:
            raise RuntimeError("Camera returned an empty frame.")
        if self.actual_width is not None and width != self.actual_width:
            raise RuntimeError(
                f"Frame width changed from {self.actual_width} to {width} during capture."
            )
        spectrum = extract_spectrum(frame, cfg.roi_y_start, min(cfg.roi_y_end, height))
        if spectrum.shape[0] != width:
            raise RuntimeError(
                f"Spectrum length {spectrum.shape[0]} != frame width {width}; "
                "measurement must keep full horizontal resolution."
            )
        return spectrum
