"""Absorbance, binning, and spectral transforms on the canonical table."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.signal import savgol_filter

from science_spectro.instruments import Instrument, bin_edges

CANONICAL_COLUMNS = (
    "sample",
    "instrument",
    "wavelength_nm",
    "signal",
    "background",
    "reference",
    "absorbance",
)


def beer_lambert_absorbance(
    signal: np.ndarray,
    background: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Dark-corrected absorbance. Non-positive corrected terms stay missing."""
    signal = np.asarray(signal, dtype=float)
    background = np.asarray(background, dtype=float)
    reference = np.asarray(reference, dtype=float)
    corrected = signal - background
    corrected_ref = reference - background
    absorbance = np.full(signal.shape, np.nan, dtype=float)
    valid = (corrected > 0) & (corrected_ref > 0)
    absorbance[valid] = -np.log10(corrected[valid] / corrected_ref[valid])
    return absorbance


def with_absorbance(frame: pl.DataFrame) -> pl.DataFrame:
    """Fill absorbance where dark and reference exist and absorbance is missing."""
    signal = frame["signal"].to_numpy()
    background = _numeric(frame, "background")
    reference = _numeric(frame, "reference")
    computed = beer_lambert_absorbance(signal, background, reference)
    if "absorbance" in frame.columns:
        existing = _numeric(frame, "absorbance")
        missing = ~np.isfinite(existing)
        existing = existing.copy()
        existing[missing] = computed[missing]
        computed = existing
    out = frame.with_columns(pl.Series("absorbance", _nan_to_none(computed)))
    return _ordered(out)


def align_spectra(
    frame: pl.DataFrame,
    instrument: Instrument,
    channel: str,
    grid_nm: float | None = None,
) -> pl.DataFrame:
    """Put every sample on one wavelength grid.

    A positive bin step averages into those bins. A step of 0 keeps native
    wavelengths and interpolates every sample onto the longest native grid.
    """
    _require_channel(frame, channel)
    wavelengths = frame["wavelength_nm"].drop_nulls().to_numpy()
    data_min = float(np.min(wavelengths)) if len(wavelengths) else None
    data_max = float(np.max(wavelengths)) if len(wavelengths) else None
    edges = bin_edges(instrument, grid_nm=grid_nm, data_min_nm=data_min, data_max_nm=data_max)
    pieces: list[pl.DataFrame] = []
    if edges is None:
        grid = _native_grid(frame)
        for sample in _samples(frame):
            part = frame.filter(pl.col("sample") == sample).sort("wavelength_nm")
            wl = part["wavelength_nm"].to_numpy()
            values = _numeric(part, channel)
            on_grid = np.interp(grid, wl, values, left=np.nan, right=np.nan)
            pieces.append(_curve_frame(sample, grid, on_grid, np.full(len(grid), np.nan), np.ones(len(grid))))
        aligned = pl.concat(pieces)
        return _drop_incomplete_wavelengths(aligned)
    centers = 0.5 * (edges[:-1] + edges[1:])
    for sample in _samples(frame):
        part = frame.filter(pl.col("sample") == sample)
        means, stds, counts = bin_curve(
            part["wavelength_nm"].to_numpy(),
            _numeric(part, channel),
            edges,
        )
        means = _fill_internal_nans(means)
        pieces.append(_curve_frame(sample, centers, means, stds, counts.astype(float)))
    return pl.concat(pieces)


def bin_curve(
    wavelength_nm: np.ndarray,
    values: np.ndarray,
    edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, sample standard deviation, and count inside each bin."""
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    values = np.asarray(values, dtype=float)
    means = np.empty(len(edges) - 1, dtype=float)
    stds = np.empty(len(edges) - 1, dtype=float)
    counts = np.empty(len(edges) - 1, dtype=int)
    for index, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        chosen = values[(wavelength_nm >= lo) & (wavelength_nm < hi)]
        chosen = chosen[np.isfinite(chosen)]
        counts[index] = len(chosen)
        means[index] = float(np.mean(chosen)) if len(chosen) else np.nan
        stds[index] = float(np.std(chosen, ddof=1)) if len(chosen) > 1 else np.nan
    return means, stds, counts


def blank_sigma(means: np.ndarray, stds: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Heteroscedastic scale from a blank spectrum, floored at 0.005 AU."""
    counts_safe = np.maximum(np.asarray(counts, dtype=float), 1.0)
    stds = np.asarray(stds, dtype=float)
    stds = np.where(np.isfinite(stds), stds, 0.0)
    raw = np.sqrt(np.asarray(means, dtype=float) ** 2 + (stds ** 2) / counts_safe)
    smoothed = _centered_mean(raw, window=3)
    smoothed = np.where(np.isfinite(smoothed), smoothed, 0.005)
    return np.maximum(smoothed, 0.005)


def snv(matrix: np.ndarray) -> np.ndarray:
    """Standard normal variate, one spectrum per row."""
    matrix = np.asarray(matrix, dtype=float)
    centered = matrix - matrix.mean(axis=1, keepdims=True)
    scale = matrix.std(axis=1, keepdims=True)
    return centered / (scale + 1e-8)


def second_derivative(matrix: np.ndarray, window: int = 7, polyorder: int = 2) -> np.ndarray:
    """Savitzky–Golay second derivative along each spectrum."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape[1] < window:
        raise ValueError(
            f"Savitzky–Golay window {window} is longer than the spectrum ({matrix.shape[1]} points)."
        )
    return np.vstack([
        savgol_filter(row, window_length=window, polyorder=polyorder, deriv=2)
        for row in matrix
    ])


def to_matrix(aligned: pl.DataFrame, samples: list[str] | None = None) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return sample names, wavelength centers, and a samples-by-wavelength matrix."""
    order = samples if samples is not None else _samples(aligned)
    wavelengths = aligned["wavelength_nm"].unique().sort().to_numpy()
    rows = []
    for sample in order:
        part = aligned.filter(pl.col("sample") == sample).sort("wavelength_nm")
        if part.height != len(wavelengths):
            raise ValueError(f"Sample {sample!r} is not on the common wavelength grid.")
        rows.append(part["value"].to_numpy())
    if not rows:
        raise ValueError("No spectra to stack.")
    return list(order), wavelengths, np.vstack(rows)


def nonpositive_counts(
    frame: pl.DataFrame,
    wavelength_min: float | None = None,
    wavelength_max: float | None = None,
) -> dict[str, int]:
    """Count non-positive dark-corrected signals, optionally inside a window."""
    view = frame
    if wavelength_min is not None:
        view = view.filter(pl.col("wavelength_nm") >= wavelength_min)
    if wavelength_max is not None:
        view = view.filter(pl.col("wavelength_nm") <= wavelength_max)
    counts: dict[str, int] = {}
    for sample in _samples(frame):
        part = view.filter(pl.col("sample") == sample)
        if part.is_empty():
            counts[sample] = 0
            continue
        background = _numeric(part, "background")
        signal = _numeric(part, "signal")
        corrected = np.where(np.isfinite(background), signal - background, signal)
        counts[sample] = int(np.sum(np.isfinite(corrected) & (corrected <= 0)))
    return counts


def _samples(frame: pl.DataFrame) -> list[str]:
    return frame["sample"].unique(maintain_order=True).to_list()


def _require_channel(frame: pl.DataFrame, channel: str) -> None:
    if channel not in frame.columns:
        raise ValueError(f"Unknown channel {channel!r}. Expected one of {CANONICAL_COLUMNS}.")
    finite = frame.filter(pl.col(channel).is_not_null() & pl.col(channel).is_not_nan())
    if finite.is_empty():
        raise ValueError(f"Channel {channel!r} has no finite values.")


def _numeric(frame: pl.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        return np.full(frame.height, np.nan)
    return frame[column].cast(pl.Float64, strict=False).fill_null(np.nan).to_numpy()


def _nan_to_none(values: np.ndarray) -> list[float | None]:
    return [None if not np.isfinite(value) else float(value) for value in values]


def _ordered(frame: pl.DataFrame) -> pl.DataFrame:
    missing = [column for column in CANONICAL_COLUMNS if column not in frame.columns]
    if missing:
        frame = frame.with_columns([pl.lit(None).alias(column) for column in missing])
    return frame.select(list(CANONICAL_COLUMNS))


def _curve_frame(
    sample: str,
    wavelength_nm: np.ndarray,
    values: np.ndarray,
    stds: np.ndarray,
    counts: np.ndarray,
) -> pl.DataFrame:
    return pl.DataFrame({
        "sample": [sample] * len(wavelength_nm),
        "wavelength_nm": wavelength_nm.astype(float),
        "value": values.astype(float),
        "std": stds.astype(float),
        "count": counts.astype(float),
    })


def _native_grid(frame: pl.DataFrame) -> np.ndarray:
    lengths = (
        frame.group_by("sample", maintain_order=True)
        .agg(pl.len().alias("n"))
        .sort("n", descending=True)
    )
    reference = lengths["sample"][0]
    return (
        frame.filter(pl.col("sample") == reference)
        .sort("wavelength_nm")["wavelength_nm"]
        .to_numpy()
    )


def _drop_incomplete_wavelengths(aligned: pl.DataFrame) -> pl.DataFrame:
    complete = (
        aligned.group_by("wavelength_nm")
        .agg(pl.col("value").is_finite().all().alias("ok"))
        .filter(pl.col("ok"))
    )
    if complete.is_empty():
        raise ValueError("Native spectra do not share any wavelength overlap.")
    return aligned.join(complete.select("wavelength_nm"), on="wavelength_nm", how="inner").sort(
        ["sample", "wavelength_nm"]
    )


def _fill_internal_nans(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float).copy()
    good = np.isfinite(values)
    if good.all() or not good.any():
        return values
    index = np.arange(len(values))
    values[~good] = np.interp(index[~good], index[good], values[good])
    return values


def _centered_mean(values: np.ndarray, window: int = 3) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    radius = window // 2
    out = np.empty(len(values), dtype=float)
    for index in range(len(values)):
        piece = values[max(0, index - radius) : index + radius + 1]
        out[index] = np.nanmean(piece)
    return out
