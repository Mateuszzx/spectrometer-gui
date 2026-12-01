"""Readers that fill one canonical spectrum table."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import polars as pl

from science_spectro.instruments import Instrument
from science_spectro.preprocess import CANONICAL_COLUMNS, with_absorbance

TABULAR_SUFFIXES = {".csv", ".parquet"}
TOKU_SUFFIX = ".xlsx"
REQUIRED_TABULAR = ("sample", "wavelength_nm", "signal")


class SpectrumReader(Protocol):
    instrument: Instrument

    def read(self, path: Path) -> pl.DataFrame:
        """Read one file into the canonical spectrum table."""


class TokuSpecReader:
    """Hamamatsu C12880MA workbooks written by TokuSpec."""

    def __init__(self, instrument: Instrument) -> None:
        self.instrument = instrument

    def read(self, path: Path) -> pl.DataFrame:
        path = Path(path)
        sheets = {
            name: pl.read_excel(
                path,
                sheet_name=name,
                has_header=False,
                drop_empty_rows=False,
                drop_empty_cols=False,
            )
            for name in ("Wavelength", "RawData", "Background", "Reference")
        }
        wavelength, signal, background, reference = vectors_from_sheets(sheets)
        return canonical_frame(
            sample=path.stem,
            instrument=self.instrument.name,
            wavelength_nm=wavelength,
            signal=signal,
            background=background,
            reference=reference,
        )


class TabularReader:
    """CSV or parquet written by an own script or a future Thunder Optics saver.

    Required columns: sample, wavelength_nm, signal.
    Optional: background, reference, absorbance, instrument.
    Wavelengths must already be in nanometres.
    """

    def __init__(self, instrument: Instrument) -> None:
        self.instrument = instrument

    def read(self, path: Path) -> pl.DataFrame:
        path = Path(path)
        frame = _read_table(path)
        missing = [column for column in REQUIRED_TABULAR if column not in frame.columns]
        if missing:
            raise ValueError(
                f"{path} is missing {missing}. The tabular contract needs "
                "sample, wavelength_nm, and signal, with wavelengths in nanometres."
            )
        if "instrument" not in frame.columns:
            frame = frame.with_columns(pl.lit(self.instrument.name).alias("instrument"))
        else:
            frame = frame.with_columns(
                pl.when(pl.col("instrument").is_null())
                .then(pl.lit(self.instrument.name))
                .otherwise(pl.col("instrument"))
                .alias("instrument")
            )
        for column in ("background", "reference", "absorbance"):
            if column not in frame.columns:
                frame = frame.with_columns(pl.lit(None).cast(pl.Float64).alias(column))
        frame = frame.with_columns(
            pl.col("sample").cast(pl.Utf8),
            pl.col("instrument").cast(pl.Utf8),
            pl.col("wavelength_nm").cast(pl.Float64, strict=False),
            pl.col("signal").cast(pl.Float64, strict=False),
            pl.col("background").cast(pl.Float64, strict=False),
            pl.col("reference").cast(pl.Float64, strict=False),
            pl.col("absorbance").cast(pl.Float64, strict=False),
        )
        return with_absorbance(frame.select(list(CANONICAL_COLUMNS)))


def load_dataset(path: Path, instrument: Instrument, source: str | None = None) -> pl.DataFrame:
    """Load a file or a directory. ``source`` is ``toku`` or ``tabular``."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    kind = source or infer_source(path)
    reader: SpectrumReader
    if kind == "toku":
        reader = TokuSpecReader(instrument)
        files = _collect(path, {TOKU_SUFFIX})
    elif kind == "tabular":
        reader = TabularReader(instrument)
        files = _collect(path, TABULAR_SUFFIXES)
    else:
        raise ValueError(f"Unknown source {kind!r}. Use 'toku' or 'tabular'.")
    if not files:
        raise FileNotFoundError(f"No {kind} files in {path}")
    return pl.concat([reader.read(file) for file in files], how="vertical")


def infer_source(path: Path) -> str:
    path = Path(path)
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == TOKU_SUFFIX:
            return "toku"
        if suffix in TABULAR_SUFFIXES:
            return "tabular"
        raise ValueError(
            f"Cannot tell how to read {path.name}. Use a .xlsx workbook, "
            "a .csv or .parquet table, or pass --source."
        )
    xlsx = list(path.glob("*.xlsx"))
    tables = [file for file in path.iterdir() if file.suffix.lower() in TABULAR_SUFFIXES]
    if xlsx and tables:
        raise ValueError(
            f"{path} contains both TokuSpec workbooks and tabular files. Pass --source toku or --source tabular."
        )
    if xlsx:
        return "toku"
    if tables:
        return "tabular"
    raise FileNotFoundError(f"No spectrum files in {path}")


def canonical_frame(
    sample: str,
    instrument: str,
    wavelength_nm: np.ndarray,
    signal: np.ndarray,
    background: np.ndarray | None = None,
    reference: np.ndarray | None = None,
    absorbance: np.ndarray | None = None,
) -> pl.DataFrame:
    """One row per wavelength. Absorbance is computed when dark and reference exist."""
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    signal = np.asarray(signal, dtype=float)
    count = len(wavelength_nm)
    if len(signal) != count:
        raise ValueError(f"Sample {sample!r} signal length {len(signal)} != wavelengths {count}")
    frame = pl.DataFrame({
        "sample": [sample] * count,
        "instrument": [instrument] * count,
        "wavelength_nm": wavelength_nm,
        "signal": signal,
        "background": _optional_vector(background, count, "background", sample),
        "reference": _optional_vector(reference, count, "reference", sample),
        "absorbance": _optional_vector(absorbance, count, "absorbance", sample),
    })
    return with_absorbance(frame)


def vectors_from_sheets(
    sheets: dict[str, pl.DataFrame],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pull wavelength and counts out of TokuSpec sheet frames.

    Wavelength, Background, and Reference use the first data row.
    RawData stores a time label in the first column, so counts start at column 2.
    """
    required = ("Wavelength", "RawData", "Background", "Reference")
    missing = [name for name in required if name not in sheets]
    if missing:
        raise ValueError(f"TokuSpec workbook is missing sheets {missing}")
    wavelength = _row_floats(sheets["Wavelength"], 0, "Wavelength")
    signal = _row_floats(sheets["RawData"], 1, "RawData")[1:]
    background = _row_floats(sheets["Background"], 1, "Background")
    reference = _row_floats(sheets["Reference"], 1, "Reference")
    count = min(len(wavelength), len(signal), len(background), len(reference))
    if count == 0:
        raise ValueError("TokuSpec sheets did not contain a spectrum.")
    return wavelength[:count], signal[:count], background[:count], reference[:count]


def _row_floats(frame: pl.DataFrame, row: int, sheet: str) -> np.ndarray:
    if frame.height <= row:
        raise ValueError(f"Sheet {sheet} has no row {row + 1}")
    values = []
    for cell in frame.row(row):
        if cell is None or cell == "":
            values.append(np.nan)
            continue
        try:
            values.append(float(cell))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Sheet {sheet} row {row + 1} has a non-numeric cell {cell!r}") from exc
    return np.asarray(values, dtype=float)


def _optional_vector(
    values: np.ndarray | None,
    count: int,
    name: str,
    sample: str,
) -> list[float | None]:
    if values is None:
        return [None] * count
    array = np.asarray(values, dtype=float)
    if len(array) != count:
        raise ValueError(f"Sample {sample!r} {name} length {len(array)} != wavelengths {count}")
    return [None if not np.isfinite(value) else float(value) for value in array]


def _read_table(path: Path) -> pl.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pl.read_csv(path)
    if suffix == ".parquet":
        return pl.read_parquet(path)
    raise ValueError(f"Tabular reader cannot open {path.name}")


def _collect(path: Path, suffixes: set[str]) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() not in suffixes:
            raise ValueError(f"{path.name} is not a {sorted(suffixes)} file.")
        return [path]
    found = []
    broken = []
    for file in sorted(path.iterdir()):
        if file.suffix.lower() not in suffixes:
            continue
        if file.is_symlink() and not file.exists():
            broken.append(f"{file.name} -> {file.readlink()}")
            continue
        if file.is_file():
            found.append(file)
    if broken:
        raise FileNotFoundError(
            f"Broken workbook links in {path}: " + "; ".join(broken)
            + ". Put the .xlsx files directly in that directory."
        )
    return found
