# Thunder Optics capture

Capture software for the [Thunder Optics C Spectrometer](https://thunderoptics.fr/product/sma-e-spectrometer/) (sold earlier as the SMA-E). The instrument is a USB camera spectrometer with an SMA 905 fibre port. This app opens it as a video device, averages frames, and saves one spectrum per measurement.

Classical ML and the Bayesian fits live in the separate `science_analysis` project.

## Instrument

Figures below are copied from the product page. Where that page prints two values, both are listed.

| | |
| --- | --- |
| Optical port | SMA 905 |
| Sensor | colour CMOS, 1800×1200, 1/3 inch |
| Spectral pixels | 1800 (one bin per sensor column) |
| Grating | 1000 lines/mm, slit 100 µm |
| Wavelength range | 350–880 nm in the description, 350–920 nm in the specification table |
| Resolution at 550 nm | under 1 nm in the description, under 3 nm in the specification table |
| ADC | 8 bit |
| Integration time | 50 ms–0.5 s, and separately 0.5–500 ms, as printed |
| Power | USB 2.0 |
| Vendor software | Windows, with a calibration file meant for Spectragryph |

The calibration file ships on the USB stick with the device. Spectragryph is not used here. Copy that calibration into `config/thunderoptics.yaml` as the cubic

```
λ(x) = a0 + a1·x + a2·x² + a3·x³
```

`x` is the column index of the frame the camera actually delivers. A polynomial fitted on the native 1800 columns is wrong if the driver instead delivers 1920 columns. The file in this repository currently requests 1920×1080. Set `frame_width` and `frame_height` to the mode the calibration was measured on. For this spectrometer that is the 1800×1200 sensor when the driver exposes it. `prefer_mjpg: true` is what usually unlocks the native UVC mode.

`roi_y_start` and `roi_y_end` must sit on the spectral stripe of that frame. The app draws both lines on the preview. A preview is downscaled for display only. Dark, blank, and measure always use every column of the negotiated frame.

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --group dev
```

Linux (V4L2) and Windows (DirectShow) are supported. Pick the spectrometer by name under **Camera** in the sidebar; **Refresh cameras** rescans after plugging it in. `camera.device_index` in the YAML is the camera selected at start: `N` of `/dev/videoN` on Linux, the DirectShow index on Windows. If that index is not connected, the app selects the camera whose name contains "Thunder", or else the first one.

`exposure` is in units of 100 µs. Windows drivers only accept powers of two in seconds, so there the value is rounded to the nearest one (1500 = 150 ms becomes 1/8 s = 125 ms). Do not mix dark, blank, and sample spectra from the two platforms.

No other program should hold the device while this app is open.

## Run

```bash
uv run spectro-thunder
uv run python scripts/run_thunder.py
```

The sidebar has **Synthetic demo** for the screen without a camera.

## Measure a colour against distilled water

Use **Absorption**. Leave exposure, gain, focus, and the ROI alone between the three captures.

1. **Capture dark** with the lamp blocked. That is the sensor offset.
2. **Capture blank** with distilled water in the same cuvette you will measure.
3. **Measure** the sample.

The stored number is

```
A = -log10((signal - dark) / (blank - dark))
```

and only where both dark-corrected terms are positive. The on-screen curve is that absorbance smoothed once with a Savitzky–Golay filter. The CSV keeps the unsmoothed counts.

**Absolute** stores dark-subtracted intensity. **Reflection** uses a white reference instead of the water blank: `R = (signal - dark) / (white - dark)`.

## Saved files

**Save CSV** writes `instrument = thunderoptics` and:

| Column | Contents |
| --- | --- |
| `signal` | averaged raw sample counts, before smoothing |
| `dark` | raw dark spectrum |
| `blank` | raw distilled-water spectrum |
| `background` | same counts as `dark` |
| `reference` | water blank in absorption mode, white reference in reflection mode |
| `absorbance` | the formula above, from the unsmoothed counts |
| `wavelength_nm` | nanometres from the cubic in the YAML |

`background` and `reference` are repeated so `science_analysis` can read the file without a second converter.

**Export calibration** writes `<stem>.yaml` (polynomial, ROI, mode, camera) and `<stem>.csv` (`pixel`, `wavelength_nm`, `dark`, `white`, `blank`).

## Layout

```
src/science_spectro/       camera control, absorbance, CSV writer
src/thunder_gui/           Streamlit screen
config/thunderoptics.yaml  device index, frame size, ROI, exposure, polynomial
scripts/run_thunder.py     same entry as spectro-thunder
```

## Tests

```bash
uv run pytest
```

The tests use synthetic frames. They do not open a camera.
