"""Calibration with single-salt dilution series.

Each salt (NaNO3, NaNO2) was serially diluted from a 500 mM stock:
3.0 mL stock + 3.0 mL water gives the first standard (250 mM); every following
standard replaces 1.0 mL of solution by 1.0 mL of water, so

    c_n = c_1 · r^(n−1),   c_1 = 250 mM,   r = 5/6.                       (Eq. 1)

Only standards whose peak absorbance lies inside the linear range
(0.02 < A < 1.50; above 1.50 stray light makes the response non-linear) are used for

* the Beer–Lambert calibration at the band maximum, A = ε l c + a0  (Fig. 5),
* the per-pixel regression that gives the full spectrum ε(λ)          (Eq. A.4, Fig. 7).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .io import Session
from .preprocessing import savgol_nan
from .wavelength import window


# --------------------------------------------------------------------------- concentrations
def geometric_dilution(c1_mM: float, ratio: float, steps) -> np.ndarray:
    """c_n = c1 · r^(n−1) for standard numbers ``steps`` (1-based)."""
    return c1_mM * ratio ** (np.asarray(steps, dtype=float) - 1)


def serial_dilution_parameters(stock_mM: float, v_stock_mL: float, v_water_mL: float,
                               v_exchange_mL: float) -> tuple[float, float]:
    """(c1, r) of the 'mix, then remove and replace a fixed volume' protocol."""
    v0 = v_stock_mL + v_water_mL
    return stock_mM * v_stock_mL / v0, (v0 - v_exchange_mL) / v0


# --------------------------------------------------------------------------- regression helpers
def linear_fit(x, y) -> dict:
    """Ordinary least squares y = slope·x + intercept, with R²."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    r2 = 1 - float((resid ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
    return dict(slope=float(slope), intercept=float(intercept), r2=float(r2), n=int(len(x)),
                rmse=float(np.sqrt((resid ** 2).mean())))


def per_pixel_slope(a_matrix: np.ndarray, conc_M: np.ndarray, min_points: int = 3) -> np.ndarray:
    """Slope of absorbance against concentration at every pixel (NaN-aware).

    ``a_matrix`` has shape (n_pixels, n_standards).
    """
    out = np.full(a_matrix.shape[0], np.nan)
    for j, row in enumerate(a_matrix):
        g = np.isfinite(row)
        if g.sum() >= min_points:
            out[j] = np.polyfit(conc_M[g], row[g], 1)[0]
    return out


# --------------------------------------------------------------------------- single-salt series
@dataclass
class DilutionSeries:
    """Absorbance spectra of one single-salt dilution series."""

    species: str                       # "NO3" or "NO2"
    session: str
    axis_nm: np.ndarray
    steps: np.ndarray                  # standard numbers, 1-based
    conc_mM: np.ndarray                # nominal concentration, Eq. (1)
    absorbance: np.ndarray             # (n_pixels, n_standards), unsmoothed
    absorbance_smooth: dict = field(default_factory=dict)   # name -> (n_pixels, n_standards)

    @property
    def conc_M(self) -> np.ndarray:
        return self.conc_mM / 1e3


def load_dilution_series(session: Session, axis_nm: np.ndarray, absorbance: Callable[[str], np.ndarray],
                         *, species: str, c1_mM: float, ratio: float) -> DilutionSeries:
    """Absorbance of all standards of a single-salt session, ordered by standard number."""
    ser = session.series
    steps = ser.step.astype(int).to_numpy()
    a = np.column_stack([absorbance(f) for f in ser.file])
    return DilutionSeries(species=species, session=session.name, axis_nm=axis_nm, steps=steps,
                          conc_mM=geometric_dilution(c1_mM, ratio, steps), absorbance=a)


def smoothed(series: DilutionSeries, window_length: int, polyorder: int, nan_policy: str) -> np.ndarray:
    """Savitzky–Golay smoothed copy of the series (cached by its parameters)."""
    key = (window_length, polyorder, nan_policy)
    if key not in series.absorbance_smooth:
        series.absorbance_smooth[key] = np.column_stack(
            [savgol_nan(col, window_length, polyorder, nan_policy=nan_policy) for col in series.absorbance.T])
    return series.absorbance_smooth[key]


@dataclass
class PeakCalibration:
    """Beer–Lambert calibration at the band maximum (Fig. 5, Table A.1)."""

    species: str
    wavelength_nm: float               # pixel where the fit is made (band maximum)
    nominal_peak_nm: float             # literature band position used to select standards
    steps: np.ndarray
    conc_mM: np.ndarray
    a_peak: np.ndarray                 # absorbance of every standard at wavelength_nm
    used: np.ndarray                   # inside the linear range
    fit: dict                          # slope (= ε·l), intercept, r2, n
    path_length_cm: float

    @property
    def epsilon(self) -> float:
        """Molar absorptivity ε (M⁻¹ cm⁻¹)."""
        return self.fit["slope"] / self.path_length_cm


def peak_calibration(series: DilutionSeries, *, nominal_peak_nm: float, band_nm: tuple[float, float],
                     a_min: float, a_max: float, path_length_cm: float = 1.0,
                     smoothing: tuple[int, int, str] = (51, 3, "interior")) -> PeakCalibration:
    """Beer–Lambert fit A = ε·l·c + a0 at the band maximum.

    1. A standard is *in range* when its smoothed absorbance at the nominal band
       position lies inside (a_min, a_max).
    2. The band maximum is the peak of the mean peak-normalised spectrum of the
       in-range standards inside ``band_nm``.
    3. A is regressed against the nominal concentration at that pixel for the
       in-range standards.
    """
    x = series.axis_nm
    i_nom = int(np.argmin(np.abs(x - nominal_peak_nm)))
    a_sm = smoothed(series, *smoothing)
    peak_sm = a_sm[i_nom]
    in_window = np.isfinite(peak_sm) & (peak_sm > a_min) & (peak_sm < a_max)

    band = window(x, *band_nm)
    profiles = []
    for j in np.flatnonzero(in_window):
        a = series.absorbance[:, j]
        pk = np.nanmax(a[band])
        if np.isfinite(pk) and pk > 0:
            profiles.append(a / pk)
    if profiles:
        with warnings.catch_warnings():          # pixels masked in every standard
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_profile = np.nanmean(np.column_stack(profiles), axis=1)
        i_max = int(np.flatnonzero(band)[np.nanargmax(mean_profile[band])])
    else:
        i_max = i_nom

    y = series.absorbance[i_max]
    used = np.isfinite(y) & (y > a_min) & (y < a_max)
    fit = linear_fit(series.conc_M[used], y[used])
    return PeakCalibration(species=series.species, wavelength_nm=float(x[i_max]), nominal_peak_nm=nominal_peak_nm,
                           steps=series.steps, conc_mM=series.conc_mM, a_peak=y, used=used, fit=fit,
                           path_length_cm=path_length_cm)


def conductivity_check(cal: PeakCalibration, conductivity_uS_cm: dict[int, float]) -> tuple[pd.DataFrame, dict]:
    """Absorbance at the band maximum against the conductivity σ of the same standards.

    Since A = ε l c and σ = Λ c, the two must be proportional whatever the actual
    concentration is (Fig. 6). Returns the paired data and the linear fit A = k·σ + a0.
    """
    a_of = dict(zip(cal.steps.astype(int), cal.a_peak))
    rows = [dict(standard=int(s), conc_mM=float(cal.conc_mM[list(cal.steps).index(s)]),
                 conductivity_uS_cm=float(k), absorbance=float(a_of[int(s)]))
            for s, k in sorted(conductivity_uS_cm.items()) if int(s) in a_of]
    df = pd.DataFrame(rows)
    return df, linear_fit(df.conductivity_uS_cm, df.absorbance)


# --------------------------------------------------------------------------- ε(λ) spectra
@dataclass
class AbsorptivitySpectrum:
    """Molar-absorptivity spectrum ε(λ) of one anion from per-pixel regression (Eq. A.4)."""

    species: str
    axis_nm: np.ndarray
    epsilon: np.ndarray                # M⁻¹ cm⁻¹, as measured
    peak_nm: float                     # band position used for scaling
    epsilon_peak: float                # ε at peak_nm, as measured
    standards_used: np.ndarray         # standard numbers entering the regression
    literature_peak: float | None = None

    @property
    def scale_to_literature(self) -> float:
        return 1.0 if self.literature_peak is None else self.literature_peak / self.epsilon_peak

    def scaled(self) -> np.ndarray:
        """ε(λ) rescaled by one common factor so that its peak equals the literature value."""
        return self.epsilon * self.scale_to_literature

    def on_axis(self, axis_nm: np.ndarray, *, scaled: bool = True, extrapolate: bool = True) -> np.ndarray:
        """ε interpolated onto another session's wavelength axis."""
        e = self.scaled() if scaled else self.epsilon
        if extrapolate:
            return np.interp(axis_nm, self.axis_nm, e)
        return np.interp(axis_nm, self.axis_nm, e, left=np.nan, right=np.nan)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"wavelength_nm": self.axis_nm, f"epsilon_{self.species}_measured": self.epsilon,
                             f"epsilon_{self.species}_scaled": self.scaled()})


def absorptivity_spectrum(series: DilutionSeries, *, peak_nm: float, a_min: float, a_max: float,
                          path_length_cm: float = 1.0, smoothing: tuple[int, int, str] = (51, 2, "interpolate"),
                          literature_peak: float | None = None) -> AbsorptivitySpectrum:
    """ε(λ) = slope of A(λ) against c over the in-range standards, at every pixel."""
    a_sm = smoothed(series, *smoothing)
    i_pk = int(np.argmin(np.abs(series.axis_nm - peak_nm)))
    used = np.isfinite(a_sm[i_pk]) & (a_sm[i_pk] > a_min) & (a_sm[i_pk] < a_max)
    eps = per_pixel_slope(a_sm[:, used], series.conc_M[used]) / path_length_cm
    return AbsorptivitySpectrum(species=series.species, axis_nm=series.axis_nm, epsilon=eps, peak_nm=peak_nm,
                                epsilon_peak=float(eps[i_pk]), standards_used=series.steps[used],
                                literature_peak=literature_peak)


# --------------------------------------------------------------------------- Table A.1
def standards_table(cals: dict[str, PeakCalibration], band_absorbance: dict[str, np.ndarray] | None = None
                    ) -> pd.DataFrame:
    """Table A.1: nominal concentration, band absorbance and use of every standard.

    ``band_absorbance[species]`` is the absorbance reported for each standard (default: the
    unsmoothed value at the fit pixel); ``used`` marks the standards inside the linear range.
    """
    n = int(max(c.steps.max() for c in cals.values()))
    rows = []
    for s in range(1, n + 1):
        row = dict(standard=s, c_nominal_mM=np.nan)
        for sp, cal in cals.items():
            k = np.flatnonzero(cal.steps == s)
            a = band_absorbance[sp] if band_absorbance else cal.a_peak
            if len(k):
                row["c_nominal_mM"] = float(cal.conc_mM[k[0]])
                row[f"A_{sp}"], row[f"used_{sp}"] = float(a[k[0]]), bool(cal.used[k[0]])
            else:
                row[f"A_{sp}"], row[f"used_{sp}"] = np.nan, False
        rows.append(row)
    return pd.DataFrame(rows)
