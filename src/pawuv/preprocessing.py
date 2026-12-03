"""From detector counts to clean absorbance spectra.

    A(λ) = log10[ I0(λ, t) / I(λ) ]

* **Reference.** I0 is the DI-water spectrum *interpolated in time* between the DI
  references that bracket the session, which removes the slow drift of the D2 lamp
  (≈ 8 % over one hour, i.e. up to 0.03 absorbance units).
* **Masking.** Pixels where any spectrum of the session reaches the detector ceiling,
  or where the reference is too dim, are set to NaN.
* **Baseline zero.** The median absorbance in an analyte-free window is subtracted.
* **Noise.** Single-pixel spikes are replaced by the running median, and the
  spectrum is smoothed with a NaN-aware Savitzky–Golay filter.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import savgol_filter

from .io import Session
from .wavelength import window

DETECTOR_SATURATION_COUNTS = 3.25e7


# --------------------------------------------------------------------------- absorbance
def saturation_mask(session: Session, level: float = DETECTOR_SATURATION_COUNTS) -> np.ndarray:
    """Pixels that reach ``level`` in any frame of any file of the session."""
    mask = np.zeros(session.n_pixels, bool)
    for fmax in session.frame_max.values():
        mask |= fmax >= level
    return mask


def absorbance_function(session: Session, axis_nm: np.ndarray, *, min_reference_counts: float,
                        baseline_window_nm: tuple[float, float],
                        saturation: float = DETECTOR_SATURATION_COUNTS) -> Callable[[str], np.ndarray]:
    """Return ``absorbance(file) -> A(λ)`` for the spectra of one session.

    The reference is interpolated per pixel to the acquisition time of the sample.
    Masked pixels are NaN; the median of A inside ``baseline_window_nm`` is subtracted.
    """
    refs = session.references
    ref_t = refs.t_min.to_numpy()
    ref_stack = np.column_stack([session.counts[f] for f in refs.file])
    sat = saturation_mask(session, saturation)
    base = window(axis_nm, *baseline_window_nm)
    t_of = dict(zip(session.catalog.file, session.catalog.t_min))

    def reference_at(t_min: float) -> np.ndarray:
        if ref_stack.shape[1] == 1:
            return ref_stack[:, 0]
        return np.array([np.interp(t_min, ref_t, row) for row in ref_stack])

    def absorbance(file: str) -> np.ndarray:
        intensity = session.counts[file]
        i0 = reference_at(float(t_of[file]))
        bad = sat | (i0 < min_reference_counts) | (intensity <= 0)
        a = np.full(len(intensity), np.nan)
        with np.errstate(all="ignore"):
            a[~bad] = np.log10(i0[~bad] / intensity[~bad])
        w = base & np.isfinite(a)
        if w.sum() > 10:
            a -= np.nanmedian(a[w])
        return a

    return absorbance


def lamp_drift(session: Session, axis_nm: np.ndarray,
               wavelengths_nm=(240, 260, 280, 302, 354, 400, 450, 486)) -> list[dict]:
    """Relative change of the DI reference between the first and last reference of a session."""
    refs = session.references
    first, last = session.counts[refs.file.iloc[0]], session.counts[refs.file.iloc[-1]]
    rows = []
    for lam in wavelengths_nm:
        i = int(np.argmin(np.abs(axis_nm - lam)))
        rows.append(dict(session=session.name, wavelength_nm=lam, ref_first=first[i], ref_last=last[i],
                         drift_pct=100 * (last[i] / first[i] - 1)))
    return rows


# --------------------------------------------------------------------------- smoothing
def savgol_nan(a: np.ndarray, window_length: int = 51, polyorder: int = 2, *,
               nan_policy: str = "interpolate") -> np.ndarray:
    """Savitzky–Golay smoothing that keeps the NaN mask of ``a``.

    nan_policy
        ``"interpolate"`` – bridge NaN gaps linearly, filter, restore the NaNs (default);
        ``"interior"``    – as above but only between the first and last finite pixel,
        which is how the single-salt calibration spectra were displayed.
    """
    a = np.asarray(a, dtype=float)
    nan = ~np.isfinite(a)
    if nan.all():
        return a.copy()
    idx = np.arange(len(a))
    if nan_policy == "interpolate":
        filled = np.interp(idx, idx[~nan], a[~nan])
        out = savgol_filter(filled, window_length, polyorder, mode="interp")
        out[nan] = np.nan
        return out
    if nan_policy == "interior":
        out = a.copy()
        i0, i1 = np.flatnonzero(~nan)[[0, -1]]
        seg = a[i0:i1 + 1].copy()
        good = np.isfinite(seg)
        if good.sum() <= window_length:
            return out
        if not good.all():
            j = np.arange(len(seg))
            seg[~good] = np.interp(j[~good], j[good], seg[good])
        out[i0:i1 + 1] = savgol_filter(seg, window_length, polyorder)
        out[i0 + np.flatnonzero(~good)] = np.nan
        return out
    raise ValueError(f"unknown nan_policy {nan_policy!r}")


def despike(axis_nm: np.ndarray, a: np.ndarray, *, window_length: int = 7, k: float = 6.0,
            band_nm: tuple[float, float] = (265.0, 425.0)) -> tuple[np.ndarray, int]:
    """Replace isolated single-pixel spikes inside ``band_nm`` by the running median.

    A pixel is a spike when it deviates from the running median by more than ``k``
    times the local noise (1.2533 × local mean absolute deviation).
    Returns ``(cleaned, number_of_replaced_pixels)``.
    """
    out = a.copy()
    ok = np.isfinite(a)
    filled = np.interp(np.arange(len(a)), np.flatnonzero(ok), a[ok])
    med = median_filter(filled, size=window_length, mode="nearest")
    r = filled - med
    sd_local = 1.2533 * uniform_filter1d(np.abs(r), size=41, mode="nearest")
    spikes = ok & window(axis_nm, *band_nm) & (np.abs(r) > k * np.maximum(sd_local, 1e-5))
    out[spikes] = med[spikes]
    return out, int(spikes.sum())


# --------------------------------------------------------------------------- common grid
def to_grid(axis_nm: np.ndarray, a: np.ndarray, grid_nm: np.ndarray) -> np.ndarray:
    """Linear interpolation onto ``grid_nm``; grid points next to a NaN pixel become NaN."""
    ok = np.isfinite(a)
    out = np.interp(grid_nm, axis_nm[ok], a[ok], left=np.nan, right=np.nan)
    out[np.interp(grid_nm, axis_nm, (~ok).astype(float)) > 0] = np.nan
    return out


def make_grid(start_nm: float, stop_nm: float, step_nm: float) -> np.ndarray:
    """Inclusive, evenly spaced wavelength grid (275–415 nm, 0.5 nm → 281 points)."""
    return np.arange(start_nm, stop_nm + 1e-9, step_nm)
