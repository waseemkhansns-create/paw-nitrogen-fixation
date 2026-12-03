"""Wavelength axis of the spectrograph (Horiba iHR320, 150 g/mm grating, Andor iStar ICCD).

The pixel → wavelength relation comes from a halogen-lamp export of Andor Solis
with a calibrated x axis. Day-to-day shifts of the grating are removed by
anchoring every session on the deuterium Balmer-β line of the D2 lamp itself
(485.999 nm), which is visible in every DI reference spectrum. Neither n→π* band
is used to build the axis, so their fitted positions are an independent check.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .io import Session, read_asc

D2_BALMER_BETA_NM = 485.999


def read_calibration_axis(path: str | Path) -> np.ndarray:
    """Wavelength of every pixel (nm) from the halogen-lamp calibration export."""
    axis, _, _ = read_asc(path)
    return axis


def d2_line_offset(profile: np.ndarray, axis_nm: np.ndarray, *, line_nm: float = D2_BALMER_BETA_NM,
                   pixel_window: tuple[int, int] = (1540, 1660), n_edge: int = 6) -> float:
    """Shift (nm) that puts the D2 Balmer-β centroid of ``profile`` on ``line_nm``.

    The centroid is the intensity-weighted mean pixel of the line above a straight
    baseline drawn through ``n_edge`` pixels at each edge of ``pixel_window``.
    """
    lo, hi = pixel_window
    edges = np.r_[np.arange(lo, lo + n_edge), np.arange(hi - n_edge, hi)]
    xw = np.arange(lo, hi)
    excess = np.clip(profile[lo:hi] - np.polyval(np.polyfit(edges, profile[edges], 1), xw), 0, None)
    p_bar = float((xw * excess).sum() / excess.sum())
    return line_nm - float(np.interp(p_bar, np.arange(len(axis_nm)), axis_nm))


def session_axis(session: Session, calibration_axis_nm: np.ndarray, *, line_nm: float = D2_BALMER_BETA_NM,
                 pixel_window: tuple[int, int] = (1540, 1660), use_frame_mean: bool = True
                 ) -> tuple[np.ndarray, float]:
    """D2-anchored wavelength axis of one session, from its first DI reference.

    Returns ``(axis_nm, offset_nm)``.
    """
    ref0 = session.references.iloc[0].file
    profile = session.frame_mean[ref0] if use_frame_mean else session.counts[ref0]
    offset = d2_line_offset(profile, calibration_axis_nm, line_nm=line_nm, pixel_window=pixel_window)
    return calibration_axis_nm + offset, offset


def window(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Boolean mask ``lo <= x <= hi``."""
    return (x >= lo) & (x <= hi)
