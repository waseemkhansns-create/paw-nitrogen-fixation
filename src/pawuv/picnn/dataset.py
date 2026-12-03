"""Measured spectra of all sessions on one common wavelength grid.

Every spectrum is processed as for CLS — D2-anchored axis, absorbance against a
time-interpolated DI reference, removal of single-pixel spikes, Savitzky–Golay
smoothing (51 pixels, 2nd order) — and interpolated onto 275–415 nm in 0.5 nm steps
(281 points).

Splits
------
* single-salt standards inside the linear range (0.02 < A_peak < 1.50): every third
  one (by standard number) → ``val``, the others → ``train``; outside → ``excluded``
* the 1:1 mixture series → ``test`` (never used for training or tuning)
* PAW samples → ``application``
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..calibration import geometric_dilution
from ..io import load_session
from ..preprocessing import absorbance_function, despike, make_grid, savgol_nan, to_grid
from ..wavelength import session_axis

SPECIES = ("NO2", "NO3")                       # fixed output order everywhere
PURE_SESSION = {"NO2": "NO2_pure", "NO3": "NO3_pure"}


@dataclass
class GridDataset:
    grid_nm: np.ndarray                         # (n_grid,)
    lam_tilde: np.ndarray                       # wavelength rescaled to [-1, 1]
    spectra: np.ndarray                         # (n_spectra, n_grid), NaN = masked
    meta: pd.DataFrame                          # session, step, file, c_NO2_mM, c_NO3_mM, A302, A354, split
    peak_index: dict[str, int]
    a_floor: float
    a_ceiling: float

    def valid_mask(self, a: np.ndarray) -> np.ndarray:
        """Pixels used by every method: finite and inside a_floor < A < a_ceiling."""
        return np.isfinite(a) & (a < self.a_ceiling) & (a > self.a_floor)

    def rows(self, split: str) -> np.ndarray:
        return self.meta.index[self.meta.split == split].to_numpy()


def build_grid_dataset(sessions: dict[str, dict], calibration_axis_nm: np.ndarray, cfg: dict) -> GridDataset:
    """Load the four sessions (``NO3_pure``, ``NO2_pure``, ``mixture``, ``PAW``) onto the grid.

    ``sessions[key]`` = dict(folder, series_pattern, min_reference_counts, baseline_window_nm).
    ``cfg`` keys: grid_nm (start, stop, step), smoothing (window, order), a_floor, a_ceiling,
    a_linear (min, max), validation_every, pure_c1_mM, pure_ratio, mixture_c1_mM, mixture_ratio,
    peak_nm {NO2, NO3}.
    """
    grid = make_grid(*cfg["grid_nm"])
    rows, spectra = [], []
    for key, s in sessions.items():
        session = load_session(s["folder"], s["series_pattern"])
        axis, offset = session_axis(session, calibration_axis_nm)
        absf = absorbance_function(session, axis, min_reference_counts=s["min_reference_counts"],
                                   baseline_window_nm=tuple(s["baseline_window_nm"]))
        for _, r in session.series.iterrows():
            n = int(r.step)
            if key == "NO3_pure":
                c_no2, c_no3 = 0.0, float(geometric_dilution(cfg["pure_c1_mM"], cfg["pure_ratio"], [n])[0])
            elif key == "NO2_pure":
                c_no2, c_no3 = float(geometric_dilution(cfg["pure_c1_mM"], cfg["pure_ratio"], [n])[0]), 0.0
            elif key == "mixture":
                c_no2 = c_no3 = float(geometric_dilution(cfg["mixture_c1_mM"], cfg["mixture_ratio"], [n])[0])
            else:
                c_no2 = c_no3 = np.nan
            a, n_spikes = despike(axis, absf(r.file))
            a = savgol_nan(a, *cfg["smoothing"])
            rows.append(dict(session=key, session_folder=session.name, step=n, file=r.file, t_min=r.t_min,
                             c_NO2_mM=c_no2, c_NO3_mM=c_no3, n_spikes=n_spikes, d2_offset_nm=offset))
            spectra.append(to_grid(axis, a, grid))

    meta = pd.DataFrame(rows)
    a_grid = np.vstack(spectra)
    peak_index = {sp: int(np.argmin(np.abs(grid - cfg["peak_nm"][sp]))) for sp in SPECIES}
    meta["A354"] = a_grid[:, peak_index["NO2"]]
    meta["A302"] = a_grid[:, peak_index["NO3"]]

    lo, hi = cfg["a_linear"]

    def split_of(r):
        if r.session in ("NO3_pure", "NO2_pure"):
            a = r.A302 if r.session == "NO3_pure" else r.A354
            return "in_range" if lo < a < hi else "excluded"
        return "test" if r.session == "mixture" else "application"

    meta["split"] = meta.apply(split_of, axis=1)
    for sess in ("NO3_pure", "NO2_pure"):
        idx = meta.index[(meta.session == sess) & (meta.split == "in_range")]
        for k, i in enumerate(idx):
            meta.loc[i, "split"] = "val" if k % cfg["validation_every"] == 1 else "train"

    lam_tilde = (grid - grid.mean()) / (np.ptp(grid) / 2)
    return GridDataset(grid_nm=grid, lam_tilde=lam_tilde, spectra=a_grid, meta=meta, peak_index=peak_index,
                       a_floor=cfg["a_floor"], a_ceiling=cfg["a_ceiling"])


def load_application_spectra(folder, series_pattern: str, labels: list[tuple[str, str]], *,
                             calibration_axis_nm: np.ndarray, grid_nm: np.ndarray, min_reference_counts: float,
                             baseline_window_nm, smoothing=(51, 2)) -> tuple[pd.DataFrame, np.ndarray]:
    """PAW spectra of one session on the grid, ordered and named by ``labels``
    (list of (case-insensitive file-name fragment, display label))."""
    session = load_session(folder, series_pattern)
    axis, offset = session_axis(session, calibration_axis_nm)
    absf = absorbance_function(session, axis, min_reference_counts=min_reference_counts,
                               baseline_window_nm=tuple(baseline_window_nm))
    ser = session.series.copy()

    def label_of(f):
        for frag, lab in labels:
            if frag.lower() in f.lower():
                return lab
        raise KeyError(f"no label matches {f}")

    ser["sample"] = [label_of(f) for f in ser.file]
    order = {lab: i for i, (_, lab) in enumerate(labels)}
    ser = ser.assign(_o=ser["sample"].map(order)).sort_values("_o").drop(columns="_o").reset_index(drop=True)
    a = np.vstack([to_grid(axis, savgol_nan(despike(axis, absf(f))[0], *smoothing), grid_nm) for f in ser.file])
    ser["d2_offset_nm"] = offset
    return ser, a
