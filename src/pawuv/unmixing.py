"""Classical least-squares (CLS) spectral unmixing (Appendix A).

The absorbance over the fit window Ω is modelled as

    A(λ) = l [ε_NO2(λ) c_NO2 + ε_NO3(λ) c_NO3] + B(λ),                     (A.3)

with a slowly varying background B. In matrix form a = Dθ + e, and the
least-squares solution is θ̂ = (DᵀD)⁻¹ Dᵀa (Eq. A.8); the standard errors follow
from s²(DᵀD)⁻¹ with s² the residual variance.

Background models
-----------------
``"offset"``  B = b0 — the 1:1 mixture, which contains nothing but the two anions.
``"linear"``  B = b0 + b1·λ̃ with λ̃ the wavelength rescaled to [−1, 1] over the
              fitted pixels — PAW, where the tails of other absorbers enter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from .wavelength import window


@dataclass
class ClsResult:
    """Outcome of one CLS fit. Concentrations in mol/L."""

    conc_M: dict[str, float]
    se_M: dict[str, float]
    background: np.ndarray            # fitted background coefficients
    r2: float
    n_pixels: int
    fit_axis_nm: np.ndarray           # wavelengths of the fitted pixels
    fitted: np.ndarray                # model absorbance at those pixels
    measured: np.ndarray              # measured absorbance at those pixels

    def mM(self, species: str) -> float:
        return 1e3 * self.conc_M[species]

    @property
    def residual(self) -> np.ndarray:
        return self.measured - self.fitted


def solve_least_squares(design: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """θ̂, its covariance s²(DᵀD)⁻¹ and R² of an ordinary least-squares problem."""
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    ss_res, ss_tot = float(resid @ resid), float(((y - y.mean()) ** 2).sum())
    dof = max(len(y) - design.shape[1], 1)
    cov = np.linalg.pinv(design.T @ design) * (ss_res / dof)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return coef, cov, r2


def cls_unmix(axis_nm: np.ndarray, absorbance: np.ndarray, basis: dict[str, np.ndarray], *,
              window_nm: tuple[float, float], a_floor: float = -0.05, a_ceiling: float = 1.50,
              path_length_cm: float = 1.0, background: str = "linear", nonnegative: bool = False,
              min_pixels: int = 20) -> ClsResult | None:
    """Fit Eq. (A.3) to one spectrum.

    Parameters
    ----------
    basis : molar absorptivity ε(λ) of every species, on ``axis_nm`` (M⁻¹ cm⁻¹)
    window_nm : fit window Ω (280–410 nm for the mixture, 275–415 nm for PAW)
    a_floor, a_ceiling : pixels outside this absorbance range are not fitted
        (noise floor / stray-light limit)
    background : ``"offset"``, ``"linear"`` or ``"none"``
    nonnegative : constrain the concentrations to be ≥ 0 (non-negative least squares;
        the background offset stays free). Used for the dilution-series mixture.
    """
    names = list(basis)
    m = window(axis_nm, *window_nm) & np.isfinite(absorbance) & (absorbance < a_ceiling) & (absorbance > a_floor)
    for e in basis.values():
        m &= np.isfinite(e)
    if m.sum() < min_pixels:
        return None

    cols = [basis[k][m] * path_length_cm for k in names]
    n_species = len(cols)
    y = absorbance[m]

    if nonnegative:
        if background != "offset":
            raise ValueError("the non-negative fit is implemented with a constant offset only")
        design = np.column_stack(cols + [np.ones(m.sum()), -np.ones(m.sum())])
        coef, _ = nnls(design, y)
        fitted = design @ coef
        ss_res, ss_tot = float(((y - fitted) ** 2).sum()), float(((y - y.mean()) ** 2).sum())
        conc = dict(zip(names, coef[:n_species]))
        return ClsResult(conc_M=conc, se_M={k: np.nan for k in names},
                         background=np.array([coef[n_species] - coef[n_species + 1]]),
                         r2=1 - ss_res / ss_tot if ss_tot > 0 else np.nan, n_pixels=int(m.sum()),
                         fit_axis_nm=axis_nm[m], fitted=fitted, measured=y)

    if background == "offset":
        cols.append(np.ones(m.sum()))
    elif background == "linear":
        x = axis_nm[m]
        lam_tilde = (x - x.mean()) / (np.ptp(x) / 2)
        cols += [np.ones(m.sum()), lam_tilde]
    elif background != "none":
        raise ValueError(f"unknown background model {background!r}")
    design = np.column_stack(cols)
    coef, cov, r2 = solve_least_squares(design, y)
    return ClsResult(conc_M=dict(zip(names, coef[:n_species])),
                     se_M={k: float(np.sqrt(cov[i, i])) for i, k in enumerate(names)},
                     background=coef[n_species:], r2=r2, n_pixels=int(m.sum()),
                     fit_axis_nm=axis_nm[m], fitted=design @ coef, measured=y)


def recovery_summary(expected, recovered) -> dict:
    """Mean ± SD and range of the recovery 100·recovered/expected (%)."""
    rec = 100 * np.asarray(recovered, float) / np.asarray(expected, float)
    return dict(mean_pct=float(np.mean(rec)), sd_pct=float(np.std(rec, ddof=1)),
                min_pct=float(np.min(rec)), max_pct=float(np.max(rec)), median_pct=float(np.median(rec)))
