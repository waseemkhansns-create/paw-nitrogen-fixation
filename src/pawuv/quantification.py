"""Quantification of nitrate and nitrite in PAW samples, detection limits and reproducibility.

For every PAW spectrum three read-outs are made:

* **CLS** (the reported value): Eq. (A.3) over 275–415 nm with a linear background,
  using the literature-scaled ε(λ) spectra;
* **band height**: peak absorbance above a straight local baseline, divided by ε;
* **raw peak**: peak absorbance divided by ε (upper bound, includes any background).

Noise-based detection limits (main text, Section 3.5) come from the point-to-point
noise in an analyte-free window and the spread of the baseline level between the
spectra of one session:

    σ_eff = sqrt( (σ_pixel / √N_peak)² + σ_baseline² ),   LOD = 3 σ_eff / (ε l).

Reproducibility compares two sessions that measured the same bottles: the pooled
within-session repeatability s_r comes from replicate spectra, and two
measurements differ significantly when |Δc| > 2.8 s_r (critical difference,
t₀.₉₇₅·√2 for large degrees of freedom).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .calibration import AbsorptivitySpectrum
from .io import Session
from .preprocessing import absorbance_function, savgol_nan
from .unmixing import cls_unmix
from .wavelength import window

MOLAR_MASS_G_MOL = {"NO3": 62.004, "NO2": 46.005}


@dataclass
class AnalyteBand:
    """Band read-out settings of one anion."""

    species: str
    peak_nm: float
    peak_window_nm: tuple[float, float]
    background_windows_nm: tuple[tuple[float, float], tuple[float, float]]
    epsilon_literature: float


def band_readout(axis_nm: np.ndarray, a: np.ndarray, band: AnalyteBand) -> dict:
    """Peak absorbance, band height above a local straight baseline, and band maximum."""
    pk = window(axis_nm, *band.peak_window_nm) & np.isfinite(a)
    a_peak = float(np.nanmean(a[pk]))
    (l1, l2), (r1, r2) = band.background_windows_nm
    bg = (window(axis_nm, l1, l2) | window(axis_nm, r1, r2)) & np.isfinite(a)
    p = np.polyfit(axis_nm[bg], a[bg], 1)
    a_height = a_peak - float(np.polyval(p, band.peak_nm))
    scan = window(axis_nm, band.peak_nm - 22, band.peak_nm + 22) & np.isfinite(a)
    k = np.polyfit(axis_nm[scan], a[scan] - np.polyval(p, axis_nm[scan]), 2)
    lam_max = -k[1] / (2 * k[0]) if k[0] < 0 else np.nan
    return dict(A_peak=a_peak, A_band_height=a_height, lambda_max_nm=float(lam_max))


@dataclass
class RunAnalysis:
    """Everything derived from one PAW measurement session."""

    label: str
    session: Session
    axis_nm: np.ndarray
    absorbance: dict[str, np.ndarray]     # smoothed absorbance per file
    cls: dict[str, object]                # ClsResult per file
    lod: pd.DataFrame                     # one row per species
    tidy: pd.DataFrame                    # one row per spectrum × species
    sigma_pixel: float
    sigma_baseline: float


def analyze_run(label: str, session: Session, axis_nm: np.ndarray, epsilon: dict[str, AbsorptivitySpectrum],
                bands: dict[str, AnalyteBand], cfg: dict) -> RunAnalysis:
    """Detection, quantification and noise-based LOD for all PAW spectra of one session.

    ``cfg`` keys: min_reference_counts, baseline_window_nm, noise_window_nm, blank_window_nm,
    fit_window_nm, a_floor, a_ceiling, detect_sigma, path_length_cm, smoothing (window, order),
    max_band_shift_nm.
    """
    absf = absorbance_function(session, axis_nm, min_reference_counts=cfg["min_reference_counts"],
                               baseline_window_nm=tuple(cfg["baseline_window_nm"]))
    w, o = cfg["smoothing"]
    series = session.series
    spectra = {f: savgol_nan(absf(f), w, o) for f in series.file}
    basis = {sp: epsilon[sp].on_axis(axis_nm, scaled=True, extrapolate=False) for sp in ("NO2", "NO3")}

    # ---- noise floor: point-to-point scatter and baseline reproducibility ----------
    sd_pix, blanks = [], []
    for f in series.file:
        a = spectra[f]
        m = window(axis_nm, *cfg["noise_window_nm"]) & np.isfinite(a)
        sd_pix.append(float(np.nanstd(np.diff(a[m])) / np.sqrt(2)))
        blanks.append(float(np.nanmean(a[window(axis_nm, *cfg["blank_window_nm"]) & np.isfinite(a)])))
    sigma_pixel = float(np.median(sd_pix))
    sigma_baseline = float(np.std(blanks, ddof=1)) if len(blanks) > 1 else sigma_pixel

    # ---- detection limits -----------------------------------------------------------
    a0 = spectra[series.file.iloc[0]]
    lod_rows = []
    for sp, band in bands.items():
        n_pk = int((window(axis_nm, *band.peak_window_nm) & np.isfinite(a0)).sum())
        s_eff = float(np.hypot(sigma_pixel / np.sqrt(max(n_pk, 1)), sigma_baseline))
        lod_a = cfg["detect_sigma"] * s_eff
        lod_mM = 1e3 * lod_a / (band.epsilon_literature * cfg["path_length_cm"])
        lod_rows.append(dict(run=label, species=sp, sigma_pixel=sigma_pixel, sigma_baseline=sigma_baseline,
                             pixels_in_peak=n_pk, LOD_A=lod_a, LOD_mM=lod_mM,
                             LOD_mg_L=lod_mM * MOLAR_MASS_G_MOL[sp]))
    lod = pd.DataFrame(lod_rows)

    # ---- read-outs --------------------------------------------------------------------
    rows, fits = [], {}
    for _, r in series.iterrows():
        a = spectra[r.file]
        fit = cls_unmix(axis_nm, a, basis, window_nm=tuple(cfg["fit_window_nm"]), a_floor=cfg["a_floor"],
                        a_ceiling=cfg["a_ceiling"], path_length_cm=cfg["path_length_cm"], background="linear")
        fits[r.file] = fit
        for sp, band in bands.items():
            lod_a = float(lod.loc[lod.species == sp, "LOD_A"].iloc[0])
            br = band_readout(axis_nm, a, band)
            position_ok = bool(np.isfinite(br["lambda_max_nm"])
                               and abs(br["lambda_max_nm"] - band.peak_nm) <= cfg["max_band_shift_nm"])
            eps_l = band.epsilon_literature * cfg["path_length_cm"]
            rows.append(dict(
                run=label, file=r.file, sample=f"PAW {int(r.step):02d}", step=int(r.step),
                rep_order=int(r.rep_order), n_reps=int(r.n_reps), rep_tag=r.rep_tag,
                t_min=round(float(r.t_min), 1), species=sp, **br,
                detected=bool(br["A_band_height"] >= lod_a and position_ok),
                c_height_mM=1e3 * br["A_band_height"] / eps_l, c_peak_mM=1e3 * br["A_peak"] / eps_l,
                c_cls_mM=fit.mM(sp) if fit else np.nan, cls_se_mM=1e3 * fit.se_M[sp] if fit else np.nan,
                cls_r2=fit.r2 if fit else np.nan,
                LOD_mM=float(lod.loc[lod.species == sp, "LOD_mM"].iloc[0]), LOD_A=lod_a))
    return RunAnalysis(label=label, session=session, axis_nm=axis_nm, absorbance=spectra, cls=fits, lod=lod,
                       tidy=pd.DataFrame(rows), sigma_pixel=sigma_pixel, sigma_baseline=sigma_baseline)


READOUTS = ("A_band_height", "A_peak", "c_height_mM", "c_peak_mM", "c_cls_mM")


def run_summary(run: RunAnalysis) -> pd.DataFrame:
    """Replicates averaged: one row per sample × species, with the replicate standard deviation."""
    agg = {**{m: (m, "mean") for m in READOUTS}, **{f"{m}_sd": (m, "std") for m in READOUTS},
           "n_spectra": ("file", "size"), "detected": ("detected", "all"), "LOD_mM": ("LOD_mM", "first"),
           "lambda_max_nm": ("lambda_max_nm", "mean")}
    return run.tidy.groupby(["run", "step", "sample", "species"]).agg(**agg).reset_index()


def pooled_repeatability(runs: list[RunAnalysis], readout: str = "c_cls_mM") -> pd.DataFrame:
    """Within-session repeatability s_r per species, pooled over all replicated samples."""
    groups = []
    for run in runs:
        t = run.tidy
        for (step, sp), g in t[t.n_reps > 1].groupby(["step", "species"]):
            v = g[readout].to_numpy(float)
            v = v[np.isfinite(v)]
            if len(v) >= 2:
                groups.append(dict(run=run.label, step=int(step), species=sp, n=len(v), dof=len(v) - 1,
                                   mean=float(v.mean()), sd=float(v.std(ddof=1))))
    g = pd.DataFrame(groups)
    if g.empty:
        return pd.DataFrame(columns=["species", "dof", "s_r", "rsd_pct", "critical_difference"])
    out = (g.assign(ss=g.dof * g.sd ** 2).groupby("species")
           .agg(ss=("ss", "sum"), dof=("dof", "sum"), mean=("mean", "mean")).reset_index())
    out["s_r"] = np.sqrt(out.ss / out.dof)
    out["rsd_pct"] = 100 * out.s_r / out["mean"].abs()
    out["critical_difference"] = 2.8 * out.s_r
    return out.drop(columns="ss")


def compare_runs(run_a: RunAnalysis, run_b: RunAnalysis, s_r: dict[str, float],
                 readout: str = "c_cls_mM") -> pd.DataFrame:
    """Sample-by-sample comparison of two sessions measuring the same bottles."""
    a, b = run_summary(run_a), run_summary(run_b)
    m = a.merge(b, on=["step", "sample", "species"], suffixes=("_A", "_B"))
    rows = []
    for _, r in m.iterrows():
        va, vb = float(r[f"{readout}_A"]), float(r[f"{readout}_B"])
        delta, mean = vb - va, 0.5 * (va + vb)
        both = bool(r.detected_A and r.detected_B)
        crit = 2.8 * s_r.get(r.species, np.nan)
        if not (r.detected_A or r.detected_B):
            verdict = "both < LOD"
        elif bool(r.detected_A) != bool(r.detected_B):
            verdict = "detection changed"
        else:
            verdict = "reproduced" if abs(delta) <= crit else "differs"
        rows.append(dict(sample=r["sample"], species=r.species, value_A=va, value_B=vb, delta=delta,
                         pct=100 * delta / mean if both and mean != 0 else np.nan,
                         critical_difference=crit, detected_A=bool(r.detected_A), detected_B=bool(r.detected_B),
                         verdict=verdict))
    return pd.DataFrame(rows)
