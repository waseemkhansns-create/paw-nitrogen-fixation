"""Physics of the PI-CNN: absorptivity basis, noise model and the forward model (Eq. B.1).

Forward model of one synthetic training spectrum::

    A_an(λ) = l Σ_k ε_k(λ + δλ_k) (1 + δε_k) c_k
    A(λ)    = −log10[(10^−A_an + s)/(1 + s)] + b0 + b1 λ̃ + w S(λ)
              + a exp[−(λ − 275 nm)/τ] + n(λ)

stray light s ~ U(0, 0.004); baseline b0, b1 Gaussian with log-uniform standard
deviations (1–30 mAU); measured background shape S (probability 0.5, w ~ N(0, 0.5²));
deep-UV absorber (probability 0.3, a ~ U(0, 30 mAU), τ ~ U(5, 40) nm); noise
n ~ N(0, [k σ(λ, A)]²), k ~ U(0.7, 1.5), with the shot-noise model

    σ(λ, A) = σ0(λ) √[(1 + 10^A) / 2].                                   (Eq. B.2)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from .dataset import PURE_SESSION, SPECIES, GridDataset


@dataclass
class PhysicsBasis:
    grid_nm: np.ndarray
    lam_tilde: np.ndarray
    eps_matrix: np.ndarray            # (n_grid, 2): ε·l of NO2, NO3 (literature-scaled), absorbance per mol/L
    eps_peak: np.ndarray              # (2,) peak ε (M⁻¹ cm⁻¹)
    eps_scale: dict                   # literature / measured peak ε
    intercept: dict                   # per-pixel intercept a0(λ) of the ε regression
    path_length_cm: float
    sigma0: np.ndarray | None = None  # (n_grid,) noise at A = 0
    noise: dict | None = None         # b0_rms, b1_rms, sigma0_median
    shape_library: np.ndarray | None = None
    semi_synthetic: dict | None = None

    @property
    def e_tilde(self) -> np.ndarray:
        """Peak-normalised absorptivity shapes, (2, n_grid)."""
        return (self.eps_matrix / (self.eps_peak * self.path_length_cm)).T

    def sigma_of(self, a: np.ndarray) -> np.ndarray:
        """Noise standard deviation at every grid point for absorbance ``a`` (Eq. B.2)."""
        return self.sigma0 * np.sqrt((1 + 10 ** np.clip(np.nan_to_num(a), 0, 3)) / 2)


def fit_basis(ds: GridDataset, *, literature_peak: dict[str, float], path_length_cm: float = 1.0) -> PhysicsBasis:
    """ε(λ) of each anion from its *training* standards (Eq. A.4), scaled to the literature peak."""
    eps, a0, scale = {}, {}, {}
    for sp in SPECIES:
        sel = ((ds.meta.session == PURE_SESSION[sp]) & (ds.meta.split == "train")).to_numpy()
        c = ds.meta.loc[sel, f"c_{sp}_mM"].to_numpy() / 1e3
        y = ds.spectra[sel]
        cm, ym = c.mean(), y.mean(axis=0)
        slope = ((c - cm)[:, None] * (y - ym)).sum(axis=0) / ((c - cm) ** 2).sum()
        a0[sp] = ym - slope * cm
        raw = slope / path_length_cm
        scale[sp] = literature_peak[sp] / raw[ds.peak_index[sp]]
        eps[sp] = raw * scale[sp]
    e_mat = np.column_stack([eps[sp] for sp in SPECIES]) * path_length_cm
    eps_peak = np.array([eps[sp][ds.peak_index[sp]] for sp in SPECIES])
    return PhysicsBasis(grid_nm=ds.grid_nm, lam_tilde=ds.lam_tilde, eps_matrix=e_mat, eps_peak=eps_peak,
                        eps_scale=scale, intercept=a0, path_length_cm=path_length_cm)


def label_standards(ds: GridDataset, basis: PhysicsBasis) -> None:
    """Replace the (unreliable) nominal concentrations of the train/val standards by their
    Beer–Lambert concentration: a one-component fit with the anion's own ε(λ) and a linear
    background. Adds ``c_nominal_mM``, ``b0_fit``, ``b1_fit`` to ``ds.meta`` (in place)."""
    meta = ds.meta
    meta["c_nominal_mM"] = np.nan
    meta["b0_fit"] = meta["b1_fit"] = np.nan
    for j, sp in enumerate(SPECIES):
        for i in meta.index[(meta.session == PURE_SESSION[sp]) & meta.split.isin(["train", "val"])]:
            a = ds.spectra[i]
            m = ds.valid_mask(a)
            d = np.column_stack([basis.eps_matrix[m, j], np.ones(m.sum()), ds.lam_tilde[m]])
            coef = np.linalg.lstsq(d, a[m], rcond=None)[0]
            meta.loc[i, "c_nominal_mM"] = meta.loc[i, f"c_{sp}_mM"]
            meta.loc[i, [f"c_{sp}_mM", "b0_fit", "b1_fit"]] = [1e3 * coef[0], coef[1], coef[2]]
        out = (meta.session == PURE_SESSION[sp]) & (meta.split == "excluded")
        meta.loc[out, "c_nominal_mM"] = meta.loc[out, f"c_{sp}_mM"]
        meta.loc[out, ["c_NO2_mM", "c_NO3_mM"]] = np.nan


def fit_noise_model(ds: GridDataset, basis: PhysicsBasis) -> None:
    """σ0(λ), baseline statistics and the library of measured background shapes, from the
    residuals of the training standards after their one-component fit (in place)."""
    meta = ds.meta
    train = meta.index[meta.split == "train"].to_numpy()
    res_all, a_all = [], []
    for i in train:
        r = meta.loc[i]
        sp = r.session[:3]
        j = SPECIES.index(sp)
        model = basis.eps_matrix[:, j] * r[f"c_{sp}_mM"] / 1e3 + r.b0_fit + r.b1_fit * ds.lam_tilde
        res = ds.spectra[i] - model
        res[~ds.valid_mask(ds.spectra[i])] = 0.0
        res_all.append(res)
        a_all.append(ds.spectra[i])
    res_all, a_all = np.vstack(res_all), np.vstack(a_all)

    smooth_res = savgol_filter(res_all, window_length=21, polyorder=2, axis=1)       # 21 points = 10 nm
    d = np.diff(res_all - smooth_res, axis=1) / np.sqrt(2)
    a_mid = 0.5 * (a_all[:, 1:] + a_all[:, :-1])
    d0 = d / np.sqrt((1 + 10 ** np.clip(a_mid, 0, 3)) / 2)                          # refer to A = 0
    sig_mid = 1.4826 * np.median(np.abs(d0), axis=0)
    lam = ds.grid_nm
    sigma0 = savgol_filter(np.interp(lam, 0.5 * (lam[1:] + lam[:-1]), sig_mid), 41, 2)
    basis.sigma0 = np.clip(sigma0, 0.5 * np.median(sigma0), None)

    b = meta.loc[train, ["b0_fit", "b1_fit"]].to_numpy()
    basis.noise = dict(b0_rms=float(np.sqrt((b[:, 0] ** 2).mean())), b1_rms=float(np.sqrt((b[:, 1] ** 2).mean())),
                       sigma0_median=float(np.median(basis.sigma0)))
    basis.shape_library = smooth_res.copy()

    # clean component spectra of the training standards (optional semi-synthetic route)
    semi = {}
    for sp in SPECIES:
        rows = meta[(meta.session == PURE_SESSION[sp]) & (meta.split == "train")]
        s = np.vstack([ds.spectra[i] - r.b0_fit - r.b1_fit * ds.lam_tilde for i, r in rows.iterrows()])
        semi[sp] = dict(S=np.nan_to_num(s), c=rows[f"c_{sp}_mM"].to_numpy())
    basis.semi_synthetic = semi


@dataclass
class SimulatorSettings:
    c_min_mM: float = 0.01
    c_max_mM: float = 150.0
    p_zero: float = 0.20
    p_semi_synthetic: float = 0.0
    p_deep_uv: float = 0.30
    tau_range_nm: tuple = (5.0, 40.0)


def simulate(n: int, rng: np.random.Generator, basis: PhysicsBasis, ds: GridDataset, sim: SimulatorSettings,
             *, p_deep_uv: float | None = None, conc: np.ndarray | None = None) -> dict:
    """Draw ``n`` labelled synthetic spectra (Eq. B.1).

    Returns dict(A=masked absorbance (0 where masked), mask, sigma, c (mM), semi).
    """
    p_tail = sim.p_deep_uv if p_deep_uv is None else p_deep_uv
    lam, lt, e_mat = basis.grid_nm, basis.lam_tilde, basis.eps_matrix
    if conc is None:
        c = np.exp(rng.uniform(np.log(sim.c_min_mM), np.log(sim.c_max_mM), size=(n, 2)))
        c[rng.random((n, 2)) < sim.p_zero] = 0.0
    else:
        c = np.asarray(conc, float)
    a = np.zeros((n, len(lam)))
    semi = rng.random(n) < sim.p_semi_synthetic
    # analyte, synthetic route: slightly shifted and rescaled ε(λ)
    for k in range(2):
        shift = rng.uniform(-0.3, 0.3, n)
        scale = 1 + 0.02 * rng.standard_normal(n)
        eps_shift = np.vstack([np.interp(lam + s, lam, e_mat[:, k]) for s in shift])
        a[~semi] += (eps_shift * (scale * c[:, k] / 1e3)[:, None])[~semi]
    # analyte, semi-synthetic route: rescaled real standard closest in concentration
    for k, sp in enumerate(SPECIES):
        lib = basis.semi_synthetic[sp]
        dist = np.abs(np.log(np.maximum(c[:, [k]], 1e-6)) - np.log(lib["c"])[None, :])
        nearest2 = np.argsort(dist, axis=1)[:, :2]
        j = nearest2[np.arange(n), rng.integers(0, 2, n)]
        a[semi] += (lib["S"][j] * (c[:, k] / lib["c"][j])[:, None])[semi]
    # stray light
    s = rng.uniform(0, 0.004, n)[:, None]
    a = -np.log10((10 ** -a + s) / (1 + s))
    sigma = basis.sigma_of(a) * rng.uniform(0.7, 1.5, n)[:, None]
    # baseline, measured background shapes, deep-UV absorber
    sd_b = np.exp(rng.uniform(np.log(1e-3), np.log(30e-3), (n, 2)))
    a += sd_b[:, [0]] * rng.standard_normal((n, 1)) + sd_b[:, [1]] * rng.standard_normal((n, 1)) * lt
    use_lib = rng.random(n) < 0.5
    a[use_lib] += (basis.shape_library[rng.integers(0, len(basis.shape_library), use_lib.sum())]
                   * 0.5 * rng.standard_normal((use_lib.sum(), 1)))
    tail = rng.random(n) < p_tail
    tau = rng.uniform(*sim.tau_range_nm, tail.sum())[:, None]
    a[tail] += rng.uniform(0, 0.03, (tail.sum(), 1)) * np.exp(-(lam - lam[0]) / tau)
    # noise and pixel mask
    a += sigma * rng.standard_normal((n, len(lam)))
    mask = ds.valid_mask(a)
    return dict(A=np.where(mask, a, 0.0), mask=mask, sigma=sigma, c=c, semi=semi)


def measured_batch(ds: GridDataset, basis: PhysicsBasis, spectra: np.ndarray, conc: np.ndarray | None = None) -> dict:
    """Measured spectra (NaN → masked) as a network batch; ``conc`` (n, 2) in mM or None."""
    mask = ds.valid_mask(spectra)
    return dict(A=np.where(mask, spectra, 0.0), mask=mask, sigma=basis.sigma_of(spectra),
                c=None if conc is None or np.isnan(conc).any() else conc)
