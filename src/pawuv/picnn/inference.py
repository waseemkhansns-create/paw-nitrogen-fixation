"""Ensemble prediction, the PI-CNN + LS refinement, uncertainties, and checkpoints.

* **PI-CNN** — ensemble mean of the direct network output. Its standard uncertainty
  combines the spread of the members with the spread over 32 replicas of the spectrum
  perturbed with noise of its own size (Eq. B.2).
* **PI-CNN + LS** — the deep-UV absorber term found by each member is subtracted from
  the measured spectrum and the rest is solved by CLS (Eq. A.8); averaged over the
  members, uncertainty = CLS standard error ⊕ member spread.
* **CLS** — the same linear model on the same grid and mask, without the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..unmixing import solve_least_squares
from .dataset import SPECIES
from .model import PICNN, to_tensors, y_to_mM
from .physics import PhysicsBasis


@dataclass
class Ensemble:
    models: list[PICNN]
    basis: PhysicsBasis
    a_floor: float
    a_ceiling: float
    device: torch.device
    trained_at: str = ""

    def valid_mask(self, a: np.ndarray) -> np.ndarray:
        return np.isfinite(a) & (a < self.a_ceiling) & (a > self.a_floor)

    def batch(self, spectra: np.ndarray) -> dict:
        mask = self.valid_mask(spectra)
        return dict(A=np.where(mask, spectra, 0.0), mask=mask, sigma=self.basis.sigma_of(spectra), c=None)

    # ------------------------------------------------------------------ network
    @torch.no_grad()
    def predict(self, batch: dict) -> dict:
        b = self.basis
        t = to_tensors(batch, b.sigma_of, self.device)
        cs, chis, recs, uvs, uvspecs = [], [], [], [], []
        for model in self.models:
            model.eval()
            y, aux, recon = model(t["x"], t["log_s"])
            cs.append(y_to_mM(y, t["s"], b.eps_peak, b.path_length_cm).cpu().numpy())
            uvs.append((aux["a_uv"] * t["s"][:, 0]).cpu().numpy())
            uvspecs.append((aux["uv"] * t["s"]).cpu().numpy())
            r = (recon * t["s"] - t["A"]) / t["sigma"]
            chis.append((((r ** 2) * t["mask"]).sum(1) / t["mask"].sum(1).clamp(min=1)).cpu().numpy())
            recs.append((recon * t["s"]).cpu().numpy())
        cs = np.stack(cs).astype(float)
        return dict(c_mean=cs.mean(0), c_sd=cs.std(0, ddof=1) if len(cs) > 1 else np.zeros_like(cs[0]),
                    c_members=cs, chi2=np.mean(chis, axis=0).astype(float), recon=np.mean(recs, axis=0).astype(float),
                    a_uv=np.mean(uvs, axis=0).astype(float), uv_spectrum=np.mean(uvspecs, axis=0).astype(float),
                    uv_members=np.stack(uvspecs).astype(float))

    def predict_with_uncertainty(self, batch: dict, n_noise: int = 32, seed: int = 0) -> dict:
        rng = np.random.default_rng(seed)
        base = self.predict(batch)
        reps = []
        for _ in range(n_noise):
            a_p = batch["A"] + batch["sigma"] * rng.standard_normal(batch["A"].shape)
            reps.append(self.predict(dict(batch, A=np.where(batch["mask"], a_p, 0.0)))["c_mean"])
        u_noise = np.std(np.stack(reps), axis=0, ddof=1)
        base.update(u_model=base["c_sd"], u_noise=u_noise, u_total=np.sqrt(base["c_sd"] ** 2 + u_noise ** 2))
        return base

    # ------------------------------------------------------------------ CLS on the grid
    def cls(self, a: np.ndarray, background: bool = True) -> dict:
        """CLS with the network's ε basis, grid, mask and a linear background (λ̃ over the grid)."""
        b = self.basis
        m = self.valid_mask(a)
        cols = [b.eps_matrix[m, 0], b.eps_matrix[m, 1]] + ([np.ones(m.sum()), b.lam_tilde[m]] if background else [])
        coef, cov, r2 = solve_least_squares(np.column_stack(cols), a[m])
        full = np.column_stack([b.eps_matrix[:, 0], b.eps_matrix[:, 1]]
                               + ([np.ones_like(b.grid_nm), b.lam_tilde] if background else []))
        return dict(c_NO2_mM=1e3 * coef[0], c_NO3_mM=1e3 * coef[1], se_NO2_mM=1e3 * np.sqrt(cov[0, 0]),
                    se_NO3_mM=1e3 * np.sqrt(cov[1, 1]), r2=r2, n_pix=int(m.sum()), recon=full @ coef)

    def cls_batch(self, batch: dict) -> tuple[pd.DataFrame, np.ndarray]:
        out = [self.cls(np.where(m, a, np.nan)) for a, m in zip(batch["A"], batch["mask"])]
        return (pd.DataFrame([{k: v for k, v in o.items() if k != "recon"} for o in out]),
                np.vstack([o["recon"] for o in out]))

    def refine_ls(self, batch: dict, pred: dict) -> tuple[np.ndarray, np.ndarray]:
        """PI-CNN + LS concentrations (n, 2) and standard uncertainties (n, 2), mM."""
        uv = pred["uv_members"]
        n_mem, n = uv.shape[0], uv.shape[1]
        c, se = np.zeros((n_mem, n, 2)), np.zeros((n, 2))
        for i in range(n):
            a = np.where(batch["mask"][i], batch["A"][i], np.nan)
            for k in range(n_mem):
                r = self.cls(a - uv[k, i])
                c[k, i] = r["c_NO2_mM"], r["c_NO3_mM"]
            se[i] = r["se_NO2_mM"], r["se_NO3_mM"]
        spread = c.std(0, ddof=1) if n_mem > 1 else np.zeros((n, 2))
        return c.mean(0), np.sqrt(se ** 2 + spread ** 2)

    def refined_reconstruction(self, batch: dict, pred: dict) -> np.ndarray:
        """PI-CNN + LS model spectrum: CLS of (A − mean deep-UV term), with the term added back."""
        uv = pred["uv_spectrum"]
        return np.vstack([self.cls(np.where(m, a - u, np.nan))["recon"] + u
                          for a, m, u in zip(batch["A"], batch["mask"], uv)])

    def read_out(self, spectra: np.ndarray, n_noise: int = 32) -> tuple[pd.DataFrame, dict]:
        """All three read-outs for measured spectra: one row per spectrum (mM)."""
        batch = self.batch(spectra)
        pred = self.predict_with_uncertainty(batch, n_noise=n_noise)
        hyb, hyb_u = self.refine_ls(batch, pred)
        cls_df, cls_recon = self.cls_batch(batch)
        out = pd.DataFrame()
        for k, sp in enumerate(SPECIES):
            out[f"{sp}_CNN_mM"], out[f"{sp}_CNN_u"] = pred["c_mean"][:, k], pred["u_total"][:, k]
            out[f"{sp}_HYB_mM"], out[f"{sp}_HYB_u"] = hyb[:, k], hyb_u[:, k]
            out[f"{sp}_CLS_mM"], out[f"{sp}_CLS_se"] = cls_df[f"c_{sp}_mM"], cls_df[f"se_{sp}_mM"]
        out["chi2_CNN"] = pred["chi2"]
        out["deep_uv_275nm_mAU"] = 1e3 * pred["a_uv"]
        extras = dict(batch=batch, pred=pred, cls_recon=cls_recon,
                      hyb_recon=self.refined_reconstruction(batch, pred))
        return out, extras


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(path: str | Path, ensemble: Ensemble, provenance: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    b = ensemble.basis
    torch.save(dict(
        state_dicts=[m.state_dict() for m in ensemble.models], grid_nm=b.grid_nm, eps=b.eps_matrix,
        eps_peak=b.eps_peak, sigma0=b.sigma0, noise=b.noise, a_ceiling=ensemble.a_ceiling, a_floor=ensemble.a_floor,
        species=SPECIES, tau_range=ensemble.models[0].tau_range, path_length_cm=b.path_length_cm,
        n_ensemble=len(ensemble.models), trained_at=ensemble.trained_at, provenance=provenance), path)
    return path


def load_checkpoint(path: str | Path, device=None) -> Ensemble:
    """Rebuild the ensemble and its physics basis from a checkpoint written by ``save_checkpoint``
    (also reads checkpoints of the original training notebook)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=device, weights_only=False)
    grid = np.asarray(ck["grid_nm"], float)
    lam_tilde = (grid - grid.mean()) / (np.ptp(grid) / 2)
    basis = PhysicsBasis(grid_nm=grid, lam_tilde=lam_tilde, eps_matrix=np.asarray(ck["eps"], float),
                         eps_peak=np.asarray(ck["eps_peak"], float), eps_scale={}, intercept={},
                         path_length_cm=float(ck.get("path_length_cm", 1.0)), sigma0=np.asarray(ck["sigma0"], float),
                         noise=ck.get("noise"))
    tau = tuple(ck.get("tau_range", (5.0, 40.0)))
    models = []
    for sd in ck["state_dicts"]:
        m = PICNN(grid, basis.e_tilde, lam_tilde, tau).to(device)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return Ensemble(models=models, basis=basis, a_floor=float(ck["a_floor"]), a_ceiling=float(ck["a_ceiling"]),
                    device=device, trained_at=str(ck.get("trained_at", "")))
