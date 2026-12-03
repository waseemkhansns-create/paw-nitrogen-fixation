"""PI-CNN architecture, Beer–Lambert decoder and loss.

::

    input (2 × 281)            A/s_A and the pixel mask on the 275–415 nm grid
      │  4 convolution blocks   [Conv1d → BatchNorm → GELU] × 2, MaxPool(2); 16/32/48/64 channels,
      │                         kernels 9/7/5/3
      ▼  flatten (64 × 17) ⊕ log10 s_A
    dense head                 256 → 128 → 6   (GELU, dropout 0.1)          367 718 parameters
      ▼
    y_NO2, y_NO3 ≥ 0 (softplus) | b0, b1 | a_UV ≥ 0 (softplus), τ ∈ [5, 40] nm (sigmoid)
      ▼
    fixed decoder (no trainable parameters, Eq. B.3):
      Â(λ)/s_A = Σ_k y_k ε̃_k(λ) + b0 + b1 λ̃ + a_UV exp[−(λ − 275 nm)/τ],   c_k = y_k s_A / (ε_k,peak l)

Loss (Eq. B.4)::

    L = ½ Σ_k [asinh(ĉ_k/c0_k) − asinh(c_k/c0_k)]²  +  λ_phys ln(1 + χ²),
    χ² = mean over valid pixels of [(Â − A)/σ(λ, A)]²
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def configure_torch(seed: int | None = None) -> torch.device:
    """Deterministic kernels, all CPU threads; returns the device (GPU if available)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    if seed is not None:
        set_seed(seed)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.GELU(),
            nn.Conv1d(c_out, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.GELU(),
            nn.MaxPool1d(2))

    def forward(self, x):
        return self.net(x)


class PICNN(nn.Module):
    """1-D CNN encoder + fixed Beer–Lambert decoder."""

    def __init__(self, grid_nm: np.ndarray, e_tilde: np.ndarray, lam_tilde: np.ndarray,
                 tau_range=(5.0, 40.0), channels=(16, 32, 48, 64), kernels=(9, 7, 5, 3)):
        super().__init__()
        blocks, c_in = [], 2
        for c_out, k in zip(channels, kernels):
            blocks.append(ConvBlock(c_in, c_out, k))
            c_in = c_out
        self.encoder = nn.Sequential(*blocks)
        n_flat = channels[-1] * (len(grid_nm) // 2 ** len(channels))
        self.head = nn.Sequential(
            nn.Linear(n_flat + 1, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, 6))
        self.tau_range = tuple(float(t) for t in tau_range)
        # fixed physics (buffers: saved with the model, never trained)
        self.register_buffer("e_tilde", torch.as_tensor(e_tilde, dtype=torch.float32))
        self.register_buffer("lam_tilde", torch.as_tensor(lam_tilde, dtype=torch.float32))
        self.register_buffer("dlam", torch.as_tensor(grid_nm - grid_nm[0], dtype=torch.float32))

    def forward(self, x, log_s):
        z = self.encoder(x).flatten(1)
        out = self.head(torch.cat([z, log_s], dim=1))
        y = F.softplus(out[:, :2])                                   # analyte shares ≥ 0
        b = out[:, 2:4]                                              # background offset, tilt
        a_uv = F.softplus(out[:, 4:5])                               # deep-UV absorber at 275 nm ≥ 0
        t0, t1 = self.tau_range
        tau = t0 + (t1 - t0) * torch.sigmoid(out[:, 5:6])            # decay length (nm)
        uv = a_uv * torch.exp(-self.dlam / tau)
        recon = y @ self.e_tilde + b[:, :1] + b[:, 1:] * self.lam_tilde + uv
        return y, dict(b0=b[:, 0], b1=b[:, 1], a_uv=a_uv[:, 0], tau=tau[:, 0], uv=uv), recon


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def spectrum_scale(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """s_A: 99th percentile of |A| over the valid pixels, at least 2 mAU."""
    return np.clip(np.percentile(np.where(mask, np.abs(a), 0.0), 99, axis=1), 2e-3, None)


def to_tensors(batch: dict, sigma_of, device) -> dict:
    """Numpy batch → tensors: network input, mask, log s, s, A, σ and (optionally) c."""
    s = spectrum_scale(batch["A"], batch["mask"])
    x = np.stack([batch["A"] / s[:, None], batch["mask"].astype(float)], axis=1)
    sig = batch.get("sigma")
    if sig is None:
        sig = sigma_of(batch["A"])
    t = dict(x=x, mask=batch["mask"].astype(float), log_s=np.log10(s)[:, None], s=s[:, None],
             A=batch["A"], sigma=np.maximum(sig, 1e-4))
    if batch.get("c") is not None:
        t["c"] = batch["c"]
    return {k: torch.as_tensor(np.array(v, dtype=np.float32), device=device) for k, v in t.items()}


def y_to_mM(y, s, eps_peak: np.ndarray, path_length_cm: float):
    """Dimensionless shares → concentrations (mM): c = y s / (ε_peak l)."""
    eps = torch.as_tensor(eps_peak * path_length_cm, dtype=torch.float32, device=y.device)
    return 1e3 * y * s / eps


def loss_terms(model: PICNN, t: dict, c0: torch.Tensor, eps_peak: np.ndarray, path_length_cm: float):
    """Supervised asinh term (None without labels), physics term ln(1+χ²), predictions, χ² per spectrum."""
    y, _, recon = model(t["x"], t["log_s"])
    c_hat = y_to_mM(y, t["s"], eps_peak, path_length_cm)
    sup = (0.5 * ((torch.asinh(c_hat / c0) - torch.asinh(t["c"] / c0)) ** 2).sum(dim=1).mean()
           if "c" in t else None)
    r = (recon * t["s"] - t["A"]) / t["sigma"]
    chi2 = ((r ** 2) * t["mask"]).sum(dim=1) / t["mask"].sum(dim=1).clamp(min=1)
    return sup, torch.log1p(chi2).mean(), c_hat, chi2
