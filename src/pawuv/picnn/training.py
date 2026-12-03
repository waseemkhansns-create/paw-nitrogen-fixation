"""Ensemble training: a fresh synthetic training set in every epoch, AdamW with a cosine
learning-rate schedule, gradient clipping, and early stopping on the synthetic validation loss."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .dataset import GridDataset
from .model import PICNN, loss_terms, set_seed, to_tensors
from .physics import PhysicsBasis, SimulatorSettings, simulate


@dataclass
class TrainingSettings:
    seed: int = 20260915
    n_ensemble: int = 5
    n_train_per_epoch: int = 24_000
    n_val_synthetic: int = 6_000
    max_epochs: int = 1000
    patience: int = 10
    batch_size: int = 256
    learning_rate: float = 2e-5
    weight_decay: float = 1e-4
    lambda_phys: float = 0.05
    c_scale_mM: tuple = (0.10, 0.30)          # asinh scale c0 for (NO2, NO3)
    grad_clip: float = 5.0


class Trainer:
    """Holds the fixed validation sets and trains ensemble members."""

    def __init__(self, ds: GridDataset, basis: PhysicsBasis, sim: SimulatorSettings, cfg: TrainingSettings, device):
        self.ds, self.basis, self.sim, self.cfg, self.device = ds, basis, sim, cfg, device
        self.c0 = torch.as_tensor(cfg.c_scale_mM, dtype=torch.float32, device=device)
        self.val_synthetic = self._tensors(simulate(cfg.n_val_synthetic, np.random.default_rng(cfg.seed + 1),
                                                    basis, ds, sim))
        val_rows = ds.rows("val")
        a = ds.spectra[val_rows]
        mask = ds.valid_mask(a)
        conc = ds.meta.loc[val_rows, ["c_NO2_mM", "c_NO3_mM"]].to_numpy(float)
        self.val_real = self._tensors(dict(A=np.where(mask, a, 0.0), mask=mask, sigma=basis.sigma_of(a),
                                           c=None if np.isnan(conc).any() else conc))

    def _tensors(self, batch):
        return to_tensors(batch, self.basis.sigma_of, self.device)

    def _losses(self, model, t):
        return loss_terms(model, t, self.c0, self.basis.eps_peak, self.basis.path_length_cm)

    @torch.no_grad()
    def evaluate(self, model, t, chunk: int = 2048):
        model.eval()
        out = [self._losses(model, {k: v[i:i + chunk] for k, v in t.items()}) for i in range(0, len(t["x"]), chunk)]
        sup = None if out[0][0] is None else float(np.mean([o[0].item() for o in out]))
        return sup, float(np.mean([o[1].item() for o in out]))

    def new_model(self) -> PICNN:
        b = self.basis
        return PICNN(b.grid_nm, b.e_tilde, b.lam_tilde, self.sim.tau_range_nm).to(self.device)

    def train_one(self, seed: int, log=print) -> tuple[PICNN, pd.DataFrame]:
        cfg = self.cfg
        set_seed(seed)
        rng = np.random.default_rng(seed)
        model = self.new_model()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs, eta_min=cfg.learning_rate / 50)
        best, best_state, wait, hist = np.inf, None, 0, []
        for epoch in range(1, cfg.max_epochs + 1):
            t_ep = time.time()
            model.train()
            t = self._tensors(simulate(cfg.n_train_per_epoch, rng, self.basis, self.ds, self.sim))
            perm = torch.randperm(cfg.n_train_per_epoch, device=self.device)
            run_sup = run_phys = 0.0
            for i in range(0, cfg.n_train_per_epoch, cfg.batch_size):
                idx = perm[i:i + cfg.batch_size]
                sup, phys, _, _ = self._losses(model, {k: v[idx] for k, v in t.items()})
                loss = sup + cfg.lambda_phys * phys
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
                run_sup += sup.item() * len(idx)
                run_phys += phys.item() * len(idx)
            sched.step()
            v_sup, v_phys = self.evaluate(model, self.val_synthetic)
            r_sup, r_phys = self.evaluate(model, self.val_real)
            v_loss = v_sup + cfg.lambda_phys * v_phys
            hist.append(dict(epoch=epoch, train_sup=run_sup / cfg.n_train_per_epoch,
                             train_phys=run_phys / cfg.n_train_per_epoch, val_sup=v_sup, val_phys=v_phys,
                             val_loss=v_loss, real_val_sup=r_sup, real_val_phys=r_phys, sec=time.time() - t_ep))
            if v_loss < best - 1e-5:
                best, wait = v_loss, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
            if log and (epoch % 10 == 0 or epoch == 1):
                h = hist[-1]
                log(f"  epoch {epoch:4d} | train sup {h['train_sup']:.4f} | val sup {v_sup:.4f} phys {v_phys:.2f}"
                    f" | real-val sup {r_sup:.4f} | {h['sec']:.1f} s")
            if wait >= cfg.patience:
                break
        model.load_state_dict(best_state if best_state is not None else model.state_dict())
        return model, pd.DataFrame(hist)

    def train_ensemble(self, log=print) -> tuple[list[PICNN], pd.DataFrame]:
        models, hists = [], []
        t0 = time.time()
        for m in range(self.cfg.n_ensemble):
            if log:
                log(f"ensemble member {m + 1}/{self.cfg.n_ensemble}")
            model, hist = self.train_one(self.cfg.seed + 100 * (m + 1), log=log)
            hist["member"] = m + 1
            models.append(model)
            hists.append(hist)
            if log:
                b = hist.loc[hist.val_loss.idxmin()]
                log(f"  -> best epoch {int(b.epoch)}: val loss {b.val_loss:.4f}, real-val sup {b.real_val_sup:.4f}")
        if log:
            log(f"training time {(time.time() - t0) / 60:.1f} min")
        return models, pd.concat(hists, ignore_index=True)
