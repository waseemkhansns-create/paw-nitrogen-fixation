"""Evaluation of the trained ensemble (Appendix B, "Validation").

* synthetic test sets with and without the deep-UV absorber,
* detection limits: 99.87th percentile of the prediction for 3000 simulated blanks
  (one-sided 3σ criterion, Currie 1995),
* held-out real single-salt standards,
* the 1:1 mixture series (never used in training): ratio and recovery tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import SPECIES, GridDataset
from .inference import Ensemble
from .physics import PhysicsBasis, SimulatorSettings, simulate

METHODS = {"PI-CNN": "CNN", "PI-CNN+LS": "HYB", "CLS": "CLS"}


def synthetic_test(ens: Ensemble, ds: GridDataset, basis: PhysicsBasis, sim: SimulatorSettings, seed: int,
                   n: int = 6000) -> pd.DataFrame:
    """Median relative error (%) per method, species and concentration decade."""
    rows = []
    for label, p_tail, s in (("without deep-UV absorber", 0.0, seed + 4), ("with deep-UV absorber", 1.0, seed + 3)):
        batch = simulate(n, np.random.default_rng(s), basis, ds, sim, p_deep_uv=p_tail)
        pred = ens.predict(batch)
        hyb, _ = ens.refine_ls(batch, pred)
        cls_df, _ = ens.cls_batch(batch)
        for k, sp in enumerate(SPECIES):
            c_true = batch["c"][:, k]
            for name, c_hat in (("PI-CNN", pred["c_mean"][:, k]), ("PI-CNN+LS", hyb[:, k]),
                                ("CLS", cls_df[f"c_{sp}_mM"].to_numpy())):
                for lo, hi in ((0.1, 1), (1, 10), (10, 150)):
                    sel = (c_true >= lo) & (c_true < hi)
                    rel = np.abs(c_hat[sel] - c_true[sel]) / c_true[sel]
                    rows.append(dict(set=label, species=sp, method=name, range_mM=f"{lo:g}-{hi:g}",
                                     median_rel_err_pct=100 * np.median(rel),
                                     p90_rel_err_pct=100 * np.percentile(rel, 90)))
    return (pd.DataFrame(rows).pivot_table(index=["set", "species", "range_mM"], columns="method",
                                           values="median_rel_err_pct").reset_index()
            [["set", "species", "range_mM", "PI-CNN", "PI-CNN+LS", "CLS"]])


def detection_limits(ens: Ensemble, ds: GridDataset, basis: PhysicsBasis, sim: SimulatorSettings, seed: int,
                     n: int = 3000) -> pd.DataFrame:
    """99.87th percentile of the predicted concentration for simulated blanks."""
    blanks = [("no analyte", np.zeros((n, 2)), 0.0),
              ("NO3- = 4 mM, no NO2-", np.column_stack([np.zeros(n), np.full(n, 4.0)]), 0.0),
              ("no analyte, with deep-UV absorber", np.zeros((n, 2)), 1.0)]
    rows = []
    for name, conc, p_tail in blanks:
        batch = simulate(n, np.random.default_rng(seed + 5), basis, ds, sim, conc=conc, p_deep_uv=p_tail)
        pred = ens.predict(batch)
        hyb, _ = ens.refine_ls(batch, pred)
        cls_df, _ = ens.cls_batch(batch)
        for k, sp in enumerate(SPECIES):
            if conc[0, k] != 0:
                continue
            rows.append(dict(blank=name, species=sp, LOD_CNN_mM=np.percentile(pred["c_mean"][:, k], 99.87),
                             LOD_HYB_mM=np.percentile(hyb[:, k], 99.87),
                             LOD_CLS_mM=np.percentile(cls_df[f"c_{sp}_mM"], 99.87)))
    return pd.DataFrame(rows)


def headline_detection_limits(lod: pd.DataFrame) -> dict:
    """Article values: nitrate from the plain blank, nitrite in a 4 mM nitrate matrix."""
    out = {}
    for sp, blank in (("NO3", "no analyte"), ("NO2", "NO3- = 4 mM, no NO2-")):
        row = lod[(lod.blank == blank) & (lod.species == sp)].iloc[0]
        out[sp] = {m: float(row[f"LOD_{code}_mM"]) for m, code in METHODS.items()}
    return out


def validation_standards(ens: Ensemble, ds: GridDataset) -> pd.DataFrame:
    """Held-out real standards: error on the present anion, prediction of the absent one."""
    rows = ds.rows("val")
    out, _ = ens.read_out(ds.spectra[rows])
    v = ds.meta.loc[rows, ["session", "step", "c_NO2_mM", "c_NO3_mM"]].reset_index(drop=True)
    v = pd.concat([v, out], axis=1)
    v["species"] = v.session.str[:3]
    present_no2 = v.species == "NO2"
    v["label_mM"] = np.where(present_no2, v.c_NO2_mM, v.c_NO3_mM)
    for code in METHODS.values():
        v[f"{code}_err_pct"] = 100 * (np.where(present_no2, v[f"NO2_{code}_mM"], v[f"NO3_{code}_mM"]) / v.label_mM - 1)
        v[f"absent_{code}_mM"] = np.where(present_no2, v[f"NO3_{code}_mM"], v[f"NO2_{code}_mM"])
    return v


def holdout_mixture(ens: Ensemble, ds: GridDataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    """1:1 mixture series: per-standard predictions and a summary of ratio and recovery tests."""
    rows = ds.rows("test")
    out, _ = ens.read_out(ds.spectra[rows])
    m = (ds.meta.loc[rows, ["step", "c_NO2_mM", "A354"]].reset_index(drop=True)
         .rename(columns={"c_NO2_mM": "expected_mM"}))
    m = pd.concat([m, out], axis=1)
    m["in_range"] = m.A354 < ens.a_ceiling
    for code in METHODS.values():
        for sp in SPECIES:
            m[f"rec_{sp}_{code}_pct"] = 100 * m[f"{sp}_{code}_mM"] / m.expected_mM
        m[f"ratio_{code}"] = m[f"NO2_{code}_mM"] / m[f"NO3_{code}_mM"]

    mi = m[m.in_range]
    summary = []
    for name, code in METHODS.items():
        rec = mi[[f"rec_NO2_{code}_pct", f"rec_NO3_{code}_pct"]].to_numpy()
        summary.append(dict(method=name, recovery_min_pct=float(rec.min()), recovery_max_pct=float(rec.max()),
                            ratio_min=float(mi[f"ratio_{code}"].min()), ratio_max=float(mi[f"ratio_{code}"].max()),
                            ratio_median=float(mi[f"ratio_{code}"].median()),
                            NO3_recovery_lowest_pct=float(mi[f"rec_NO3_{code}_pct"].iloc[-1])))
    return m, pd.DataFrame(summary)
