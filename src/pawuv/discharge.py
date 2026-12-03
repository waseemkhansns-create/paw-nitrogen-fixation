"""Electrical and optical characterisation of the streamer–spark discharge (Figs. 2 and 3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def read_waveforms(path: str | Path) -> dict[str, pd.DataFrame]:
    """Voltage and current at the beginning (low water conductivity) and end (high conductivity)
    of the batch, plus the cumulative discharge energy.

    Returns ``{"low": df, "high": df, "energy": df}``; waveforms have ``t_us, V_kV, I_A``,
    energy has ``t_min, E_MJ``.
    """
    def waveform(sheet):
        d = pd.read_excel(path, sheet_name=sheet)
        d.columns = d.columns.str.strip().str.lower()
        return pd.DataFrame({"t_us": d["time"] * 1e6, "V_kV": d["voltage"], "I_A": d["current"]})

    en = pd.read_excel(path, sheet_name="energy", header=0, skiprows=[1])      # row 2 holds units
    en.columns = en.columns.str.strip()
    energy = pd.DataFrame({"t_min": en["time"].astype(float), "E_MJ": en["E_tot"].astype(float) / 1e6})
    return {"low": waveform("low conductivity"), "high": waveform("high conductivity"), "energy": energy}


def read_emission_spectrum(path: str | Path) -> pd.DataFrame:
    """Normalised emission spectra of both pulse polarities (Andor CSV export).

    Three header rows (name / unit / polarity); the polarity order differs between files and
    is read from the third row. Zero padding outside the measured range becomes NaN.
    Returns ``wavelength_nm, Positive, Negative``.
    """
    with open(path, encoding="latin-1") as fh:
        head = [next(fh) for _ in range(3)]
    pol = [s.strip() for s in head[2].split(",")[1:3]]
    d = pd.read_csv(path, skiprows=3, header=None, usecols=[0, 1, 2], names=["wavelength_nm"] + pol,
                    encoding="latin-1")
    d = d.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    pad = (d[pol[0]] == 0) & (d[pol[1]] == 0)
    d.loc[pad, pol] = np.nan
    return d[["wavelength_nm", "Positive", "Negative"]]
