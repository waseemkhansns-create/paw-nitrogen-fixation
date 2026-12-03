"""PAW monitoring during the plasma treatment (Fig. 9) and during storage (Fig. 10).

These measurements span many days and many short sessions, often with a single DI
reference per day, so each spectrum is processed on its own:

1. **Wavelength.** The halogen calibration axis is an exact quadratic in pixel number;
   every spectrum is then shifted so that its own D2 Balmer-β centroid sits at 486.00 nm.
2. **Counts.** Kinetic frames are averaged; single-pixel spikes are removed (robust
   z-score > 8); the dark offset (median of the masked first 250 pixels) and the flat
   stray-light floor below the optical cut-off (200–228 nm) are subtracted.
3. **Absorbance** against the DI reference measured closest in time on the same day,
   restricted to the usable window (240–505 nm, reference > 1 % of its maximum),
   zeroed in the analyte-free 430–478 nm window and Savitzky–Golay smoothed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

from .io import parse_time, read_asc
from .wavelength import read_calibration_axis


# --------------------------------------------------------------------------- spectra
def despike_counts(y: np.ndarray, window_length: int = 7, k: float = 8.0) -> tuple[np.ndarray, int]:
    """Replace single-pixel spikes / dead pixels by the local median (robust z-score > k)."""
    med = median_filter(y, size=window_length, mode="nearest")
    resid = y - med
    mad = median_filter(np.abs(resid), size=31, mode="nearest") * 1.4826 + 1e-9
    bad = np.abs(resid) > k * mad
    out = y.copy()
    out[bad] = med[bad]
    return out, int(bad.sum())


def line_centroid(wl: np.ndarray, y: np.ndarray, center: float, half_width: float = 6.0) -> float:
    """Centroid of an emission line above a local straight baseline."""
    w = (wl > center - half_width) & (wl < center + half_width)
    side = (((wl > center - 3 * half_width) & (wl < center - half_width))
            | ((wl > center + half_width) & (wl < center + 3 * half_width)))
    b = np.polyfit(wl[side], y[side], 1)
    yy = np.clip(y[w] - np.polyval(b, wl[w]), 0, None)
    return float((wl[w] * yy).sum() / yy.sum())


def label_from_filename(stem: str) -> str:
    """Sample label written after ``_D2_`` in the file name (``PAW_Air_day_02`` …)."""
    m = re.search(r"_D2_(.+)$", stem)
    return m.group(1) if m else stem


@dataclass
class MonitoringExperiment:
    """All spectra of one multi-day monitoring experiment, processed one by one."""

    name: str
    catalog: pd.DataFrame                    # key, label, kind (DI/PAW), timestamp, date, path
    spectra: dict[str, dict]                 # key -> wl, I (counts after corrections), t
    corrections: pd.DataFrame                # per-spectrum D2 shift, spikes, dark, stray light
    settings: dict = field(default_factory=dict)

    def nearest_reference(self, key: str) -> str:
        """DI reference measured closest in time on the same day (any day if none)."""
        row = self.catalog.set_index("key").loc[key]
        di = self.catalog[self.catalog.kind == "DI"]
        cands = di[di.date == row.date]
        if cands.empty:
            cands = di
        return cands.iloc[(cands.timestamp - row.timestamp).abs().argmin()].key

    def absorbance(self, sample_key: str, ref_key: str | None = None) -> dict:
        """Baseline-corrected, smoothed absorbance of one PAW spectrum (see module doc)."""
        s = self.settings
        ref_key = ref_key or self.nearest_reference(sample_key)
        smp, ref = self.spectra[sample_key], self.spectra[ref_key]
        wl = ref["wl"]
        i_s = np.interp(wl, smp["wl"], smp["I"])
        i_r = ref["I"]
        valid = ((wl >= s["valid_window_nm"][0]) & (wl <= s["valid_window_nm"][1])
                 & (i_r > s["valid_reference_fraction"] * i_r.max()) & (i_s > 0))
        a = np.full_like(wl, np.nan)
        a[valid] = -np.log10(i_s[valid] / i_r[valid])
        base = valid & (wl >= s["baseline_window_nm"][0]) & (wl <= s["baseline_window_nm"][1])
        a_bc = a - np.nanmean(a[base])
        a_s = a_bc.copy()
        a_s[valid] = savgol_filter(a_bc[valid], s["smoothing_window_px"], s["smoothing_order"])
        return dict(wl=wl, A=a_bc, A_smooth=a_s, valid=valid, reference=ref_key)


def load_monitoring_experiment(folder: str | Path, calibration_file: str | Path, settings: dict) -> MonitoringExperiment:
    """Read and correct every ``.asc`` spectrum below ``folder`` (all session sub-folders).

    ``settings`` keys: d2_line_nm, stray_light_window_nm, dark_pixels, valid_window_nm,
    valid_reference_fraction, baseline_window_nm, smoothing_window_px, smoothing_order.
    """
    folder = Path(folder)
    cal = read_calibration_axis(calibration_file)
    pix = np.arange(1, len(cal) + 1)
    coef = np.polyfit(pix, cal, 2)                      # exact quadratic dispersion

    rows = []
    for f in sorted(folder.rglob("*.asc")):
        if re.search("Callib", f.name, re.I):
            continue
        _, frames, meta = read_asc(f)
        ts = parse_time(meta)
        label = label_from_filename(f.stem)
        rows.append(dict(key=f"{ts:%Y-%m-%d}/{label}", label=label,
                         kind="DI" if label.upper().startswith("DI") else "PAW",
                         timestamp=ts, date=f"{ts:%Y-%m-%d}", path=str(f),
                         counts=frames.mean(axis=1)))     # kinetic frames averaged
    cat = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

    spectra, corr = {}, []
    for r in cat.itertuples():
        wl0 = np.polyval(coef, np.arange(1, len(r.counts) + 1))
        y, n_spikes = despike_counts(r.counts)
        dark = float(np.median(y[:settings["dark_pixels"]]))
        y = y - dark
        c = line_centroid(wl0, y, settings["d2_line_nm"])
        shift = settings["d2_line_nm"] - c
        sw = (wl0 + shift >= settings["stray_light_window_nm"][0]) & (wl0 + shift <= settings["stray_light_window_nm"][1])
        stray = float(np.median(y[sw]))
        spectra[r.key] = dict(wl=wl0 + shift, I=y - stray, t=r.timestamp, kind=r.kind)
        corr.append(dict(key=r.key, d2_centroid_nm=c, shift_nm=shift, spikes_removed=n_spikes,
                         dark_offset=dark, stray_light=stray))
    return MonitoringExperiment(name=folder.name, catalog=cat.drop(columns="counts"), spectra=spectra,
                                corrections=pd.DataFrame(corr), settings=dict(settings))


def absorbance_at(res: dict, wavelength_nm: float, half_width: float = 1.0) -> float:
    """Mean smoothed absorbance within ±half_width nm."""
    w = (res["wl"] >= wavelength_nm - half_width) & (res["wl"] <= wavelength_nm + half_width)
    return float(np.nanmean(res["A_smooth"][w]))


# --------------------------------------------------------------------------- water parameters
def read_treatment_log(path: str | Path, n_samples: int = 9) -> pd.DataFrame:
    """Conductivity and pH of the samples taken during the treatment (first block of the log)."""
    return pd.read_csv(path, skiprows=1, nrows=n_samples, header=0, encoding="utf-8-sig",
                       names=["sample", "frequency_kHz", "conductivity_uS_cm", "cond_T_C", "pH", "pH_T_C",
                              "ORP_mV", "notes"])


_NUM = re.compile(r"^-?\d+(\.\d+)?$")
_MISSING = re.compile(r"^-+$")


def parse_lab_notes(path: str | Path, label_map: dict[tuple[str, str, str], str]) -> pd.DataFrame:
    """Water parameters of the storage experiment from the lab notebook (``lab_notes.txt``).

    The notes are organised by day (sections separated by lines of ``%``); each
    morning/evening block gives one row: conductivity meter A, meter B, their
    temperatures, pH and TDS. ``label_map`` maps (date, "am"/"pm", storage) to the
    spectrum label. Conductivities are temperature-compensated readings (µS/cm).
    """
    sections, cur = [], []
    for line in Path(path).read_text().splitlines():
        if line.strip() and set(line.strip()) == {"%"}:
            sections.append(cur)
            cur = []
        else:
            cur.append(line)
    sections.append(cur)

    recs = []
    for sec in sections:
        lines = [ln.strip() for ln in sec if ln.strip()]
        dates = [ln for ln in lines if re.fullmatch(r"\d{4}-\d{2}-\d{2}", ln)]
        if not dates:
            continue
        i = 0
        while i < len(lines):
            low = lines[i].lower()
            if ("morning" in low or "evening" in low) and "conductivity" not in low:
                slot = "am" if "morning" in low else "pm"
                storage = ("ambient" if "ambient" in low
                           else "fridge" if ("fridge" in low or "fringe" in low) else None)
                for j in range(i + 1, min(i + 5, len(lines))):
                    toks = lines[j].split()
                    if len(toks) == 6 and all(_NUM.match(t) or _MISSING.match(t) for t in toks):
                        c1, c2, t1, t2, ph, tds = [float(t) if _NUM.match(t) else np.nan for t in toks]
                        recs.append(dict(date=dates[0], slot=slot, storage=storage, cond_A_uS_cm=c1,
                                         cond_B_uS_cm=c2, cond_A_T_C=t1, cond_B_T_C=t2, pH=ph, TDS_ppm=tds))
                        i = j
                        break
            i += 1

    rows = []
    for rec in recs:
        storage = rec["storage"] or "ambient"           # day-1 blocks do not state the storage
        label = label_map.get((rec["date"], rec["slot"], storage))
        if label is None:
            raise KeyError(f"lab-notes block {rec['date']} {rec['slot']} ({storage}) has no label in label_map")
        rows.append({**rec, "storage": storage, "label": label, "key": f"{rec['date']}/{label}"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- fits
def exponential_decay(t, a, tau, c):
    return a * np.exp(-t / tau) + c


def fit_exponential(t, y, p0=(1.0, 80.0, 2.4)) -> dict:
    """y = a·exp(−t/τ) + c, with R²."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    (a, tau, c), _ = curve_fit(exponential_decay, t, y, p0=p0, maxfev=20000)
    r2 = 1 - np.sum((y - exponential_decay(t, a, tau, c)) ** 2) / np.sum((y - y.mean()) ** 2)
    return dict(a=float(a), tau=float(tau), c=float(c), r2=float(r2))


def format_elapsed(hours: float, style: str) -> str:
    """Legend label of the elapsed time: ``"treatment"`` (15 s, 20 min, 1 h 20 min) or
    ``"storage"`` (3.4 h, then days + hours: 1 d 20.4 h)."""
    if style == "treatment":
        m = hours * 60
        if m < 1:
            return f"{m * 60:.0f} s"
        if m < 60:
            return f"{m:.0f} min"
        return f"{int(m) // 60} h {int(round(m)) % 60:02d} min"
    if hours < 24:
        return f"{hours:.1f} h"
    return f"{int(hours // 24)} d {hours - int(hours // 24) * 24:.1f} h"
