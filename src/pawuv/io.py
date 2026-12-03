"""Reading Andor Solis ASCII exports and grouping them into measurement sessions.

A *session* is one folder of ``.asc`` files recorded on one day with one lamp
configuration: deionised-water (DI) reference spectra plus the sample spectra.
File roles are recognised from the file names that were used in the lab:

* ``..._D2_with_DI_01.asc``, ``..._D2_DI.asc``, ``..._D2_DI_02.asc`` → DI reference
* everything else that matches the session's ``series_pattern`` → sample, numbered
  by the first capture group of the pattern
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

#: Any of the DI-reference naming variants used in the lab.
DI_REFERENCE_PATTERN = r"D2[_\- ]?(?:with[_\- ]?)?DI(?:[_\- ]?\d+)?$"

_TIME_FORMATS = ("%a %b %d %H:%M:%S %Y", "%Y-%m-%d %H:%M:%S")


def read_asc(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Parse one Andor Solis ASCII export.

    The file starts with comma-separated numeric rows (column 0 = pixel number or
    wavelength, then one column per frame), followed by a ``key: value`` header block.

    Returns
    -------
    axis : (n_pixels,) first column
    frames : (n_pixels, n_frames) detector counts
    meta : header key/value pairs, e.g. ``"Date and Time"``
    """
    rows, meta_lines, in_data = [], [], True
    with open(path, encoding="latin-1") as fh:
        for raw in fh:
            line = raw.strip()
            if in_data:
                if not line:
                    in_data = False
                    continue
                try:
                    rows.append([float(p) for p in line.split(",") if p != ""])
                except ValueError:
                    in_data = False
                    meta_lines.append(line)
            elif line:
                meta_lines.append(line)
    arr = np.asarray(rows, dtype=float)
    meta = {k.strip(): v.strip() for k, v in (ln.split(":", 1) for ln in meta_lines if ":" in ln)}
    return arr[:, 0], arr[:, 1:], meta


def parse_time(meta: dict[str, str]) -> pd.Timestamp:
    """Acquisition time from the ``Date and Time`` header entry (NaT if absent)."""
    raw = meta.get("Date and Time", "")
    for fmt in _TIME_FORMATS:
        try:
            return pd.Timestamp(dt.datetime.strptime(raw, fmt))
        except ValueError:
            continue
    return pd.NaT


@dataclass
class Session:
    """All spectra of one measurement session.

    Attributes
    ----------
    name : folder name, e.g. ``"ACSII_260903"``
    counts : first frame of every file, keyed by file stem (the spectrum that is analysed)
    frame_mean, frame_max : per-pixel mean / maximum over all frames of a file
        (multi-frame "kinetic" exports); used for the D2 line centroid and the saturation mask
    catalog : one row per file with ``file, role, step, rep, time, t_min, max_counts``;
        ``role`` is ``"ref_DI"``, ``"series"`` or ``"other"``
    n_pixels : detector width
    """

    name: str
    folder: Path
    counts: dict[str, np.ndarray]
    catalog: pd.DataFrame
    n_pixels: int
    frame_mean: dict[str, np.ndarray] = field(default_factory=dict)
    frame_max: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def references(self) -> pd.DataFrame:
        return self.catalog[self.catalog.role == "ref_DI"].sort_values("t_min").reset_index(drop=True)

    @property
    def series(self) -> pd.DataFrame:
        cols = ["step", "rep_order"] if "rep_order" in self.catalog else ["step"]
        return self.catalog[self.catalog.role == "series"].sort_values(cols).reset_index(drop=True)


def load_session(folder: str | Path, series_pattern: str, *, replicate_names: dict | None = None) -> Session:
    """Read every ``.asc`` file of a session folder and classify it.

    Parameters
    ----------
    folder : session folder
    series_pattern : regular expression for the sample files; group 1 is the sample
        number, an optional group 2 a replicate letter (``PAW_04_A``)
    replicate_names : optional names for replicate positions, e.g.
        ``{3: ("start", "middle", "end")}``
    """
    folder = Path(folder)
    files = sorted(p for p in folder.glob("*.asc") if not re.search("CallibHalogen", p.name, re.I))
    if not files:
        raise FileNotFoundError(f"no .asc spectra in {folder}")

    counts, f_mean, f_max, records = {}, {}, {}, []
    rx = re.compile(series_pattern, re.I)
    for p in files:
        _, frames, meta = read_asc(p)
        counts[p.stem] = frames[:, 0].astype(float)
        f_mean[p.stem] = frames.mean(axis=1)
        f_max[p.stem] = frames.max(axis=1)
        if re.search(DI_REFERENCE_PATTERN, p.stem, re.I):
            role, step, rep = "ref_DI", None, ""
        else:
            m = rx.search(p.stem)
            if m:
                role, step = "series", int(m.group(1))
                rep = (m.group(2) or "").upper() if rx.groups >= 2 else ""
            else:
                role, step, rep = "other", None, ""
        records.append(dict(file=p.stem, role=role, step=step, rep=rep, time=parse_time(meta),
                            n_frames=frames.shape[1], max_counts=float(frames.max())))

    cat = pd.DataFrame(records).sort_values("time").reset_index(drop=True)
    cat["t_min"] = (cat.time - cat.time.min()).dt.total_seconds() / 60.0

    # replicate bookkeeping: order of the spectra of one sample within the session
    cat["rep_order"], cat["n_reps"] = 0, 0
    ser = cat.role == "series"
    if ser.any():
        idx = cat.index[ser]
        cat.loc[idx, "rep_order"] = cat.loc[idx].groupby("step").cumcount() + 1
        cat.loc[idx, "n_reps"] = cat.loc[idx].groupby("step")["file"].transform("size")
    names = replicate_names or {}

    def _tag(row):
        if row.role != "series":
            return ""
        n, k = int(row.n_reps), int(row.rep_order)
        if n <= 1:
            return "single"
        return names[n][k - 1] if n in names else f"rep {k}"

    cat["rep_tag"] = cat.apply(_tag, axis=1)
    n_pixels = len(next(iter(counts.values())))
    return Session(name=folder.name, folder=folder, counts=counts, catalog=cat,
                   n_pixels=n_pixels, frame_mean=f_mean, frame_max=f_max)
