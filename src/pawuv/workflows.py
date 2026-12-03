"""Reusable multi-step recipes shared by several notebooks.

They only chain the building blocks of the other modules with the settings from
``conf/pipeline.yaml``, so every notebook processes a given session in exactly the same way.
"""

from __future__ import annotations

import numpy as np

from .calibration import (
    AbsorptivitySpectrum,
    DilutionSeries,
    absorptivity_spectrum,
    load_dilution_series,
    serial_dilution_parameters,
)
from .config import Config
from .io import Session, load_session
from .preprocessing import absorbance_function
from .quantification import AnalyteBand, RunAnalysis, analyze_run
from .wavelength import read_calibration_axis, session_axis

STANDARDS_SESSION = {"NO3": "nitrate_standards", "NO2": "nitrite_standards"}


def calibration_axis(cfg: Config) -> np.ndarray:
    """Pixel → wavelength of the halogen-lamp calibration export."""
    return read_calibration_axis(cfg.calibration_file)


def open_session(cfg: Config, name: str, *, replicate_names: dict | None = None) -> tuple[Session, np.ndarray, float]:
    """Load a configured UV session; returns (session, D2-anchored axis, D2 offset)."""
    s = cfg.session(name)
    session = load_session(s["folder"], s["series_pattern"], replicate_names=replicate_names)
    ins = cfg["instrument"]
    axis, offset = session_axis(session, calibration_axis(cfg), line_nm=ins["d2_line_nm"],
                                pixel_window=tuple(ins["d2_pixel_window"]))
    return session, axis, offset


def session_absorbance(cfg: Config, name: str, session: Session, axis: np.ndarray):
    """``absorbance(file)`` for a configured session (time-interpolated DI reference)."""
    s = cfg.session(name)
    return absorbance_function(session, axis, min_reference_counts=s["min_reference_counts"],
                               baseline_window_nm=tuple(s["baseline_window_nm"]),
                               saturation=cfg["instrument"]["saturation_counts"])


def single_salt_series(cfg: Config, species: str) -> tuple[DilutionSeries, float]:
    """Unsmoothed absorbance of every standard of one dilution series, and the D2 offset."""
    name = STANDARDS_SESSION[species]
    session, axis, offset = open_session(cfg, name)
    c = cfg["calibration"]
    c1, r = serial_dilution_parameters(c["stock_mM"], c["v_stock_mL"], c["v_water_mL"], c["v_exchange_mL"])
    series = load_dilution_series(session, axis, session_absorbance(cfg, name, session, axis), species=species,
                                  c1_mM=c1, ratio=r)
    return series, offset


def absorptivity_basis(cfg: Config) -> dict[str, AbsorptivitySpectrum]:
    """Measured ε(λ) of both anions (Eq. A.4), carrying their literature peak value for scaling."""
    p = cfg["processing"]
    out = {}
    for sp in ("NO2", "NO3"):
        series, _ = single_salt_series(cfg, sp)
        out[sp] = absorptivity_spectrum(series, peak_nm=cfg["species"][sp]["peak_nm"], a_min=p["a_linear"][0],
                                        a_max=p["a_linear"][1], path_length_cm=cfg["instrument"]["path_length_cm"],
                                        smoothing=(*p["smoothing"], "interpolate"),
                                        literature_peak=cfg["species"][sp]["epsilon_literature"])
    return out


def analyte_bands(cfg: Config) -> dict[str, AnalyteBand]:
    return {sp: AnalyteBand(species=sp, peak_nm=s["peak_nm"], peak_window_nm=tuple(s["peak_window_nm"]),
                            background_windows_nm=tuple(tuple(w) for w in s["background_windows_nm"]),
                            epsilon_literature=s["epsilon_literature"])
            for sp, s in cfg["species"].items()}


def analyze_paw_session(cfg: Config, name: str, epsilon: dict[str, AbsorptivitySpectrum]) -> RunAnalysis:
    """Detection, CLS quantification and noise-based LOD of every PAW spectrum of one session."""
    q, p = cfg["quantification"], cfg["processing"]
    session, axis, _ = open_session(cfg, name, replicate_names={int(k): v for k, v in q["replicate_names"].items()})
    s = cfg.session(name)
    run_cfg = dict(min_reference_counts=s["min_reference_counts"], baseline_window_nm=s["baseline_window_nm"],
                   noise_window_nm=q["noise_window_nm"], blank_window_nm=q["blank_window_nm"],
                   fit_window_nm=q["fit_window_nm"], a_floor=p["a_floor"], a_ceiling=p["a_ceiling"],
                   detect_sigma=q["detect_sigma"], path_length_cm=cfg["instrument"]["path_length_cm"],
                   smoothing=p["smoothing"], max_band_shift_nm=q["max_band_shift_nm"])
    label = name.replace("paw_", "")
    return analyze_run(label, session, axis, epsilon, analyte_bands(cfg), run_cfg)


def picnn_sessions(cfg: Config) -> dict[str, dict]:
    """The four sessions of the PI-CNN data set (training standards, holdout mixture, PAW)."""
    return {key: cfg.session(name) for key, name in cfg["picnn"]["sessions"].items()}


def picnn_dataset_settings(cfg: Config) -> dict:
    c, p, pc = cfg["calibration"], cfg["processing"], cfg["picnn"]
    c1, r = serial_dilution_parameters(c["stock_mM"], c["v_stock_mL"], c["v_water_mL"], c["v_exchange_mL"])
    return dict(grid_nm=tuple(pc["grid_nm"]), smoothing=tuple(p["smoothing"]), a_floor=p["a_floor"],
                a_ceiling=p["a_ceiling"], a_linear=tuple(p["a_linear"]), validation_every=pc["validation_every"],
                pure_c1_mM=c1, pure_ratio=r, mixture_c1_mM=cfg["mixture"]["c1_mM"],
                mixture_ratio=cfg["mixture"]["ratio"],
                peak_nm={sp: cfg["species"][sp]["peak_nm"] for sp in ("NO2", "NO3")})
