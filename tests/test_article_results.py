"""Regression tests: key article numbers computed from the raw data (fast stages only)."""

import pytest

from pawuv.calibration import linear_fit
from pawuv.monitoring import fit_exponential, format_elapsed, load_monitoring_experiment, read_treatment_log
from pawuv.quantification import MOLAR_MASS_G_MOL, pooled_repeatability
from pawuv.workflows import absorptivity_basis, analyze_paw_session


@pytest.fixture(scope="module")
def eps(cfg):
    return absorptivity_basis(cfg)


def test_cooler_concentrations(cfg, eps):
    run = analyze_paw_session(cfg, "paw_2026-11-09", eps)
    t = run.tidy[run.tidy.species == "NO3"].set_index("step")
    assert t.loc[1, "c_cls_mM"] * MOLAR_MASS_G_MOL["NO3"] == pytest.approx(210.2, abs=0.1)
    assert t.loc[4, "c_cls_mM"] * MOLAR_MASS_G_MOL["NO3"] == pytest.approx(272.3, abs=0.1)
    assert t.loc[1, "cls_r2"] == pytest.approx(0.9990, abs=5e-5)


def test_reproducibility_and_lod(cfg, eps):
    a = analyze_paw_session(cfg, "paw_2026-09-17", eps)
    b = analyze_paw_session(cfg, "paw_2026-09-21", eps)
    s_r = pooled_repeatability([a, b]).set_index("species").loc["NO3", "s_r"]
    assert 2.8 * s_r == pytest.approx(0.094, abs=1e-3)
    assert a.lod.set_index("species").loc["NO2", "LOD_mM"] == pytest.approx(0.0934, abs=1e-4)


def test_treatment_fits(cfg):
    t = cfg["monitoring"]["treatment"]
    exp = load_monitoring_experiment(cfg.raw(t["folder"]), cfg.calibration_file, cfg["monitoring"]["processing"])
    paw = exp.catalog[exp.catalog.kind == "PAW"]
    t_min = (paw.timestamp - paw.timestamp.min()).dt.total_seconds().to_numpy() / 60 + 0.25
    log = read_treatment_log(cfg.raw(t["treatment_log"]))
    assert linear_fit(t_min, log.conductivity_uS_cm)["slope"] == pytest.approx(6.25, abs=0.01)
    m = log.pH.notna().to_numpy()
    assert fit_exponential(t_min[m], log.pH[m])["tau"] == pytest.approx(77.5, abs=0.5)


@pytest.mark.parametrize("hours, style, text", [(0.25 / 60, "treatment", "15 s"), (161 / 60, "treatment", "2 h 41 min"),
                                                (3.4167, "storage", "3.4 h"), (1222.45, "storage", "50 d 22.5 h")])
def test_elapsed_labels(hours, style, text):
    assert format_elapsed(hours, style) == text
