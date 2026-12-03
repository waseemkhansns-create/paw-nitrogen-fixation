import numpy as np
import pytest

from pawuv.unmixing import cls_unmix, recovery_summary

X = np.linspace(260, 430, 600)
EPS = {"NO2": 22.93 * np.exp(-0.5 * ((X - 354) / 18) ** 2) + 3 * np.exp(-(X - 260) / 25),
       "NO3": 7.2 * np.exp(-0.5 * ((X - 302) / 15) ** 2)}


def _spectrum(c2, c3, b0=0.0, b1=0.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    xt = (X - 345) / 70
    return EPS["NO2"] * c2 + EPS["NO3"] * c3 + b0 + b1 * xt + noise * rng.standard_normal(X.size)


@pytest.mark.parametrize("background", ["offset", "linear"])
def test_cls_recovers_known_mixture(background):
    a = _spectrum(0.004, 0.010, b0=0.002, b1=0.001 if background == "linear" else 0.0)
    fit = cls_unmix(X, a, EPS, window_nm=(280, 410), background=background)
    assert fit.mM("NO2") == pytest.approx(4.0, rel=1e-6)
    assert fit.mM("NO3") == pytest.approx(10.0, rel=1e-6)
    assert fit.r2 == pytest.approx(1.0)


def test_nonnegative_fit_clips_absent_anion():
    a = _spectrum(0.0, 0.005, noise=2e-4)
    fit = cls_unmix(X, a, EPS, window_nm=(280, 410), background="offset", nonnegative=True)
    assert fit.conc_M["NO2"] >= 0 and fit.mM("NO3") == pytest.approx(5.0, rel=0.02)


def test_saturated_pixels_are_excluded():
    a = _spectrum(0.08, 0.01)                         # nitrite band above the stray-light limit
    fit = cls_unmix(X, a, EPS, window_nm=(280, 410), background="offset", a_ceiling=1.5)
    assert fit.n_pixels < ((X >= 280) & (X <= 410)).sum()
    assert fit.mM("NO2") == pytest.approx(80.0, rel=1e-6)


def test_recovery_summary():
    r = recovery_summary([1, 2, 4], [1.0, 2.2, 3.8])
    assert r["mean_pct"] == pytest.approx(101.667, abs=1e-3) and r["max_pct"] == pytest.approx(110.0)
