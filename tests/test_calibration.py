import numpy as np
import pytest

from pawuv.calibration import (
    geometric_dilution,
    linear_fit,
    peak_calibration,
    per_pixel_slope,
    serial_dilution_parameters,
)
from pawuv.workflows import absorptivity_basis, single_salt_series


def test_dilution_protocol():
    c1, r = serial_dilution_parameters(500, 3, 3, 1)
    assert c1 == 250 and r == pytest.approx(5 / 6)
    assert geometric_dilution(c1, r, [1, 19])[1] == pytest.approx(9.39, abs=0.01)


def test_per_pixel_slope_on_synthetic_beer_lambert():
    c = np.array([0.01, 0.02, 0.05, 0.1])
    eps = np.array([7.2, 22.93, 0.0])
    a = eps[:, None] * c[None, :] + 0.003
    a[1, 0] = np.nan                                   # a masked pixel must not break the fit
    np.testing.assert_allclose(per_pixel_slope(a, c), eps, atol=1e-10)


@pytest.mark.parametrize("species, eps, r2, lam", [("NO3", 7.0295, 0.99829, 304.99), ("NO2", 20.758, 0.99446, 353.40)])
def test_article_calibration(cfg, species, eps, r2, lam):
    """Regression: the values of the original calibration notebooks (Sect. 3.1)."""
    series, _ = single_salt_series(cfg, species)
    sp = cfg["species"][species]
    cal = peak_calibration(series, nominal_peak_nm=sp["peak_nm"], band_nm=tuple(sp["band_search_nm"]),
                           a_min=0.02, a_max=1.50, smoothing=(51, 3, "interior"))
    assert cal.epsilon == pytest.approx(eps, abs=1e-3)
    assert cal.fit["r2"] == pytest.approx(r2, abs=1e-5)
    assert cal.wavelength_nm == pytest.approx(lam, abs=0.01)


def test_linear_fit_r2_of_perfect_line():
    assert linear_fit([0, 1, 2], [1, 3, 5])["r2"] == pytest.approx(1.0)


def test_absorptivity_spectra(cfg):
    eps = absorptivity_basis(cfg)
    assert eps["NO3"].epsilon_peak == pytest.approx(6.8129, abs=1e-3)
    assert eps["NO2"].epsilon_peak == pytest.approx(20.4503, abs=1e-3)
    assert eps["NO2"].scaled()[np.argmin(abs(eps["NO2"].axis_nm - 354.0))] == pytest.approx(22.93)
