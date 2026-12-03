import numpy as np

from pawuv.io import load_session, read_asc
from pawuv.wavelength import d2_line_offset, read_calibration_axis, session_axis


def test_read_asc_parses_counts_and_header(cfg):
    f = next(cfg.session("nitrate_standards")["folder"].glob("*NO3_01.asc"))
    axis, frames, meta = read_asc(f)
    assert axis.shape == (2048,) and frames.shape == (2048, 1)
    assert "Date and Time" in meta


def test_session_classification(cfg):
    s = cfg.session("paw_2026-09-21")
    session = load_session(s["folder"], s["series_pattern"], replicate_names={3: ("start", "middle", "end")})
    cat = session.catalog
    assert (cat.role == "ref_DI").sum() == 2 and (cat.role == "series").sum() == 9
    reps = cat[cat.step == 4].sort_values("rep_order").rep_tag.tolist()
    assert reps == ["start", "middle", "end"]


def test_d2_offset_recovers_a_shifted_line():
    axis = np.linspace(48.0, 608.0, 2048)
    pix = np.arange(2048)
    true_pixel = 1600.3
    profile = 1000 + 5e4 * np.exp(-0.5 * ((pix - true_pixel) / 3.0) ** 2)
    offset = d2_line_offset(profile, axis)
    assert abs(np.interp(true_pixel, pix, axis) + offset - 485.999) < 0.01


def test_session_axis_of_nitrate_standards(cfg):
    s = cfg.session("nitrate_standards")
    session = load_session(s["folder"], s["series_pattern"])
    _, offset = session_axis(session, read_calibration_axis(cfg.calibration_file))
    assert abs(offset - (-0.8011)) < 1e-3
