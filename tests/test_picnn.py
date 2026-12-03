"""PI-CNN: data set, physics and a short training run (skipped without PyTorch)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pawuv.picnn.dataset import build_grid_dataset, load_application_spectra  # noqa: E402
from pawuv.picnn.inference import Ensemble, load_checkpoint, save_checkpoint  # noqa: E402
from pawuv.picnn.model import PICNN, configure_torch, n_parameters  # noqa: E402
from pawuv.picnn.physics import SimulatorSettings, fit_basis, fit_noise_model, label_standards, simulate  # noqa: E402
from pawuv.picnn.training import Trainer, TrainingSettings  # noqa: E402
from pawuv.workflows import calibration_axis, picnn_dataset_settings, picnn_sessions  # noqa: E402


@pytest.fixture(scope="module")
def data(cfg):
    ds = build_grid_dataset(picnn_sessions(cfg), calibration_axis(cfg), picnn_dataset_settings(cfg))
    basis = fit_basis(ds, literature_peak={"NO2": 22.93, "NO3": 7.2})
    label_standards(ds, basis)
    fit_noise_model(ds, basis)
    return ds, basis


def test_dataset_and_noise_model_match_the_article_run(data):
    ds, basis = data
    assert ds.spectra.shape == (52, 281)
    assert int(ds.meta.split.isin(["train", "val"]).sum()) == 29
    # values stored in the configuration of the original training run
    assert basis.noise["b0_rms"] == pytest.approx(0.023660202198701536, rel=1e-9)
    assert basis.noise["sigma0_median"] == pytest.approx(5.1415325574682524e-05, rel=1e-9)


def test_architecture(data):
    _, basis = data
    assert n_parameters(PICNN(basis.grid_nm, basis.e_tilde, basis.lam_tilde)) == 367_718


def test_simulator_shapes_and_mask(data):
    ds, basis = data
    b = simulate(64, np.random.default_rng(0), basis, ds, SimulatorSettings())
    assert b["A"].shape == (64, 281) and b["mask"].dtype == bool and (b["c"] >= 0).all()


def test_short_training_and_checkpoint_round_trip(data, tmp_path):
    ds, basis = data
    device = configure_torch(1)
    cfg = TrainingSettings(n_ensemble=1, n_train_per_epoch=512, n_val_synthetic=256, max_epochs=2, batch_size=128)
    models, hist = Trainer(ds, basis, SimulatorSettings(), cfg, device).train_ensemble(log=None)
    assert len(hist) == 2 and np.isfinite(hist.val_loss).all()
    ens = Ensemble(models, basis, ds.a_floor, ds.a_ceiling, device)
    path = save_checkpoint(tmp_path / "m.pt", ens, provenance={})
    again = load_checkpoint(path, device)
    a = ds.spectra[ds.rows("test")][:3]
    np.testing.assert_allclose(ens.predict(ens.batch(a))["c_mean"], again.predict(again.batch(a))["c_mean"], rtol=1e-5)


def test_reference_model_reproduces_cls_of_fig12(cfg):
    ens = load_checkpoint(cfg.reference_model, torch.device("cpu"))
    app = cfg["picnn"]["application"]
    s = cfg.session(app["session"])
    _, spectra = load_application_spectra(s["folder"], s["series_pattern"], [tuple(x) for x in app["samples"]],
                                          calibration_axis_nm=calibration_axis(cfg), grid_nm=ens.basis.grid_nm,
                                          min_reference_counts=s["min_reference_counts"],
                                          baseline_window_nm=s["baseline_window_nm"])
    cls_df, _ = ens.cls_batch(ens.batch(spectra))
    np.testing.assert_allclose(cls_df.c_NO3_mM.to_numpy() * 62.004, [210.4, 268.8, 258.0, 249.5, 231.2, 238.9], atol=0.1)
