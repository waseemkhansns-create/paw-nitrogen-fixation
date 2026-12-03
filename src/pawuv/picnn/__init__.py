"""Physics-informed convolutional neural network (PI-CNN) for nitrate/nitrite unmixing (Appendix B).

    dataset    measured spectra of all sessions on one wavelength grid, splits and labels
    physics    ε(λ) basis, noise model σ(λ, A) and the Beer–Lambert forward model (Eq. B.1)
    model      1-D CNN encoder + fixed Beer–Lambert decoder (Eq. B.3) and the loss (Eq. B.4)
    training   ensemble training with early stopping
    inference  ensemble prediction, PI-CNN + LS refinement, uncertainties, checkpoints
    evaluation synthetic test, detection limits from blanks, real validation, holdout mixture
"""
