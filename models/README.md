# PI-CNN ensemble used in the article

`pi_cnn_ensemble_2026-11-30.pt` — five-member ensemble of the physics-informed CNN (Appendix B), trained on
2026-11-30 on a Databricks GPU cluster. SHA-256 `25dbd727db69f485…` (first 16 hex digits).

| | |
| --- | --- |
| Architecture | 4 × [Conv1d–BatchNorm–GELU]×2 + MaxPool (16/32/48/64 channels, kernels 9/7/5/3), dense 256–128–6; 367 718 parameters per member |
| Input | absorbance on 275–415 nm (0.5 nm, 281 points) divided by its scale s_A, the pixel mask, and log10 s_A |
| Output | NO₂⁻ and NO₃⁻ shares (softplus), linear background b0, b1, deep-UV absorber a_UV, τ ∈ [5, 40] nm |
| Decoder | fixed Beer–Lambert layer with the literature-scaled ε(λ) (stored in the checkpoint) |
| Training data | synthetic spectra from the Beer–Lambert forward model (Eq. B.1), 24 000 new spectra per epoch |
| Physics basis | ε(λ) from the training standards of `ACSII_260903` / `ACSII_260904`, scaled to 7.2 / 22.93 M⁻¹ cm⁻¹ |
| Loss | asinh supervised term (c0 = 0.10 / 0.30 mM) + 0.05 · ln(1 + χ²) |
| Optimiser | AdamW, lr 2·10⁻⁵, weight decay 10⁻⁴, cosine schedule, early stopping (patience 10), seed 20260915 |
| Holdout | 1:1 mixture series (`ACSII_260909`), never used in training |

The checkpoint stores the state dictionaries of the five members and everything inference needs: the
wavelength grid, ε·l, the peak ε, the noise model σ0(λ), the pixel-mask limits and the provenance (sessions,
seed, smoothing). Load it with `pawuv.picnn.inference.load_checkpoint`.

Notebook 07 recomputes the physics basis from the raw data and asserts that it matches the checkpoint
(relative difference < 10⁻⁴; in practice ~10⁻¹⁴) before evaluating the model.

**Hardware note.** The ensemble was trained and evaluated on a GPU. On a CPU the network outputs differ by
up to ~0.5 % (≈ 1 mg/L of nitrate in Fig. 12); the CLS values do not depend on the network and are identical.

Licence: CC BY 4.0.
