# Provenance: from the working notebooks to this pipeline

The analysis was developed in ~30 exploratory Databricks notebooks. This repository keeps only what produces
the article, rewritten as one package with one processing chain. This page records where every figure came
from, what changed, and what was left out.

## Article item → original notebook → this repository

| Article | Original notebook (workspace `UV_Absorption_data_IPP/`) | Here |
| --- | --- | --- |
| Fig. 2 | `PAW_Aging_expr_1/figure_2_voltage_current_energy` | `01`, `pawuv.discharge`, `plotting.discharge.figure_2` |
| Fig. 3 | `PAW_Aging_expr_1/figure_oes_polarity` | `01`, `plotting.discharge.figure_3` |
| Figs. 4a, 5, 6 (NO₃⁻), Table A.1 | `UV_Absor_RON_A/NO3_absorption_260903` | `02`, `pawuv.calibration` |
| Figs. 4b, 5, 6 (NO₂⁻), Table A.1 | `UV_Absor_RON_A/NO2_absorption_260904` | `02` |
| Figs. 7, 8 | `UV_Absor_RON_A/NO2_NO3_mixture_absorption_260909_A` | `03`, `pawuv.unmixing` |
| Fig. 9 | `PAW_Aging_expr_2/PAW_UV_aging_A1` | `04`, `pawuv.monitoring` |
| Fig. 10 | `PAW_Aging_expr_1/PAW_UV_aging` | `05`, `pawuv.monitoring` |
| Fig. 11 | `UV_Absor_RON_A/PAW_cooler_article_figure_A` | `06`, `pawuv.quantification` |
| detection limits, 4-day reproducibility | `UV_Absor_RON_A/PAW_NO2_NO3_reproducibility_260921_A`, `PAW_NO2_NO3_quantification_260917_A` | `06` |
| Fig. B.1, PI-CNN detection limits | `UV_Absor_RON_A/PINN_Prediction_B/PI-CNN Train NO2 NO3 Unmixing` | `07`, `pawuv.picnn` |
| Figs. 12, B.2 | `UV_Absor_RON_A/PINN_Prediction_B/PI-CNN Inference NO2 NO3 Prediction` | `08` |
| PI-CNN checkpoint | `UV_Absor_RON/PINN_Prediction/PI_CNN_results/pi_cnn_ensemble.pt` | `models/pi_cnn_ensemble_2026-11-30.pt` |

## What changed in the rewrite

The results are unchanged (notebook 09 checks them); the code is organised differently.

* **One reader, one absorbance function.** Every original notebook carried its own copy of the `.asc`
  reader, the D₂ wavelength anchor and the time-interpolated reference. They are now `pawuv.io`,
  `pawuv.wavelength` and `pawuv.preprocessing`, used by all stages.
* **One smoothing.** The notebooks used two NaN treatments for the Savitzky–Golay filter (filter the finite
  pixels only / interpolate across masked pixels). Both give identical ε(λ) inside the fit windows; the
  pipeline uses the interpolating variant everywhere. Table A.1 and Fig. 4 keep the third-order display
  smoothing of the calibration notebooks.
* **One reader for kinetic exports.** The storage notebook read only two-column exports; its last session
  contains a five-frame (`kin5x500`) DI reference. Both monitoring notebooks now use the frame-averaging reader of
  the treatment notebook, which is identical for single-frame files.
* **No hand-copied numbers.** Values that were typed from one notebook into another (the September
  repeatability s_r = 0.0336 mM used for the error bars of Fig. 11; the PI-CNN detection limits in the
  inference notebook; the NO₃⁻ fit exported as JSON for the combined calibration figure) are now computed in
  the run or read from the result files of the previous stage.
* **Axis labels show the fitted wavelength.** Figs. 5 and 6 were labelled "302.0 nm" / "354.0 nm" while the
  fit used the band maximum (305.0 / 353.4 nm); the labels now show the actual pixel.
* **Configuration.** All paths and constants are in `conf/pipeline.yaml`; no workspace paths remain in the code.

## Left out (not used in the article)

| Original | Content |
| --- | --- |
| `H2O2_absorption_analysis_260824/260825`, `H2O2_vs_PAW04_combined_*` | H₂O₂ calibration attempts (H₂O₂ is outside the accessible UV window) |
| `NO3-_absorption_analysis_260826/0831/0903`, `NO2-_absorption_analysis_260827/0904` | earlier calibration notebooks, superseded |
| `NO2_NO3_mixture_absorption_260909` | first version of the mixture notebook |
| `PAW_NO2_NO3_quantification_260917` (+ `_A` except shared helpers) | screening of the seven PAW samples; the LOD method lives on in `06` |
| `PAW_NO2_NO3_reproducibility_260921` (+ `(Clone)`) | earlier versions; `_A` is the one ported |
| `PAW_cooler_article_figure` | first cooler figure (September runs); `_A` (November runs) is in the article |
| `PINN_Prediction`, `PINN_Prediction_A`, `PAW_NO2_NO3_PI_CNN_unmixing_Orignal` | earlier PI-CNN versions |
| `PAW Aging/Data/results`, `Data_Agri`, `ACSII_260824/0825/0826/0827/0831`, `ACSII_261005–261012` copies in `UV_Absor_RON_A/Data`, `ACSII_261106–261113` | data not used in the article, or duplicate copies |
| exploratory cells of the ported notebooks | diagnostics, interactive plotly views, alternative layouts of the same figures |
