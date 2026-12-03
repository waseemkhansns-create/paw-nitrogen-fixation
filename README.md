# Reagent-free UV absorption diagnostics of nitrate and nitrite in plasma-activated water

Code and data for

> W. Khan, J. Fujera, P. Hoffer, M. Šimek — *Quantitative n→π\* UV absorption diagnostics for real-time
> tracking of nitrogen fixation in streamer–spark plasma-activated water*
> Institute of Plasma Physics of the Czech Academy of Sciences, Prague.

The repository reproduces **every figure and every number of the article from the raw spectra**, as one
Databricks workflow or locally with a single command. Each run ends with an automatic comparison of all
82 reported numbers against the text ([notebook 09](notebooks/09_article_numbers_check.py)).

<p align="center"><img src="docs/figures/fig07_molar_absorptivity.png" width="49%"> <img src="docs/figures/fig11_cooler_comparison.png" width="49%"></p>

## The method in one paragraph

Nitrate and nitrite have weak n→π\* absorption bands at 302 nm and 354 nm. Measured with a deuterium lamp,
a 1 cm quartz cuvette and a gated ICCD spectrograph, they quantify both anions in plasma-activated water
(PAW) without any reagent. Full molar-absorptivity spectra ε(λ) are obtained by per-pixel regression over
single-salt dilution series; classical least squares (CLS) then unmixes the two overlapping bands over
280–410 nm. The method is validated on a 1:1 mixture series (recoveries 99.2 ± 3.1 % for NO₂⁻,
96.7 ± 9.2 % for NO₃⁻), applied to PAW from a streamer–spark reactor during treatment and storage, and
cross-checked with a physics-informed convolutional neural network (PI-CNN).

## Repository layout

```
paw-uv-diagnostics/
├── notebooks/            the pipeline: one Databricks notebook per stage (also plain Python scripts)
├── src/pawuv/            the analysis package — all logic lives here, notebooks only call it
├── conf/
│   ├── pipeline.yaml     every path, setting and constant (no numbers are hard-coded in the code)
│   └── article_values.yaml   numbers printed in the article, checked by notebook 09
├── data/raw/             the raw measurements used in the article (135 files, 7.8 MB) — see data/README.md
├── models/               the PI-CNN ensemble used in the article — see models/README.md
├── resources/            Databricks job definition (Asset Bundle)
├── databricks.yml        Databricks Asset Bundle
├── scripts/run_pipeline.py   runs all notebooks locally, in order
├── tests/                unit and regression tests (pytest)
└── docs/                 method notes, Databricks guide, provenance of every figure
```

## Pipeline

| Notebook | Content | Article |
| --- | --- | --- |
| [`00_setup_and_data_inventory`](notebooks/00_setup_and_data_inventory.py) | checksums of all raw files, session inventory | – |
| [`01_discharge_characterisation`](notebooks/01_discharge_characterisation.py) | voltage, current, energy; optical emission | Figs. 2, 3 |
| [`02_single_salt_calibration`](notebooks/02_single_salt_calibration.py) | dilution series, Beer–Lambert fits, conductivity check | Figs. 4–6, Table A.1 |
| [`03_absorptivity_and_mixture_validation`](notebooks/03_absorptivity_and_mixture_validation.py) | ε(λ) spectra, CLS unmixing of the 1:1 mixture | Figs. 7, 8 |
| [`04_paw_during_treatment`](notebooks/04_paw_during_treatment.py) | absorbance, conductivity and pH during a 2 h 41 min treatment | Fig. 9 |
| [`05_paw_during_storage`](notebooks/05_paw_during_storage.py) | HNO₂ → NO₃⁻ conversion over 50 days of storage | Fig. 10 |
| [`06_paw_quantification_cooler_reproducibility`](notebooks/06_paw_quantification_cooler_reproducibility.py) | detection limits, 4-day reproducibility, effect of the cooler | Fig. 11 |
| [`07_picnn_training_and_validation`](notebooks/07_picnn_training_and_validation.py) | PI-CNN: data set, physics, training (optional), holdout test, detection limits | Fig. B.1 |
| [`08_picnn_paw_comparison`](notebooks/08_picnn_paw_comparison.py) | PI-CNN, PI-CNN + LS and CLS on six PAW samples | Figs. 12, B.2 |


Everything is written to `outputs/`: `figures/` (600 dpi PNG + PDF), `tables/` (CSV),
`results/<stage>.json` (key numbers) and, if the PI-CNN is retrained, `models/`.

## Running it

### On Databricks (recommended)

**Interactively.** In the workspace: *Workspace → Create → Git folder* with the URL of this repository.
Attach the notebooks to a cluster running **Databricks Runtime 15.4 LTS ML** (or newer) and run them in order.

**As a job.** With the [Databricks CLI](https://docs.databricks.com/dev-tools/cli/install.html):

```bash
databricks bundle deploy -t dev                              # uploads notebooks, code, data; creates the job
databricks bundle run    -t dev paw_uv_article_pipeline      # runs the ten tasks (≈ 10 min)
```

Options (`--var name=value`): `node_type`, `spark_version`, `outputs_path` (e.g. a Unity Catalog volume),
`retrain_picnn=true` (retrains the network; use a GPU ML runtime). Tables can also be written as Delta tables
(`delta.enabled` in `conf/pipeline.yaml`). See [docs/databricks.md](docs/databricks.md).

### Locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-picnn.txt    # PyTorch only for notebooks 07–08
python scripts/run_pipeline.py                               # all notebooks, ≈ 5 min on 2 CPU cores
python -m pytest                                             # 27 tests, ≈ 30 s
```

The notebooks are Databricks source files and run unchanged as Python scripts; `python scripts/run_pipeline.py 02 03`
runs selected stages only.

## Reproducibility

* **Raw data** are verified against SHA-256 checksums (`data/MANIFEST.sha256`) before any analysis.
* **One processing chain.** All UV sessions go through the same functions (`pawuv.preprocessing`); the
  parameters that differ between sessions (reference-brightness floor, analyte-free baseline window) are in
  `conf/pipeline.yaml`.
* **The PI-CNN** used in the article is shipped in `models/`. Notebook 07 checks that its physics basis is
  identical to the one recomputed from the raw data, then evaluates it. Retraining uses fixed seeds and
  deterministic kernels; because the original ensemble was trained on a GPU, CPU inference differs from the
  published PI-CNN values by up to ~0.5 % (CLS values are identical).
## Citation

If you use the code or data, please cite the article (see [`CITATION.cff`](CITATION.cff)).

## Licence

Code: MIT ([LICENSE](LICENSE)). Data in `data/` and the trained model in `models/`: CC BY 4.0.

## Acknowledgements

Grant Agency of the Czech Republic (GA26-21439S); research programme of the Strategy AV21
*AI: Artificial Intelligence for Science and Society*.
