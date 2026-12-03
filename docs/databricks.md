# Running the pipeline on Databricks

## 1 · Interactive: Git folder

1. *Workspace → Create → Git folder*, paste the repository URL.
2. Create (or pick) a cluster with **Databricks Runtime 15.4 LTS ML** or newer, single node is enough.
   The ML runtime already contains PyTorch; a GPU is only useful if you retrain the PI-CNN.
3. Open `notebooks/00_setup_and_data_inventory` and *Run all*; continue with 01 … 09.

Each notebook starts with `%pip install -r ../requirements.txt` (only `xlrd` is not in the runtime) and adds
`src/` to the Python path, so no wheel has to be built. Figures and tables appear inline and are written to
`outputs/` inside the Git folder.

## 2 · Scheduled: Databricks Asset Bundle

`databricks.yml` and `resources/paw_uv_pipeline.job.yml` define one job with ten notebook tasks on a
single-node job cluster:

```
00 ──┬── 01 discharge ──────────────────────────────┐
     ├── 02 calibration ────────────────────────────┤
     ├── 03 absorptivity + mixture ─────────────────┤
     ├── 04 PAW during treatment ───────────────────┼── 09 article check
     ├── 05 PAW during storage ─────────────────────┤
     ├── 06 PAW quantification ─────────────────────┤
     └── 07 PI-CNN training/validation ── 08 PI-CNN on PAW
```

```bash
databricks auth login --host https://<your-workspace>           # once
databricks bundle validate
databricks bundle deploy -t dev
databricks bundle run    -t dev paw_uv_article_pipeline
```

`deploy` uploads the notebooks, the package, the configuration, the raw data and the model to
`/Workspace/Users/<you>/.bundle/paw-uv-diagnostics/dev/files` and creates the job (prefixed `[dev <you>]`).

### Variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `node_type` | `i3.xlarge` | node type of the job cluster (AWS; e.g. `Standard_DS3_v2` on Azure, `n2-standard-4` on GCP) |
| `spark_version` | `15.4.x-cpu-ml-scala2.12` | runtime; use a `-gpu-ml-` runtime and a GPU node to retrain the PI-CNN |
| `outputs_path` | *(empty)* | where outputs go; empty = `outputs/` next to the deployed notebooks. A Unity Catalog volume such as `/Volumes/main/paw_uv/files/outputs` keeps results across deployments |
| `retrain_picnn` | `false` | `true` retrains the five-member ensemble (≈ 30 min on one GPU) and uses it in notebook 08 |

```bash
databricks bundle deploy -t dev --var="node_type=Standard_DS3_v2" --var="outputs_path=/Volumes/main/paw_uv/files/outputs"
```

The variables reach the notebooks as the environment variables `PAWUV_OUTPUTS` and `PAWUV_PICNN_TRAIN` of
the job cluster. `PAWUV_RAW_DATA` and `PAWUV_MODEL` can be set the same way to read the data or the model
from a volume.

### Delta tables

Set `delta.enabled: true` (and `catalog`, `schema`) in `conf/pipeline.yaml` to write every result table also
as a Delta table `<catalog>.<schema>.<table>` (e.g. `main.paw_uv.mixture_cls_recovery`). The schema must exist
and the job identity needs `CREATE TABLE` on it.

### Parallel tasks

Tasks 01–07 run concurrently on the same cluster. They never write the same file: tables and figures have
unique names, and every stage records its key numbers in its own `outputs/results/<stage>.json`.

## 3 · Adding new measurements

1. Copy the session folder to `data/raw/uv_absorption/` (or a volume) and add it to `sessions:` in
   `conf/pipeline.yaml` with its file pattern, reference-brightness floor and analyte-free baseline window.
2. Quantify it with `pawuv.workflows.analyze_paw_session(cfg, "<session name>", absorptivity_basis(cfg))` —
   the same CLS, detection limits and read-outs as notebook 06.
3. For the PI-CNN, `pawuv.picnn.dataset.load_application_spectra` + `Ensemble.read_out` (notebook 08).
4. Regenerate the checksums: `cd data/raw && find . -type f | sort | xargs sha256sum | sed 's|  ./|  |' > ../MANIFEST.sha256`.
