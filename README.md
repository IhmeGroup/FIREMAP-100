# Deepfire × Stanford — Wildfire Spread Prediction

A PyTorch training pipeline for **next-day wildfire spread** (and PM2.5 smoke)
prediction from multimodal geospatial rasters. It accompanies the Deepfire ×
Stanford wildfire-spread paper and trains against the published
[**Deepfire × Stanford Wildfire Spread Dataset**](https://www.kaggle.com/datasets/jacobhedenmalm/deepfire-wildfire-spread)
on Kaggle.

Given a fire's state on day *t* (its perimeter plus weather, terrain, fuels, fuel
moisture and population layers), the model predicts:

- **`polygon`** — the next-day burned-area mask (binary segmentation), and
- **`pm25`** — next-day near-surface PM2.5 smoke (`MASSDEN`, regression).

The model is a small U-Net-style residual autoencoder with learned embeddings for
categorical layers and two task heads. See [Model & training](#model--training).

---

## The dataset

Published on Kaggle as
[`jacobhedenmalm/deepfire-wildfire-spread`](https://www.kaggle.com/datasets/jacobhedenmalm/deepfire-wildfire-spread)
and **the source of truth** for this repo — the loader pulls from it directly
(see [Data access](#data-access)). Full spec: [`docs/DATASET.md`](docs/DATASET.md).

Every layer is a **1024×1024 single-band GeoTIFF** at **100 m** resolution in
**EPSG:5070** (CONUS Albers), centered on each fire's perimeter centroid, so all
modalities for a given `(fire, date)` are pixel-aligned.

| Modality | Layers | Role |
| --- | --- | --- |
| **Perimeters** | polygon / linestring / intense-heat rasters | fire-area feature **and** next-day polygon label |
| **HRRR** (NOAA) | 19 weather variables, daily-averaged | features; `MASSDEN` doubles as the next-day PM2.5 label |
| **LANDFIRE** | elevation, slope, aspect, fuel model, vegetation | terrain / fuels (some categorical) |
| **gridMET** | dead fuel moisture (fm1–fm1000), VPD, BI, ERC, temp | fire-weather / fuel moisture |
| **Population** | rasterized population density | exposure |

| | Count |
| --- | --- |
| Distinct fires | ~190 (2016–2025) |
| "Ready" polygon samples | 1,579 |
| Total size (GeoTIFFs) | ~83 GB (HRRR dominates at ~73 GB) |

The model input is a stack of **25 continuous + 5 categorical channels**; the
exact channel order, per-feature normalization stats, and categorical class maps
are defined in [`src/wildfire_spread/feature_manifest.py`](src/wildfire_spread/feature_manifest.py)
(the single place to change what the model consumes). The training index is
`catalog/training_manifest.csv`, shipped with the dataset.

---

## Install

Uses [**uv**](https://docs.astral.sh/uv/) for Python and package management.

```bash
# install uv (if needed)
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/jacobhm98/deepfire-stanford.git
cd deepfire-stanford
uv sync                     # base install (training + evaluation), Python 3.12
```

Optional extras:

```bash
uv sync --extra viz         # rich figures + tiled-reassembly inference
uv sync --extra gcs         # read the dataset from a private GCS bucket
uv sync --extra tpu         # multi-core TPU training (see torch_xla docs)
```

Everything below is run with `uv run <cmd>` (which uses the project's `.venv`).

---

## Data access

**Kaggle is the source of truth.** With the default config (`data.root_path:
kaggle`) you never manage data files by hand — the loader reads it one of two ways:

1. **On Kaggle (direct mount).** In a Kaggle notebook with the dataset attached,
   it is served read-only at `/kaggle/input/deepfire-wildfire-spread` and read
   directly — zero download. See [Running on Kaggle](#running-on-kaggle).
2. **Off Kaggle (bulk download, then local reads).** The whole dataset is
   downloaded once via [`kagglehub`](https://github.com/Kaggle/kagglehub) — a
   single request, cached under `~/.cache/kagglehub` — and read from local disk.
   Pre-fetch it explicitly:
   ```bash
   uv run wildfire-fetch-data          # one-time bulk download (~83 GB)
   ```
   or just start training and the first run downloads it. Point `data.root_path`
   at any local directory (or the printed cache path) to reuse an existing copy.

> **Why not per-file streaming?** Reading files one at a time off Kaggle issues
> one API request per file — tens of thousands per training run — and quickly
> trips Kaggle's rate limits. So off-Kaggle training means a one-time bulk
> download, then fast local reads. (Much of the 83 GB is unused — 5 extra HRRR
> variables — or belongs to incomplete samples, so a curated copy would be much
> smaller.)

Fire/dates missing a required modality (e.g. no HRRR that day) are **skipped
automatically** during dataset enumeration — only fully-complete samples train.

**Kaggle credentials** (off Kaggle): create an API token at
<https://www.kaggle.com/settings> → *Create New Token* and save it to
`~/.kaggle/kaggle.json`, or set `KAGGLE_USERNAME` / `KAGGLE_KEY`. Override the
cache location with `KAGGLEHUB_CACHE`.

To use your own local copy or a bucket, set `data.root_path` to a directory path
or a `gs://…` URI (the latter needs `uv sync --extra gcs`).

---

## Quickstart (local)

```bash
# Train (writes checkpoints/ and TensorBoard logs/)
uv run wildfire-train --config configs/train.yaml

# Watch training
uv run tensorboard --logdir logs

# Evaluate the best checkpoint (metrics + predictions)
uv run wildfire-evaluate --config configs/train.yaml
```

`configs/train.yaml` is the single control surface (data root, split, batch size,
epochs, loss weights, tiling, …). Checkpoints are written every epoch as
`checkpoints/epoch_XXXX.pt`, plus `latest.pt` and `best_model.pt` (lowest eval
loss); training can resume via `training.resume_from`.

> Tip: full training wants a GPU and touches most of the dataset. For a quick
> smoke test, set `training.num_epochs` low and `data.incidents` to one or two
> fires (e.g. `[Dixie]`) in the config, or run on Kaggle with a GPU.

### Test end-to-end without downloading everything

Two ways to exercise the full train → eval flow without pulling ~83 GB:

- **On Kaggle (zero download).** Attach the dataset (it's mounted) and run
  `configs/kaggle_smoke.yaml` — trains on a single fire for a couple of epochs:
  ```bash
  uv run wildfire-train --config configs/kaggle_smoke.yaml
  ```
- **Off Kaggle (small subset).** Fetch just a few fires' complete samples into a
  local directory, then train against it:
  ```bash
  uv run wildfire-fetch-data --incidents Monument --out data/subset
  # then set data.root_path: data/subset (in configs/kaggle_smoke.yaml) and:
  uv run wildfire-train --config configs/kaggle_smoke.yaml
  ```
  `--incidents` downloads only those fires' files (a few hundred, not the whole
  dataset); `--limit N` caps the sample count.

---

## Running on Kaggle

The read-only `/kaggle/input` mount only exists inside Kaggle's runtime, so run
training there like this (or open the ready-made
[`notebooks/kaggle_quickstart.ipynb`](notebooks/kaggle_quickstart.ipynb)):

1. Create a new **Kaggle Notebook**; enable **GPU** and **Internet** (Settings).
2. **Add Data** → search `deepfire-wildfire-spread` → add
   `jacobhedenmalm/deepfire-wildfire-spread`. It mounts at
   `/kaggle/input/deepfire-wildfire-spread`.
3. Install this package in a cell:
   ```python
   !pip install -q git+https://github.com/jacobhm98/deepfire-stanford.git
   ```
4. Train — `root_path: kaggle` auto-detects the mount (no download):
   ```python
   from wildfire_spread.config import ExperimentConfig
   from wildfire_spread.training_loop import train

   config = ExperimentConfig.from_dict({
       "data": {"root_path": "kaggle", "batch_size": 8},
       "training": {"num_epochs": 5},
   })
   train(config=config)
   ```

---

## Model & training

- **Architecture** ([`model.py`](src/wildfire_spread/model.py)) — categorical
  channels are embedded per-feature and concatenated with the continuous
  channels, then passed through a U-Net-like residual encoder/decoder
  (after Huot et al. 2022, *Next Day Wildfire Spread*). Two `1×1` conv heads
  produce the `polygon` (spread logits) and `pm25` (regression) outputs. Channel
  counts are auto-detected from the data.
- **Multi-task loss** ([`training_loop.py`](src/wildfire_spread/training_loop.py))
  — `BCEWithLogitsLoss(pos_weight)` for spread + `MSELoss` for PM2.5, combined as
  `polygon_loss_weight·L_polygon + pm25_loss_weight·L_pm25`. `pos_weight: auto`
  computes the fire/no-fire imbalance from the training data.
- **Optimizer** — Adam (`learning_rate`, default `1e-4`), optional gradient
  accumulation and tiling (train on `tile_size` patches, evaluate via reassembly).
- **Metrics** — AUC-PR, precision/recall/F1/IoU and spread-only metrics for the
  polygon head; RMSE (µg/m³) for PM2.5.
- **Logging** — TensorBoard (`logs/run_<timestamp>`).

Key config knobs: `data.split_method` (`date` / `incident` / `none`),
`data.random_state` (reproducible splits), `data.enable_tiling` + `tile_size`,
`training.pos_weight`, `training.polygon_loss_weight` / `pm25_loss_weight`,
`training.num_epochs`, `training.device`.

---

## Repository structure

```
deepfire-stanford/
├── configs/train.yaml              # experiment config (data, model, training)
├── docs/DATASET.md                 # full dataset spec / feature reference
├── notebooks/kaggle_quickstart.ipynb
└── src/wildfire_spread/
    ├── data_source.py              # Kaggle source-of-truth resolver (mount / bulk download / local / gcs)
    ├── fetch_data.py               # `wildfire-fetch-data` bulk-download CLI
    ├── dataloader.py               # WildfireDataset + create_dataloaders
    ├── dataloader_util.py          # storage backends (Local / GCS)
    ├── feature_manifest.py         # channel order, normalization, categorical maps
    ├── model.py                    # multi-task CNN autoencoder
    ├── training_loop.py            # `wildfire-train`
    ├── inference.py                # `wildfire-evaluate`
    ├── config.py, manifest.py, tile_utils.py, …
    └── viz/                        # optional plotting + tiled reassembly ([viz] extra)
```

## How the dataset was built

The processed rasters are derived from public sources — USDA Forest Service
incident perimeters, NOAA HRRR, gridMET, LANDFIRE, and US Census population — by
the loaders in the upstream research repo (`ML_for_wildfire/dataloaders/`). Those
generation scripts require internal cloud access and are **not** included here;
this repo consumes the finished, published dataset. See
[`docs/DATASET.md`](docs/DATASET.md) for provenance and per-feature details.

## Citation & license

If you use this software or dataset, please cite the paper — see
[`CITATION.cff`](CITATION.cff). License: see [`LICENSE`](LICENSE).
