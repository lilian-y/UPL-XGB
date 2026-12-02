# UPL-XGB: uncertainty-guided, weakly supervised UAV soil prediction

This repository contains a **corrected research implementation** of a two-stage UAV multispectral soil-property prediction pipeline: a weakly supervised pixel-level MLP, MC-dropout uncertainty-ranked pixel retention, plot-level feature aggregation, and XGBoost regression.

> **Scientific provenance warning:** `archive/original_uploaded_script.py` is the user's unmodified uploaded code. `src/upl_xgb.py` contains fixes and evaluation changes. **No claim is made that running the corrected code reproduces the exact reported manuscript figures or tables.** Comparing results requires the original datasets, outer splits, software environment, and a complete rerun.

## What is implemented

- Plot-level outer training/test splits are read from a user-provided JSON; membership is validated to reject overlapping plots.
- Training-only brightness/contrast/noise augmentation, with no augmented validation/test plots.
- Pixel-level MLP trained with inherited plot labels, with early stopping and **deep-copied** best checkpoints.
- Batch normalization frozen during MC dropout; finite-data masks, exact lowest-uncertainty pixel count even with ties, and robust empty-data errors.
- Two evaluation modes:
  - `validation` (default): select both retention percentage and XGBoost hyperparameters using an inner held-out subset of outer **training plots**, refit on outer training, evaluate outer test once. This is the recommended mode for new experiments.
  - `exploratory`: evaluate all retention percentages on the outer test, for a descriptive sensitivity plot **only**. Choosing the best test R² afterward gives an optimistic estimate and must not be presented as an independent final test result.

**Important:** The inner validation strategy is a practical plot-disjoint holdout, not a fully nested cross-validation of every MLP/XGBoost configuration. MLP early-stopping plots within the build portion remain part of XGBoost's build set; outer test plots remain untouched. Small validation sets and repeated, partially dependent outer splits limit inferential claims. The `exploratory` mode uses `GridSearchCV` on XGBoost features extracted by a model already trained within the outer-training set; these folds are not fully independent of MLP training.

## Inputs

The script expects **local, privately held** inputs (none are included):

- A CSV with unique `tile_key` and target column (default `C_Stock_MgHa`).
- JSON with `{"splits": [{"run": 1, "seed": 1338, "train_keys": ["plot_001"], "test_keys": ["plot_090"]}, ...]}`. Real splits require sufficient plots and no overlap; the example is only structural.
- A raster directory containing `<tile_key>_soilMask.tif` for every referenced plot. It assumes the first five raster bands are **R, G, B, red-edge, NIR** and uses the raster validity mask and per-band masks. **Confirm actual band order and reflectance scaling for your sensor.** The RF soil/residue masks are inputs; RF mask generation is not included in this pipeline.

## Setup

```bash
python -m venv .venv
# Activate the virtual environment (platform-dependent)
pip install -r requirements.txt
```

## Run corrected, validation-selected evaluation

```bash
python src/upl_xgb.py --csv /path/to/soil_tile_means_with_OC.csv \
  --splits /path/to/soc_train_test_splits.json \
  --rasters /path/to/soil_mask_multi_nodata/soil_mask_multi_nodata \
  --target C_Stock_MgHa --mode validation --output outputs
```

For a **descriptive test-set sensitivity sweep** (not an unbiased selected test estimate), change to `--mode exploratory`.

For a different soil variable, change `--target` to its exact CSV column name. The default code processes one target at a time, not all four automatically.

## Outputs

- `outputs/run_<id>/evaluation.json`, `test_predictions.csv` (`validation` mode).
- `outputs/run_<id>/exploratory_test_sweep.csv`, `predictions_top*.csv` (`exploratory` mode).
- `outputs/<target>_<mode>_summary.csv` with individual-run scores. Do not regard repeated splits as independent statistical samples.

## Significant differences from the originally uploaded script

1. **Early-stopping checkpoint:** deep copy of `state_dict()`; old reference may have moved with continued training.
2. **Internal MLP validation:** randomized plot split, explicit reproducible seeds, plot membership checks.
3. **Retention/model selection:** new `validation` mode chooses on outer-training plots; original script sorted retention thresholds by outer-test R².
4. **XGBoost tuning:** new validation mode searches on a disjoint inner holdout, not cross-validation of fixed MLP features; old exploratory strategy available separately.
5. **IO and data quality:** auto-create output folders, check paths, valid pixels and numeric values, reject duplicate/overlapping plot IDs.
6. **Reproducibility:** explicit arguments, validation of configuration, single-threaded feature extraction, deterministic seed setup, tests and dependency list.
7. **Historical numerical settings retained by default:** weight decay `1e-5`, MC passes `10`, epochs `20`, 3 augmentation views, and the original XGBoost parameter grid. These may **not** correspond to other iterations or all manuscript runs; verify and preserve the version that actually generated each submitted result.

## Not included and limitations

- No actual labels, images, coordinates or field geometry are distributed. Check your dataset-sharing agreements before publishing any data or derived plot predictions.
- No proof that the original manuscript's results are reproduced. We have run local unit tests and synthetic-data smoke tests only.
- No separate component-wise four-way ablation, independent spatial/field validation, uncertainty calibration, or the other research diagnostic scripts unless added and verified separately.
- Carbon-stock construction and target independence must be checked against original sample metadata before making claims about it as a separate endpoint.
- Version bounds are supplied for installation; to reproduce paper results exactly, capture the exact environment from the historical runs.

## Citation and licensing

Add the manuscript DOI once assigned and check coauthor/institution agreements before attaching a software license. No license is supplied, so the repository is not automatically granted an open-source license.
