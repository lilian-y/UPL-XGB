# Changes and validation

## Corrected implementation (`src/upl_xgb.py`)

- Added plot-level split validation and command-line configuration.
- Deep-copied the best MLP checkpoint and randomized plot-level MLP early-stopping partition.
- Added a **train-only selection** mode to select retention and XGBoost hyperparameters using only inner training/selection plots, followed by refit and one untouched outer test evaluation.
- Retained an explicitly marked **exploratory** test-set sweep for descriptive sensitivity plots.
- Enforced finite raster pixels and exact selected-pixel counts, including tied uncertainty values.
- Improved reproducibility and safe output writing.
- Removed redundant imports and global warning suppression; archived original unchanged.

## Validation performed

- Python compilation: succeeded.
- Five unit tests: passed.
- End-to-end **synthetic** raster + CSV + split smoke test: succeeded for validation mode; produced selection summary and predictions.
- **Not** rerun on original research data; results are not claimed to reproduce publication tables.

## Research limitations to resolve separately

- Verify data ownership, original soil-carbon stock calculations, correct spectral-band ordering, and exact manuscript configurations.
- The original and corrected workflows differ scientifically; never substitute newly generated metrics into the manuscript without an appropriately documented complete rerun.
- Outer split replicates are partly overlapping, not independent observations; small test sizes produce unstable R².
- No paired full component ablation and no independent external / leave-one-field-out validation are included in this single-script package.
