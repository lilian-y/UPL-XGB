from __future__ import annotations
import os, math, json, random, warnings
from pathlib import Path
from typing import Dict, List, Tuple
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor
from joblib import Parallel, delayed


CSV_PATH = Path("soil_tile_means_with_OC.csv")
SPLITS_JSON = Path("soc_train_test_splits.json")
PATCH_DIR_SOILONLY = Path("soil_mask_multi_nodata/soil_mask_multi_nodata")

TARGET_COL = "C_Stock_MgHa"
BAND_INDEXES = [1, 2, 3, 4, 5]  # R, G, B, RE, NIR

# ----- augmentation controls (train-only for FCN) -----
AUG_REPEATS_PER_PATCH = 3         # how many extra augmented views per *training* patch
AUG_PHOT_PROB = 1.0               # probability to apply photometric jitter to an aug view
AUG_BRIGHT_RANGE = (0.90, 1.10)   # multiplicative brightness gain
AUG_CONTRAST_RANGE = (0.90, 1.10) # multiplicative contrast about global mean
AUG_NOISE_STD_FRAC = 0.003        # Gaussian noise std as fraction of robust band range

SEED = 1337
TRAIN_VAL_SPLIT = 0.8
MAX_TRAIN_PIXELS_PER_PATCH = 2000
BATCH_SIZE = 2048
EPOCHS = 20
LR = 1e-3
WEIGHT_DECAY = 1e-5
DROPOUT_P = 0.2
MC_DROPOUT_PASSES = 10

TOP_PIXEL_PCT_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
MIN_PIXELS_PER_PATCH = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
random.seed(SEED)


XGB_PARAM_GRID = {
    "n_estimators": [200, 300, 600],
    "max_depth": [3, 5],
    "learning_rate": [0.01, 0.05],  # remove 0.1 as it was less consistent
    "subsample": [0.8],             # 0.8 gave best R² more often
    "colsample_bytree": [0.7, 1.0],
}

def safe_name(s: str) -> str:
    # filesystem-safe folder/file stem
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(s))

def resolve_patch_path(tile_key: str) -> Path:
    p = PATCH_DIR_SOILONLY / f"{tile_key}_soilMask.tif"
    if not p.exists():
        raise FileNotFoundError(f"Missing soil-only raster for {tile_key}: {p}")
    return p

def spectral_indices(R, G, B, RE, NIR, eps=1e-8):
    return {
        "NDVI": (NIR - R) / (NIR + R + eps),
        "SAVI": (1.5 * (NIR - R)) / (NIR + R + 0.5),
        "BSI": ((R + B) - (NIR + G)) / ((R + B) + (NIR + G) + eps),
        "NRBI": (R - B) / (R + B + eps),
        "DI": R - G,
    }

def aggregate_features(feat_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
    agg = {}
    for k, v in feat_dict.items():
        v = v.astype(np.float64)
        agg[f"{k}_mean"] = float(np.nanmean(v))
        agg[f"{k}_std"] = float(np.nanstd(v))
        q = np.nanpercentile(v, [25, 50, 75])
        agg[f"{k}_q25"], agg[f"{k}_q50"], agg[f"{k}_q75"] = q
    return agg

def _apply_random_photometric(raw: np.ndarray, keep: np.ndarray, rng_local) -> np.ndarray:
    """
    Global brightness + contrast + additive Gaussian noise.
    Operates on the 5xHxW 'raw' array; 'keep' marks valid pixels.
    """
    out = raw.copy()
    valid = keep
    if valid.sum() == 0:
        return out

    # robust range across all bands over valid pixels (scales noise)
    v_all = np.concatenate([out[b][valid].ravel() for b in range(out.shape[0])])
    lo, hi = np.nanpercentile(v_all, [2, 98])
    rng_val = max(hi - lo, 1e-6)

    # sample aug params
    gain = rng_local.uniform(*AUG_BRIGHT_RANGE)
    contrast = rng_local.uniform(*AUG_CONTRAST_RANGE)
    mu = float(np.nanmean(v_all))

    # contrast around global mean, then brightness gain
    out = (out - mu) * contrast + mu
    out *= gain

    # additive sensor-like noise
    noise = rng_local.normal(loc=0.0, scale=AUG_NOISE_STD_FRAC * rng_val, size=out.shape)
    out = out + noise.astype(out.dtype)
    return out

def _pixels_from_raw(raw: np.ndarray, keep: np.ndarray, max_per_patch: int, rng_local) -> np.ndarray:
    X0 = bands_to_pixel_matrix(raw, keep)
    if X0.shape[0] > max_per_patch:
        idx = rng_local.choice(X0.shape[0], size=max_per_patch, replace=False)
        X0 = X0[idx]
    return X0

class SimpleFCNReg(nn.Module):
    def __init__(self, input_channels=5, hidden_sizes=[32, 16], dropout_prob=0.2):
        super().__init__()
        self.first_layer = nn.Sequential(
            nn.Linear(input_channels, hidden_sizes[0]),
            nn.BatchNorm1d(hidden_sizes[0]),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
        )
        self.fc_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_sizes[i], hidden_sizes[i+1]),
                nn.BatchNorm1d(hidden_sizes[i+1]),
                nn.ReLU(),
                nn.Dropout(dropout_prob),
            ) for i in range(len(hidden_sizes)-1)
        ])
        self.output_layer = nn.Linear(hidden_sizes[-1], 1)

    def forward(self, x, return_embedding=False):
        x = self.first_layer(x)
        for layer in self.fc_layers:
            x = layer(x)
        if return_embedding:
            return x
        return self.output_layer(x).squeeze(-1)

class PixelDataset(Dataset):
    def __init__(self, samples: List[Tuple[np.ndarray, float]]):
        self.X = np.concatenate([s[0] for s in samples], axis=0).astype(np.float32)
        self.y = np.concatenate(
            [np.full((s[0].shape[0],), s[1], dtype=np.float32) for s in samples], axis=0
        )
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


def load_patch_bands_and_mask(patch_path: Path):
    ds = rasterio.open(patch_path)
    raw = ds.read(indexes=BAND_INDEXES, out_dtype="float32")
    H, W = raw.shape[1:]
    try:
        keep = ds.dataset_mask() > 0
    except Exception:
        keep = np.ones((H, W), dtype=bool)
    return raw, keep

def bands_to_pixel_matrix(raw, keep):
    R, G, B, RE, NIR = raw
    return np.stack([R[keep], G[keep], B[keep], RE[keep], NIR[keep]], axis=1)

def sample_training_pixels(patch_keys, labels, max_per_patch=2000, seed=None):
    rng_local = np.random.default_rng(seed if seed is not None else SEED)
    samples = []
    for key in patch_keys:
        raw, keep = load_patch_bands_and_mask(resolve_patch_path(key))
        X0 = bands_to_pixel_matrix(raw, keep)
        if X0.shape[0] > max_per_patch:
            idx = rng_local.choice(X0.shape[0], size=max_per_patch, replace=False)
            X0 = X0[idx]
        samples.append((X0, labels[key]))
    return samples

@torch.no_grad()
def fcn_mc_dropout_maps(model: SimpleFCNReg, raw: np.ndarray, keep: np.ndarray,
                        T: int = 10, batch_size: int = 4096):
    H, W = raw.shape[1:]
    X = bands_to_pixel_matrix(raw, keep)
    X_t = torch.from_numpy(X).to(DEVICE)

    # Enable dropout, freeze BN
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.eval()

    preds_T, emb_norm = [], np.zeros(X.shape[0], dtype=np.float32)

    for t in range(T):
        y_pred_list, start = [], 0
        while start < X_t.shape[0]:
            xb = X_t[start:start+batch_size]
            emb = model(xb, return_embedding=True)
            if t == 0:
                emb_norm[start:start+batch_size] = torch.norm(emb, dim=1).cpu().numpy()
            yb = model.output_layer(emb).squeeze(-1)
            y_pred_list.append(yb.cpu().numpy())
            start += batch_size
        preds_T.append(np.concatenate(y_pred_list, axis=0))

    preds_T = np.stack(preds_T, axis=0)
    y_mean, y_std = preds_T.mean(0), preds_T.std(0)

    y_mean_img, y_std_img, emb_img = np.full((H, W), np.nan, dtype=np.float32), \
                                     np.full((H, W), np.nan, dtype=np.float32), \
                                     np.full((H, W), np.nan, dtype=np.float32)
    y_mean_img[keep], y_std_img[keep], emb_img[keep] = y_mean, y_std, emb_norm
    return y_mean_img, y_std_img, emb_img

def select_pixels_from_uncertainty(std_map, keep, top_pct, min_pixels):
    valid = keep & np.isfinite(std_map)
    N = valid.sum()
    if N == 0: return np.zeros_like(keep, dtype=bool)
    k = max(int(math.ceil(N * top_pct)), min_pixels)
    std_vals = std_map[valid]
    thresh = np.partition(std_vals, k-1)[k-1] if k < N else std_vals.max()
    sel = np.zeros_like(keep, dtype=bool)
    sel[valid] = std_vals <= thresh
    return sel

def sample_augmented_training_pixels(patch_keys, labels, max_per_patch=2000,
                                     aug_repeats=AUG_REPEATS_PER_PATCH,
                                     aug_prob=AUG_PHOT_PROB,
                                     seed=None):
    """
    For each training patch_key, produce 'aug_repeats' extra samples by
    applying random photometric jitter to the raw bands (with prob=aug_prob).
    """
    rng_local = np.random.default_rng(seed if seed is not None else SEED)
    out_samples = []
    for key in patch_keys:
        raw, keep = load_patch_bands_and_mask(resolve_patch_path(key))

        for _ in range(max(0, int(aug_repeats))):
            raw_aug = raw
            if rng_local.random() < aug_prob:
                raw_aug = _apply_random_photometric(raw, keep, rng_local)

            X_aug = _pixels_from_raw(raw_aug, keep, max_per_patch, rng_local)
            out_samples.append((X_aug.astype(np.float32), labels[key]))
    return out_samples

def features_for_patch(key: str, fcn: SimpleFCNReg, top_pixel_pct: float, cache: dict) -> Dict[str, float]:
    # lazy-load
    if key not in cache:
        raw, keep = load_patch_bands_and_mask(resolve_patch_path(key))
        cache[key] = (raw, keep)
    else:
        raw, keep = cache[key]

    with torch.no_grad():
        y_mean, y_std, emb = fcn_mc_dropout_maps(fcn, raw, keep, T=MC_DROPOUT_PASSES)

    sel = select_pixels_from_uncertainty(y_std, keep, top_pixel_pct, MIN_PIXELS_PER_PATCH)
    if sel.sum() < MIN_PIXELS_PER_PATCH // 2:
        sel = keep

    R, G, B, RE, NIR = raw
    Rv, Gv, Bv, REv, NIRv = R[sel], G[sel], B[sel], RE[sel], NIR[sel]

    idx = spectral_indices(Rv, Gv, Bv, REv, NIRv)
    raw_feats = {
        "R": Rv, "G": Gv, "B": Bv, "RE": REv, "NIR": NIRv,
        "FCN_pred_mean": y_mean[sel], "FCN_pred_std": y_std[sel], "FCN_emb_norm": emb[sel]
    }
    idx.update(raw_feats)

    return aggregate_features(idx)


def features_with_key(key, fcn, top_pixel_pct, cache):
    """Wrapper so that each feature dict also carries the tile_key."""
    feats = features_for_patch(key, fcn, top_pixel_pct, cache)
    feats["tile_key"] = key
    return feats

def run_for_target(target_col: str):
    df = pd.read_csv(CSV_PATH)
    if target_col not in df.columns:
        print(f"[SKIP] Target '{target_col}' not in CSV."); 
        return
    
    # Keep valid rows only
    df_t = df.dropna(subset=[target_col]).copy()
    y_all = df_t.set_index("tile_key")[target_col].to_dict()
    
    # Load CV splits
    data = json.loads(Path(SPLITS_JSON).read_text())
    runs = data["splits"]

    per_pct_results = {p: [] for p in TOP_PIXEL_PCT_GRID}

    for run in runs:
        run_id, seed = run["run"], run["seed"]
        train_keys = [k for k in run["train_keys"] if k in y_all]
        test_keys  = [k for k in run["test_keys"]  if k in y_all]

        print(f"\n=== [{target_col}] RUN {run_id} ===")
        print(f"Train patches: {len(train_keys)} | Test patches: {len(test_keys)}")

        # NEW (train-only augmentation)
        train_samples = sample_training_pixels(train_keys, y_all, MAX_TRAIN_PIXELS_PER_PATCH, seed)

        # split the *patch list* into train/val portions (same as before)
        val_split = int(len(train_samples) * TRAIN_VAL_SPLIT)
        base_train_samples = train_samples[:val_split]
        val_samples        = train_samples[val_split:]

        # figure out which patch_keys fed the training portion (same ordering)
        train_patch_keys_for_aug = train_keys[:val_split]  # aligns with base_train_samples order

        # add augmented views for TRAIN ONLY
        aug_samples = sample_augmented_training_pixels(
            train_patch_keys_for_aug, y_all,
            max_per_patch=MAX_TRAIN_PIXELS_PER_PATCH,
            aug_repeats=AUG_REPEATS_PER_PATCH,
            aug_prob=AUG_PHOT_PROB,
            seed=seed
        )

        # concatenate base + augmented samples for training
        all_train_samples = base_train_samples + aug_samples

        ds_train = PixelDataset(all_train_samples)
        ds_val   = PixelDataset(val_samples)
        dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True)
        dl_val   = DataLoader(ds_val,   batch_size=BATCH_SIZE, shuffle=False)


        fcn = SimpleFCNReg(input_channels=5, dropout_prob=DROPOUT_P).to(DEVICE)
        opt = torch.optim.AdamW(fcn.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        best_val, best_state, bad, patience = np.inf, None, 0, 5

        for epoch in range(EPOCHS):
            # --- training ---
            fcn.train(); tr_losses = []
            for xb, yb in dl_train:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                pred = fcn(xb)
                loss = F.mse_loss(pred, yb)
                loss.backward(); opt.step()
                tr_losses.append(loss.item())

            fcn.eval()
            with torch.no_grad():
                val_losses = [F.mse_loss(fcn(xb.to(DEVICE)), yb.to(DEVICE)).item() for xb, yb in dl_val]
            v = float(np.mean(val_losses)) if val_losses else np.inf

            print(f"Epoch {epoch+1}: train={np.mean(tr_losses):.4f} | val={v:.4f}")

            if v < best_val:
                best_val, best_state, bad = v, fcn.state_dict(), 0
            else:
                bad += 1
                if bad >= patience:
                    break

        if best_state: 
            fcn.load_state_dict(best_state)
        fcn.eval(); [p.requires_grad_(False) for p in fcn.parameters()]

        
        cache = {}  # optional cache if you want to reuse computed features

        # --- target-specific output root ---
        out_root = Path("final_run") / safe_name(target_col)
        out_root.mkdir(exist_ok=True, parents=True)

        for top_pixel_pct in TOP_PIXEL_PCT_GRID:
            out_dir = out_root / f"xgb_top{int(top_pixel_pct*100)}"
            out_dir.mkdir(exist_ok=True, parents=True)

            print(f"\n[{target_col} | run {run_id}] TOP_PIXEL_PCT={top_pixel_pct:.2f}")

            # parallel feature extraction
            feat_rows = Parallel(n_jobs=-1, prefer="threads")(
                delayed(features_with_key)(key, fcn, top_pixel_pct, cache)
                for key in (train_keys + test_keys)
            )
            feat_df = pd.DataFrame(feat_rows).set_index("tile_key")

            X_train, X_test = feat_df.loc[train_keys].values, feat_df.loc[test_keys].values
            y_train = df_t.set_index("tile_key").loc[train_keys, target_col].values
            y_test  = df_t.set_index("tile_key").loc[test_keys, target_col].values

            xgb = XGBRegressor(objective="reg:squarederror", random_state=SEED,
                               n_jobs=1, tree_method="hist")
            gs = GridSearchCV(xgb, XGB_PARAM_GRID, cv=3, scoring="r2", n_jobs=1)
            gs.fit(X_train, y_train)
            best = gs.best_estimator_
            print(f"Best XGB params: {gs.best_params_}")

            yhat = best.predict(X_test)
            r2 = r2_score(y_test, yhat)
            rmse = np.sqrt(mean_squared_error(y_test, yhat))
            print(f"[{target_col} | run {run_id} | top={top_pixel_pct:.2f}] "
                  f"R²={r2:.4f} | RMSE={rmse:.4f}")

            per_pct_results[top_pixel_pct].append({"run": run_id, "R2": r2, "RMSE": rmse})

            pd.DataFrame({"tile_key": test_keys, "y_true": y_test,
                          "y_pred": yhat, "run": run_id}) \
              .to_csv(out_dir / f"preds_run{run_id}.csv", index=False)

    grid_scores = []
    for p in TOP_PIXEL_PCT_GRID:
        res_df = pd.DataFrame(per_pct_results[p])
        if res_df.empty:
            continue

        grid_scores.append({
            "top_pixel_pct": p,
            "mean_R2": float(res_df["R2"].mean()),
            "mean_RMSE": float(res_df["RMSE"].mean())
        })

        # Save individual summary file for each p
        res_df.to_csv(out_root / f"summary_top{int(p*100)}.csv", index=False)

    # Save the full grid summary
    gs = pd.DataFrame(grid_scores).sort_values("mean_R2", ascending=False)
    gs.to_csv(f"run_7/{target_col}_top_pixel_pct_grid_summary_xgb.csv", index=False)

    print(f"\n=== {target_col}: TOP_PIXEL_PCT grid summary ===")
    print(gs)

def main():
    run_for_target(TARGET_COL)

if __name__ == "__main__":
    main()