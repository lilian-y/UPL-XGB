"""UPL-XGB research implementation.

Two evaluation modes:
  validation: choose pixel retention and XGBoost hyperparameters using a
              held-out portion of OUTER TRAINING plots; evaluate outer test ONCE.
  exploratory: generate a retention sensitivity curve against the outer test;
               do NOT interpret the best tested threshold as unbiased test R².

This is a corrected implementation, NOT a claim to recreate reported manuscript
numbers. See README and archive/original_uploaded_script.py.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid
from torch.utils.data import DataLoader, Dataset
from xgboost import XGBRegressor

BANDS = (1, 2, 3, 4, 5)  # assumed R, G, B, RE, NIR: verify actual band ordering!
RETENTION_GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
XGB_GRID = {
    'n_estimators': (200, 300, 600),
    'max_depth': (3, 5),
    'learning_rate': (0.01, 0.05),
    'subsample': (0.8,),
    'colsample_bytree': (0.7, 1.0),
}


@dataclass
class Config:
    csv: Path
    splits: Path
    rasters: Path
    output: Path
    target: str = 'C_Stock_MgHa'
    mode: str = 'validation'
    seed: int = 1337
    max_pixels_per_plot: int = 2000
    batch_size: int = 2048
    epochs: int = 20
    patience: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-5
    dropout: float = 0.2
    mc_passes: int = 10
    augment_views: int = 3
    min_pixels: int = 10
    device: str = 'auto'


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_for(cfg: Config) -> torch.device:
    if cfg.device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(cfg.device)


def load_data(cfg: Config):
    if not cfg.csv.is_file() or not cfg.splits.is_file() or not cfg.rasters.is_dir():
        raise FileNotFoundError('Missing CSV, JSON splits, or raster directory; see README.')
    df = pd.read_csv(cfg.csv)
    for column in ('tile_key', cfg.target):
        if column not in df.columns:
            raise ValueError(f'Missing required CSV column: {column}')
    df = df.dropna(subset=[cfg.target]).copy()
    if df['tile_key'].isna().any() or df['tile_key'].duplicated().any():
        raise ValueError('tile_key must be present and unique')
    labels = {str(k): float(v) for k, v in zip(df['tile_key'], df[cfg.target])}
    splits = json.loads(cfg.splits.read_text(encoding='utf-8'))['splits']
    if not splits:
        raise ValueError('No splits in JSON')
    seen_runs = set()
    for split in splits:
        run_id = split['run']
        if run_id in seen_runs:
            raise ValueError(f'Duplicate run: {run_id}')
        seen_runs.add(run_id)
        train, test = list(map(str, split['train_keys'])), list(map(str, split['test_keys']))
        if len(set(train)) != len(train) or len(set(test)) != len(test):
            raise ValueError(f'Duplicate plot key in run {run_id}')
        if set(train) & set(test):
            raise ValueError(f'Train/test plot leakage in run {run_id}')
        unknown = (set(train) | set(test)) - labels.keys()
        if unknown:
            raise ValueError(f'Run {run_id} has plots without valid labels: {sorted(unknown)[:5]}')
        if len(train) < 15 or len(test) < 2:
            raise ValueError(f'Run {run_id} too small for reliable splitting/scoring')
    return labels, splits


def load_raster(key: str, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    # Reject traversal in tile IDs; use only flat filenames in raster directory.
    if Path(key).name != key or key in ('.', '..'):
        raise ValueError(f'Unsafe tile key: {key}')
    path = cfg.rasters / f'{key}_soilMask.tif'
    with rasterio.open(path) as ds:
        if ds.count < 5:
            raise ValueError(f'{path} contains fewer than five bands')
        raw = ds.read(indexes=BANDS, out_dtype='float32')
        valid = ds.dataset_mask() > 0
        for i in BANDS:
            valid &= ds.read_masks(i) > 0
    valid &= np.all(np.isfinite(raw), axis=0)
    if not valid.any():
        raise ValueError(f'{path} contains no valid pixels')
    return raw, valid


def pixel_matrix(raw: np.ndarray, valid: np.ndarray) -> np.ndarray:
    return raw[:, valid].T.copy().astype('float32')


def indices(x: np.ndarray) -> dict[str, np.ndarray]:
    r, g, b, re, nir = x.T
    eps = 1e-8
    return {
        'NDVI': (nir-r)/(nir+r+eps),
        'SAVI': 1.5*(nir-r)/(nir+r+0.5),
        'BSI': ((r+b)-(nir+g))/((r+b)+(nir+g)+eps),
        'NRBI': (r-b)/(r+b+eps),
        'DI': r-g,
    }


def aggregate(features: dict[str, np.ndarray]) -> dict[str, float]:
    result = {}
    for name, values in features.items():
        v = np.asarray(values, dtype=np.float64)
        if v.size == 0 or not np.isfinite(v).all():
            raise ValueError(f'Empty or nonfinite feature: {name}')
        result[f'{name}_mean'] = float(v.mean())
        result[f'{name}_std'] = float(v.std())
        q25, q50, q75 = np.percentile(v, (25,50,75))
        result[f'{name}_q25'] = float(q25)
        result[f'{name}_q50'] = float(q50)
        result[f'{name}_q75'] = float(q75)
    return result


def select_lowest_uncertainty(std: np.ndarray, valid: np.ndarray, fraction: float, min_pixels: int) -> np.ndarray:
    finite = valid & np.isfinite(std)
    count = int(finite.sum())
    if count == 0:
        raise ValueError('No eligible pixels for selection')
    k = min(count, max(math.ceil(count * fraction), min_pixels))
    # Use exactly k pixels, even when uncertainty values tie.
    flat_positions = np.flatnonzero(finite)
    selected_positions = flat_positions[np.argpartition(std.flat[flat_positions], k - 1)[:k]]
    result = np.zeros_like(valid, dtype=bool)
    result.flat[selected_positions] = True
    return result


def augment(raw: np.ndarray, valid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # Preserve original augmentations: one global gain, contrast, and noise range.
    values = raw[:,valid].ravel()
    low, high = np.percentile(values, (2,98))
    noise_scale = 0.003 * max(float(high-low), 1e-6)
    mean = float(np.mean(values))
    contrast = rng.uniform(0.9,1.1)
    gain = rng.uniform(0.9,1.1)
    changed = (raw - mean)*contrast + mean
    changed = changed*gain + rng.normal(0.0,noise_scale,size=raw.shape)
    return changed.astype('float32')


class PixelDataset(Dataset):
    def __init__(self, groups: list[tuple[np.ndarray, float]]):
        if not groups:
            raise ValueError('Empty pixel dataset')
        self.x = np.concatenate([g[0] for g in groups]).astype('float32')
        self.y = np.concatenate([np.full(len(g[0]), g[1], dtype='float32') for g in groups])
        if len(self.x) == 0:
            raise ValueError('No training pixels')

    def __len__(self):
        return len(self.x)

    def __getitem__(self, item):
        return self.x[item], self.y[item]


class PixelMLP(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(5,32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32,16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(16,1)

    def forward(self, x: torch.Tensor, embedding=False):
        features = self.layers(x)
        return features if embedding else self.head(features).squeeze(-1)


def groups_for(keys, labels, cfg: Config, rng: np.random.Generator, augmentation=False):
    groups = []
    for key in keys:
        raw, valid = load_raster(key,cfg)
        views = 1 + (cfg.augment_views if augmentation else 0)
        for view in range(views):
            bands = raw if view == 0 else augment(raw, valid, rng)
            pixels = pixel_matrix(bands,valid)
            if len(pixels) > cfg.max_pixels_per_plot:
                pixels = pixels[rng.choice(len(pixels),cfg.max_pixels_per_plot,replace=False)]
            groups.append((pixels,labels[key]))
    return groups


def train_mlp(train_keys, labels, cfg: Config, seed: int):
    """All training/early-stop plot keys come from outer training only."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    keys = list(train_keys)
    rng.shuffle(keys)
    n_val = max(2, round(len(keys)*0.2))
    if len(keys)-n_val < 2:
        raise ValueError('Too few plots for MLP training')
    mlp_train, mlp_early = keys[:-n_val], keys[-n_val:]
    train_set = PixelDataset(groups_for(mlp_train,labels,cfg,rng,augmentation=True))
    early_set = PixelDataset(groups_for(mlp_early,labels,cfg,rng))
    loader = DataLoader(train_set,batch_size=cfg.batch_size,shuffle=True)
    early_loader = DataLoader(early_set,batch_size=cfg.batch_size,shuffle=False)
    device = device_for(cfg)
    model = PixelMLP(cfg.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    best_loss, best_state, stale = np.inf, None, 0
    for epoch in range(cfg.epochs):
        model.train()
        for x,y in loader:
            x,y = x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x),y)
            loss.backward()
            optimizer.step()
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for x,y in early_loader:
                x,y = x.to(device),y.to(device)
                loss = nn.functional.mse_loss(model(x),y,reduction='sum')
                total += float(loss.item())
                n += len(y)
        score = total/n
        if score < best_loss:
            best_loss, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    if best_state is None:
        raise RuntimeError('No valid MLP checkpoint')
    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict_maps(model: PixelMLP, raw: np.ndarray, valid: np.ndarray, cfg: Config):
    device = device_for(cfg)
    pixels = pixel_matrix(raw,valid)
    x = torch.as_tensor(pixels,device=device)
    # Enable MC-dropout; leave batch normalization in eval mode.
    model.train()
    for module in model.modules():
        if isinstance(module,nn.BatchNorm1d):
            module.eval()
    draws = []
    embedding_norms = None
    for t in range(cfg.mc_passes):
        preds, norms = [], []
        for start in range(0,len(x),4096):
            embs = model(x[start:start+4096],embedding=True)
            preds.append(model.head(embs).squeeze(-1).cpu().numpy())
            if t == 0:
                norms.append(torch.linalg.vector_norm(embs,dim=1).cpu().numpy())
        draws.append(np.concatenate(preds))
        if t == 0:
            embedding_norms = np.concatenate(norms)
    draw_array = np.stack(draws)
    shape = valid.shape
    out = []
    for values in (draw_array.mean(axis=0),draw_array.std(axis=0),embedding_norms):
        img = np.full(shape,np.nan,dtype='float32')
        img[valid] = values
        out.append(img)
    model.eval()
    return tuple(out)


def plot_features(key,model,cfg:Config, fraction:float):
    raw,valid = load_raster(key,cfg)
    mean,std,emb = predict_maps(model,raw,valid,cfg)
    selected = select_lowest_uncertainty(std,valid,fraction,cfg.min_pixels)
    pixels = pixel_matrix(raw,selected)
    feat = {name:pixels[:,i] for i,name in enumerate(('R','G','B','RE','NIR'))}
    feat.update(indices(pixels))
    feat.update({'FCN_pred_mean':mean[selected], 'FCN_pred_std':std[selected], 'FCN_emb_norm':emb[selected]})
    return aggregate(feat)


def matrix(keys,model,cfg,fraction):
    # Sequential extraction avoids concurrent mutations of a shared cache/model.
    return pd.DataFrame([plot_features(k,model,cfg,fraction) for k in keys],index=keys)


def create_xgb(params:dict,seed:int):
    return XGBRegressor(objective='reg:squarederror',tree_method='hist',random_state=seed,n_jobs=1,**params)


def score(y,pred):
    return {'r2':float(r2_score(y,pred)), 'rmse':float(np.sqrt(mean_squared_error(y,pred)))}


def train_validation_split(keys:list[str],seed:int):
    rng=np.random.default_rng(seed)
    shuffled=list(keys)
    rng.shuffle(shuffled)
    n_val=max(3,round(0.2*len(shuffled)))
    return shuffled[:-n_val],shuffled[-n_val:]


def evaluate_run(run,labels,cfg:Config):
    run_id, seed = run['run'], int(run['seed'])
    train_keys = list(map(str,run['train_keys']))
    test_keys = list(map(str,run['test_keys']))
    run_dir = cfg.output / f'run_{run_id}'
    run_dir.mkdir(parents=True,exist_ok=True)
    ytrain = np.asarray([labels[k] for k in train_keys])
    ytest = np.asarray([labels[k] for k in test_keys])

    if cfg.mode == 'exploratory':
        model = train_mlp(train_keys,labels,cfg,seed)
        rows=[]
        # Caveat: XGB inner folds share an already-fitted MLP feature extractor.
        from sklearn.model_selection import GridSearchCV
        for fraction in RETENTION_GRID:
            Xtrain=matrix(train_keys,model,cfg,fraction)
            Xtest=matrix(test_keys,model,cfg,fraction)
            search=GridSearchCV(create_xgb({},seed),XGB_GRID,cv=3,scoring='r2',n_jobs=1)
            search.fit(Xtrain,ytrain)
            preds=search.best_estimator_.predict(Xtest)
            metrics=score(ytest,preds)
            rows.append({'run':run_id,'retained_fraction':fraction,**metrics,'best_params':json.dumps(search.best_params_)})
            pd.DataFrame({'tile_key':test_keys,'observed':ytest,'predicted':preds}).to_csv(run_dir / f'predictions_top{int(fraction*100)}.csv',index=False)
        pd.DataFrame(rows).to_csv(run_dir/'exploratory_test_sweep.csv',index=False)
        return rows

    # VALIDATION MODE: selection set never enters MLP fitting or XGB training.
    build_keys,select_keys=train_validation_split(train_keys,seed+12345)
    if len(build_keys)<15:
        raise ValueError('Not enough outer training plots for inner validation')
    selection_mlp=train_mlp(build_keys,labels,cfg,seed+200)
    ybuild=np.asarray([labels[k] for k in build_keys])
    yselect=np.asarray([labels[k] for k in select_keys])
    selection_scores=[]
    for fraction in RETENTION_GRID:
        Xbuild=matrix(build_keys,selection_mlp,cfg,fraction)
        Xselect=matrix(select_keys,selection_mlp,cfg,fraction)
        for params in ParameterGrid(XGB_GRID):
            model=create_xgb(params,seed)
            model.fit(Xbuild,ybuild)
            pred=model.predict(Xselect)
            metrics=score(yselect,pred)
            selection_scores.append({'retained_fraction':fraction,'params':params,**metrics})
    # One train-only selection of both fraction and model hyperparameters.
    winning=max(selection_scores,key=lambda r:(r['r2'],-r['rmse']))
    # Refit on outer training plots; untouched outer test evaluated only once.
    final_mlp=train_mlp(train_keys,labels,cfg,seed+300)
    Xtrain=matrix(train_keys,final_mlp,cfg,winning['retained_fraction'])
    Xtest=matrix(test_keys,final_mlp,cfg,winning['retained_fraction'])
    final_xgb=create_xgb(winning['params'],seed)
    final_xgb.fit(Xtrain,ytrain)
    preds=final_xgb.predict(Xtest)
    metrics=score(ytest,preds)
    result={'run':run_id,'selected_fraction':winning['retained_fraction'],
            'selection_r2':winning['r2'],'selection_rmse':winning['rmse'],
            'best_params':winning['params'],**metrics}
    (run_dir/'evaluation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    pd.DataFrame({'tile_key':test_keys,'observed':ytest,'predicted':preds}).to_csv(run_dir/'test_predictions.csv',index=False)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',type=Path,required=True,help='Soil plot labels and tile_key')
    p.add_argument('--splits',type=Path,required=True,help='JSON with plot-level outer splits')
    p.add_argument('--rasters',type=Path,required=True,help='Directory containing *_soilMask.tif')
    p.add_argument('--output',type=Path,default=Path('outputs'))
    p.add_argument('--target',default='C_Stock_MgHa')
    p.add_argument('--mode',choices=('validation','exploratory'),default='validation')
    p.add_argument('--seed',type=int,default=1337)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--mc-passes',type=int,default=10)
    p.add_argument('--augment-views',type=int,default=3)
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    args=p.parse_args()
    cfg=Config(csv=args.csv,splits=args.splits,rasters=args.rasters,output=args.output,
               target=args.target,mode=args.mode,seed=args.seed,epochs=args.epochs,
               mc_passes=args.mc_passes,augment_views=args.augment_views,device=args.device)
    if cfg.mc_passes < 2 or cfg.epochs < 1:
        p.error('mc-passes must be >= 2 and epochs >= 1')
    labels,splits=load_data(cfg)
    cfg.output.mkdir(parents=True,exist_ok=True)
    results=[]
    for run in splits:
        print(f'Processing run {run["run"]} ({cfg.mode})',flush=True)
        value=evaluate_run(run,labels,cfg)
        results.extend(value if isinstance(value,list) else [value])
    pd.DataFrame(results).to_csv(cfg.output/f'{cfg.target}_{cfg.mode}_summary.csv',index=False)
    print(pd.DataFrame(results).to_string(index=False))
    if cfg.mode=='exploratory':
        print('WARNING: Do not select the largest test R² and call it unbiased final performance.')


if __name__=='__main__':
    main()
