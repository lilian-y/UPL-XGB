import importlib.util
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

SPEC=importlib.util.spec_from_file_location('upl_xgb',Path(__file__).parents[1]/'src'/'upl_xgb.py')
import sys
MOD=importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name]=MOD
SPEC.loader.exec_module(MOD)


def test_select_exact_number_with_ties():
    std=np.zeros((4,5),dtype=float)
    valid=np.ones((4,5),dtype=bool)
    selected=MOD.select_lowest_uncertainty(std,valid,0.1,3)
    assert selected.sum()==3


def test_select_no_valid():
    with pytest.raises(ValueError):
        MOD.select_lowest_uncertainty(np.zeros((2,2)),np.zeros((2,2),bool),.2,1)


def test_aggregation_is_finite():
    f=MOD.aggregate({'x':np.array([1.,2.,3.])})
    assert f['x_q50']==2.
    assert len(f)==5


def test_data_validation_rejects_split_overlap(tmp_path):
    (tmp_path/'rasters').mkdir()
    keys=[f'plot{i:02d}' for i in range(20)]
    pd.DataFrame({'tile_key':keys,'C_Stock_MgHa':np.arange(20,dtype=float)}).to_csv(tmp_path/'labels.csv',index=False)
    (tmp_path/'split.json').write_text(json.dumps({'splits':[{'run':1,'seed':1,'train_keys':keys[:18], 'test_keys':keys[17:]}]}))
    cfg=MOD.Config(tmp_path/'labels.csv',tmp_path/'split.json',tmp_path/'rasters',tmp_path/'output')
    with pytest.raises(ValueError,match='leakage'):
        MOD.load_data(cfg)


def test_train_validation_disjoint():
    keys=[f'p{i}' for i in range(81)]
    a,b=MOD.train_validation_split(keys,42)
    assert set(a).isdisjoint(b)
    assert set(a)|set(b)==set(keys)
    assert MOD.train_validation_split(keys,42)==(a,b)
