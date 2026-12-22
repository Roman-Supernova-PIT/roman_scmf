#!/usr/bin/env python
"""
model_save.py — trains and saves the CatBoost SN Ia vs Non-SN Ia classifiers
used by classify.py, trained on FPCA-fitted simulated (Sundial) Roman HLTDS light curves.

Each model is trained on training light curves, using only the
features of its bands:
  wide : R Z Y J H
  deep : Z Y J H F
  all  : R Z Y J H F

Options
-------
  --training-data   fitted training light curves (with Type column)    (required)
  --field       wide | deep | all                                  (default: all)

Outputs
-------
  data/models/<field>/model.cbm       trained CatBoost model
  data/models/<field>/metadata.json   bands, feature columns, number of training
                                 light curves and CatBoost parameters
  (models are saved in the package's data/models/ folder, where classify.py reads them;
   install with pip install -e . to retrain)

Usage
-----
  roman-scmf-train --training-data /path/to/training_data                 # all (default)
  roman-scmf-train --training-data /path/to/training_data --field wide
  roman-scmf-train --training-data /path/to/training_data --field deep
"""
import json
import os

import numpy as np
import pandas as pd
import click
from catboost import CatBoostClassifier

MODEL_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'models')   # package data
FIELD_BANDS = {
    'wide': ['R', 'Z', 'Y', 'J', 'H'],
    'deep': ['Z', 'Y', 'J', 'H', 'F'],
    'all':  ['R', 'Z', 'Y', 'J', 'H', 'F'],
}
BASE_FEATS = ['Pk_Abs_Mag', 'Beta1', 'Beta2']
PARAMS = {'depth': 8, 'random_seed': 42}


@click.command(context_settings={'token_normalize_func': str.lower})   # option names case-insensitive
@click.option('--training-data', required=True, type=click.Path(exists=True, dir_okay=False),
              help='fitted training light curves')
@click.option('--field', default='all', show_default=True, type=click.Choice(list(FIELD_BANDS), case_sensitive=False), help='field')
def train(training_data, field):
    """
    Train and save a CatBoost SN Ia classifier for one field.
    
    Parameters
    ----------
    training_data : str
        CSV of fitted training light curves, one row per light curve, with
        <band>_Pk_Abs_Mag, <band>_Beta1, <band>_Beta2, Photoz and Type.
    field : str, optional
        'wide', 'deep' or 'all': which bands' features the model uses.
        Default 'all'.

    Returns
    -------
    None
        Writes MODEL_ROOT/<field>/model.cbm and MODEL_ROOT/<field>/metadata.json.
    """
    field = field.lower()
    d = pd.read_csv(training_data)
    y = np.where(d['Type'] == 'SNIa', 'SNIa', 'Non-SNIa')

    bands = FIELD_BANDS[field]
    cols = [f"{b}_{feat}" for b in bands for feat in BASE_FEATS] + ['Photoz']

    clf = CatBoostClassifier(verbose=False, **PARAMS)
    clf.fit(d[cols], y)

    out = os.path.join(MODEL_ROOT, field)
    os.makedirs(out, exist_ok=True)
    clf.save_model(f'{out}/model.cbm')

    meta = {
        'bands': bands,
        'feature_cols': cols,
        'n_train': len(d),
        'params': PARAMS,
    }
    json.dump(meta, open(f'{out}/metadata.json', 'w'), indent=2)

    print(f"{field}: trained on {len(d)} light curves, saved -> {out}/model.cbm")


if __name__ == '__main__':
    train()
