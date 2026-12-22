#!/usr/bin/env python
"""
classify.py — binary classification (SN Ia vs Non-SN Ia) of FPCA-fitted
Roman HLTDS light curves with a saved CatBoost model.

CatBoost is a gradient-boosting method that handles missing (null) features
natively, so light curves with unfitted bands can be classified as they are.

Pipeline position
-----------------
Run after lc_fitting: the input is the lc_fitting output for the chosen field,
output/fpca_features_<field>.csv, with one row per light curve (SNID,
<band>_Pk_Abs_Mag, <band>_Beta1, <band>_Beta2, Photoz). The model
(wide | deep | all) matching that field is read from
output/auxiliary/fpca_features_<field>.json, written by lc_fitting.

Options
-------
  --field      N_WIDE | S_WIDE | N_DEEP | S_DEEP | WIDE | DEEP | ALL
               field used in lc_fitting                       (default: ALL)
  --threshold  float               SN Ia if P_SNIa > threshold   (default: 0.5)

Usage
-----
  roman-scmf-classify                                  # field ALL, threshold 0.5
  roman-scmf-classify --field WIDE                     # field WIDE, threshold 0.5
  roman-scmf-classify --field WIDE --threshold 0.7     # field WIDE, threshold 0.7
  roman-scmf-classify --help                           # list options and defaults
"""
import json
import os

import numpy as np
import pandas as pd
import click
from catboost import CatBoostClassifier

FIT_DIR    = os.path.join(os.getcwd(), 'output')                                 # lc_fitting output (folder the command is run from)
AUX_DIR    = os.path.join(FIT_DIR, 'auxiliary')                                  # lc_fitting json
FIELDS     = ['N_WIDE', 'S_WIDE', 'N_DEEP', 'S_DEEP', 'WIDE', 'DEEP', 'ALL']
MODEL_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'models')   # package data
OUT_DIR    = FIT_DIR


@click.command(context_settings={'token_normalize_func': str.lower})   # option names case-insensitive
@click.option('--field', default='ALL', show_default=True, type=click.Choice(FIELDS, case_sensitive=False), help='field used in lc_fitting')
@click.option('--threshold', default=0.5, show_default=True, type=float, help='SN Ia probability threshold')
def classify(field, threshold):
    """
    Binary classification (SN Ia vs Non-SN Ia) of FPCA-fitted light curves
    with the saved model matching the field used in lc_fitting.
    \f
    Reads the lc_fitting output for the field (FIT_DIR/fpca_features_<field>.csv)
    and its model (AUX_DIR/fpca_features_<field>.json), loads the
    trained CatBoost model and its metadata for that field's model
    (wide | deep | all) from MODEL_ROOT/<model>/, predicts the SN Ia
    probability for every light curve, assigns SNIa when the probability is
    above the threshold, and saves the results.

    Parameters
    ----------
    field : str, optional
        Field used in lc_fitting: 'N_WIDE', 'S_WIDE', 'N_DEEP', 'S_DEEP',
        'WIDE', 'DEEP' or 'ALL'. Default 'ALL'.
    threshold : float, optional
        Light curves with P_SNIa > threshold are labelled 'SNIa',
        otherwise 'Non-SNIa'. Default 0.5.

    Returns
    -------
    None
        Writes OUT_DIR/classified_<field>_threshold_<threshold>.csv with columns:
        SNID      : light-curve ID
        P_SNIa    : predicted probability of being an SN Ia
        Best_Type : 'SNIa' if P_SNIa > threshold, else 'Non-SNIa'
    """
    # --- read lc_fitting output and the field / model it used ---
    field = field.upper()
    df    = pd.read_csv(os.path.join(FIT_DIR, f'fpca_features_{field}.csv'))
    info  = json.load(open(os.path.join(AUX_DIR, f'fpca_features_{field}.json')))
    model = info['model']                 # wide | deep | all

    # --- load trained model ---
    md = os.path.join(MODEL_ROOT, model)
    meta = json.load(open(f'{md}/metadata.json'))
    clf = CatBoostClassifier()
    clf.load_model(f'{md}/model.cbm')

    # --- classify ---
    X = df[meta['feature_cols']]
    p_ia = clf.predict_proba(X)[:, list(clf.classes_).index('SNIa')]
    out = pd.DataFrame({
        'SNID':      df['SNID'],
        'P_SNIa':    p_ia,
        'Best_Type': np.where(p_ia > threshold, 'SNIa', 'Non-SNIa'),
    })

    os.makedirs(OUT_DIR, exist_ok=True)
    out_csv = os.path.join(OUT_DIR, f'classified_{field}_threshold_{threshold}.csv')
    out.to_csv(out_csv, index=False)
    print(f"Field {field}: {len(out)} light curves classified, {(out['Best_Type'] == 'SNIa').sum()} SNIa (P_SNIa > {threshold}) -> {out_csv}")

if __name__ == '__main__':
    classify()
