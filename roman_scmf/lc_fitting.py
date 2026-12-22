#!/usr/bin/env python
"""
lc_fitting.py — FPCA fitting of Roman HLTDS light curves.

Reads HEAD/PHOT FITS files, fits the FPCA model (fpca_model.py) to each
band of every light curve, converts the fits to one row per light curve, and
converts peak apparent magnitudes to absolute magnitudes.

Options
-------
  --lc-dir        folder with the HEAD/PHOT FITS files            (required)
  --field         N_WIDE | S_WIDE | N_DEEP | S_DEEP | WIDE | DEEP | ALL
                  -> fit all bands of this field                   (default: ALL)
                    N_WIDE, S_WIDE : bands R Z Y J H   (wide model)
                    WIDE           : N_WIDE + S_WIDE, bands R Z Y J H (wide model)
                    N_DEEP, S_DEEP : bands Z Y J H F   (deep model)
                    DEEP           : N_DEEP + S_DEEP, bands Z Y J H F (deep model)
                    ALL            : all four fields, bands R Z Y J H F (all model)
  --n-comp        number of FPCA components the lc is fitted to   (default: 2)
  --mjd-min       keep only observations with MJD >= mjd-min      (default: no cut)
  --mjd-max       keep only observations with MJD <= mjd-max      (default: no cut)
                  use --mjd-min and --mjd-max to select the core survey only
  --max-objects   fit only the first N light curves (for tests)   (default: all)

Outputs
-------
Written to output/ in the folder the command is run from (created if it does not exist).
Each file name ends with the chosen field, for example:
  --field WIDE  ->  fpca_features_WIDE.csv
  no --field    ->  fpca_features_ALL.csv

  output/
    fpca_features_<field>.csv    one row per light curve            (<band>_Pk_Abs_Mag = peak absolute mag;
                                                                     input for classify.py)
  output/auxiliary/
    fpca_long_<field>.csv        one row per light curve and band   (Pk_App_Mag = peak apparent mag)
    fpca_wide_<field>.csv        one row per light curve            (<band>_Pk_App_Mag)
    fpca_features_<field>.json   model based on field (wide | deep | all), so classify.py
                                 picks the matching model automatically

HEAD/PHOT files are searched in --lc-dir and all its subfolders (.FITS or
.FITS.gz; one pair per object). Missing FIELD is filled with NaN (no field cut
then), and SNID may be text or an integer.

The FPCA template (data/eigen_val.txt) is installed with the package.

Usage
-----
  roman-scmf-fit --lc-dir /path/to/lc_dir                    # all fields (default)
  roman-scmf-fit --lc-dir /path/to/lc_dir --field WIDE           # N_WIDE + S_WIDE
  roman-scmf-fit --lc-dir /path/to/lc_dir --field S_DEEP         # one field
  roman-scmf-fit --lc-dir /path/to/lc_dir --field N_WIDE --n-comp 3  # 3 FPCA components
  roman-scmf-fit --lc-dir /path/to/lc_dir --mjd-min 61927 --mjd-max 62672   # all fields, core only
  roman-scmf-fit --lc-dir /path/to/lc_dir --field DEEP --max-objects 10     # quick test
"""

import glob
import json
import os

import click
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table

try:
    from .fpca_model import load_eigen, mpfit_run_flux      # installed, or run with python -m
except ImportError:
    from fpca_model import load_eigen, mpfit_run_flux       # run as python roman_scmf/lc_fitting.py

import warnings
warnings.filterwarnings("ignore")

DATA_DIR     = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')   # package data
EIGEN_FILE   = os.path.join(DATA_DIR, 'eigen_val.txt')     # FPCA template and principal components
HEAD_PATTERN = '*HEAD.FITS*'
COSMO        = FlatLambdaCDM(H0=70, Om0=0.3)               # for absolute magnitudes

OUT_DIR      = os.path.join(os.getcwd(), 'output')          # in the folder the command is run from; created if needed
AUX_DIR      = os.path.join(OUT_DIR, 'auxiliary')          # long/wide fits and json

MODEL_BANDS = {
    'wide': ['R', 'Z', 'Y', 'J', 'H'],
    'deep': ['Z', 'Y', 'J', 'H', 'F'],
    'all':  ['R', 'Z', 'Y', 'J', 'H', 'F'],
}
FIELDS = {                                         # --field -> (field names kept, model)
    'N_WIDE': (['N_WIDE'], 'wide'),                # short FIELD names (S_DEEP+DEEP-PRISM -> S_DEEP)
    'S_WIDE': (['S_WIDE'], 'wide'),
    'N_DEEP': (['N_DEEP'], 'deep'),
    'S_DEEP': (['S_DEEP'], 'deep'),
    'WIDE':   (['N_WIDE', 'S_WIDE'], 'wide'),
    'DEEP':   (['N_DEEP', 'S_DEEP'], 'deep'),
    'ALL':    (['N_WIDE', 'S_WIDE', 'N_DEEP', 'S_DEEP'], 'all'),
}


def get_file_pairs(lc_dir, head_pattern):
    """
    Find the HEAD files and their matching PHOT files.

    Searches lc_dir and all its subfolders. Each object gets one HEAD and
    one PHOT file: if both X_HEAD.FITS and X_HEAD.FITS.gz exist, the first
    is kept; objects without both a HEAD and a PHOT file are skipped.

    Parameters
    ----------
    lc_dir : str
        Folder with the light-curve (HEAD/PHOT FITS) files.
    head_pattern : str
        Glob pattern for the HEAD files (e.g. '*HEAD.FITS*').

    Returns
    -------
    list of (str, str)
        (HEAD file, PHOT file) pairs, sorted by object name.
    """
    folder = os.path.expanduser(lc_dir)
    head_files = sorted(glob.glob(os.path.join(folder, '**', head_pattern), recursive=True))
    phot_files = sorted(glob.glob(os.path.join(folder, '**', head_pattern.replace('HEAD', 'PHOT')), recursive=True))

    # one HEAD and one PHOT per object (e.g. X_HEAD.FITS and X_HEAD.FITS.gz -> keep the first)
    heads, phots = {}, {}
    for h in head_files:
        heads.setdefault(h.split('_HEAD.FITS')[0], h)
    for p in phot_files:
        phots.setdefault(p.split('_PHOT.FITS')[0], p)
    return [(heads[k], phots[k]) for k in sorted(heads) if k in phots]


def fit_band(t_obs, mag_obs, mag_err, redshift, t_peak_init, peak_window, imod0, imods):
    """
    Fit the FPCA model to one band.

    The fit starts from peak time = t_peak_init, peak magnitude = highest brightness observed, betas = 0. The peak time is bounded to
    t_peak_init +/- peak_window * (1 + z).

    Parameters
    ----------
    t_obs, mag_obs, mag_err : ndarray
        Observation times (MJD), magnitudes and uncertainties for this band.
    redshift : float
        Redshift of the object.
    t_peak_init : float
        Starting guess for the peak time (MJD): time of the brightest point
        for the first band, fitted peak time of the first band otherwise.
    peak_window : float
        Peak time is bounded to t_peak_init +/- peak_window * (1 + z),
        in rest-frame days (10 for the first band, 7 for the others).
    imod0, imods :
        Template and eigenfunction interpolators (from load_eigen).

    Returns
    -------
    params : ndarray
        Best-fit parameters [t_peak, mag_peak, beta_1, ..., beta_N].
    errors : ndarray
        Their 1-sigma uncertainties.
    chi : float
        Chi-square of the fit (10000.0 if the fit failed).
    dof : int
        Degrees of freedom (0 if the fit failed).
    """
    min_point = len(imods) + 3                     # n_comp + 3 observations needed
    ini_params = np.array([t_peak_init, np.min(mag_obs), *np.zeros(len(imods))])
    return mpfit_run_flux(t_obs, mag_obs, mag_err, ini_params,
                           t_peak_init - peak_window * (1 + redshift),
                           t_peak_init + peak_window * (1 + redshift),
                           redshift, imod0, imods, min_point)

    

def fit_all(file_pairs, bands, imod0, imods, mjd_min=None, mjd_max=None, allowed_fields=None, max_objects=None):
    """
    Fit the FPCA model to every band of every light curve.

    Bands with at least n_comp + 3 points are fitted, best-sampled band
    first. The first band sets the peak time used as the starting point for
    the other bands; if the first band fails, the light curve is skipped.

    Parameters
    ----------
    file_pairs : list of (str, str)
        (HEAD file, PHOT file) pairs (from get_file_pairs).
    bands : list of str
        Bands to fit (from MODEL_BANDS).
    imod0, imods :
        Eigenfunction interpolators (from load_eigen).
    mjd_min, mjd_max : float or None, optional
        Keep only observations with mjd_min <= MJD <= mjd_max
        (e.g. to drop pilot visits). None = no cut. Default None.
    allowed_fields : list of str or None, optional
        Keep only observations from these  field names,
        e.g. ['N_DEEP', 'S_DEEP']. None = all fields. Default None.
        Ignored if the PHOT files have no FIELD column.
    max_objects : int or None, optional
        Fit only the first max_objects light curves (for quick tests).
        None = all. Default None.

    Returns
    -------
    pandas.DataFrame
        One row per light curve and band: SNID, Field (NaN if no FIELD
        column), Band, Photoz,
        Pk_App_Mag, Beta1..N, Pk_Time, their errors 
    """
    n_comp, n_par = len(imods), len(imods) + 2
    min_point = n_comp + 3                           # observations per band needed to fit
    beta_names = [f'Beta{k+1}' for k in range(n_comp)]

    total_snids = set()
    for hf, pf in file_pairs:
        total_snids.update((x.decode() if isinstance(x, bytes) else str(x)).strip() for x in Table.read(hf, hdu=1)['SNID'])
    total_count = len(total_snids) if max_objects is None else max_objects
    milestone = max(1, total_count // 100)
    print(f"Light curves to fit: {total_count}")

    rows = []
    global_ii = 0

    for hf, pf in file_pairs:
        if global_ii >= total_count:
            break

        head_t = Table.read(hf, hdu=1)
        head_cols = ['SNID', 'REDSHIFT_HELIO', 'REDSHIFT_HELIO_ERR', 'PTROBS_MIN', 'PTROBS_MAX']
        head_df = head_t[[c for c in head_cols if c in head_t.colnames]].to_pandas()
        if 'REDSHIFT_HELIO_ERR' not in head_df.columns:          # e.g. commissioning data
            head_df['REDSHIFT_HELIO_ERR'] = np.nan
        phot_df = Table.read(pf, hdu=1).to_pandas()

        # SNID, BAND, FIELD may be bytes (sims) or numbers/text (commissioning)
        head_df['SNID'] = head_df['SNID'].apply(lambda x: (x.decode() if isinstance(x, bytes) else str(x)).strip())
        phot_df['BAND'] = phot_df['BAND'].apply(lambda x: (x.decode() if isinstance(x, bytes) else str(x)).strip()).str[0]  # R062-R -> R
        has_field = 'FIELD' in phot_df.columns
        if has_field:
            phot_df['FIELD'] = phot_df['FIELD'].apply(lambda x: (x.decode() if isinstance(x, bytes) else str(x)).strip()).str.split('+').str[0]   # S_DEEP+DEEP-PRISM -> S_DEEP
        else:                                                    # e.g. commissioning data
            phot_df['FIELD'] = np.nan

        for ii in range(len(head_df)):
            if global_ii >= total_count:
                break
            if global_ii % milestone == 0:
                print(f"Progress: {100 * global_ii / total_count:.0f}%  ({global_ii}/{total_count})")

            row = head_df.iloc[ii]
            start, end = int(row['PTROBS_MIN']) - 1, int(row['PTROBS_MAX'])
            obj_id = row['SNID']
            redshift, redshift_e = row['REDSHIFT_HELIO'], row['REDSHIFT_HELIO_ERR']
            lc = phot_df.iloc[start:end]

            # --- magnitudes, select fields ---
            mag_obs = (-2.5 * np.log10(lc['FLUXCAL']) + 31.4).to_numpy()
            mag_err = (1.086 * lc['FLUXCALERR'] / lc['FLUXCAL']).to_numpy()
            band = lc['BAND'].to_numpy()
            time_obs = lc['MJD'].to_numpy()
            field = lc['FIELD'].to_numpy()

            mask=np.isfinite(mag_obs) & np.isfinite(mag_err)
            if allowed_fields and has_field:                     # no FIELD column -> no field cut
                mask &= np.isin(field, allowed_fields)
            if mjd_min is not None:
                mask &= time_obs >= mjd_min
            if mjd_max is not None:
                mask &= time_obs <= mjd_max
            mag_obs, mag_err, band, time_obs, field = mag_obs[mask], mag_err[mask], band[mask], time_obs[mask], field[mask]

            # --- bands with enough points, best-sampled first ---
            bands_ok = []
            for b in bands:
                sel = band == b
                if sel.sum() >= min_point:
                    f_list = list(field[sel])
                    fld = max(set(f_list), key=f_list.count) if has_field else np.nan
                    bands_ok.append((b, fld, time_obs[sel], mag_obs[sel], mag_err[sel]))
            bands_ok.sort(key=lambda x: -len(x[3]))

            # --- fit each band ---
            for band_idx, (b, fld, t_b, m_b, e_b) in enumerate(bands_ok):
                if band_idx == 0:
                    t_peak_init = t_b[np.argmin(m_b)]
                    params, errors, chi, leng = fit_band(t_b, m_b, e_b, redshift, t_peak_init, 10, imod0, imods)
                else:
                    params, errors, chi, leng = fit_band(t_b, m_b, e_b, redshift, t_ref, 7, imod0, imods)

                if leng > 0 and 0 < chi / leng < 10000.0:
                    if band_idx == 0:
                        t_ref = params[0]
                    rows.append([obj_id, fld, b, redshift, params[1], *params[2:n_par], params[0],
                                 redshift_e, errors[1], *errors[2:n_par], errors[0], chi, leng])
                elif band_idx == 0:
                    break                     # reference band failed -> skip this light curve

            global_ii += 1

    return pd.DataFrame(rows, columns=['SNID', 'Field', 'Band', 'Photoz', 'Pk_App_Mag', *beta_names,
                                       'Pk_Time', 'Photoz_Err', 'Err_Mag', *[f'Err_{b}' for b in beta_names],
                                       'Err_Time', 'Chi_2', 'DOF'])


def to_wide(df_long, n_comp, bands):
    """
    Convert the per-band fit table to one row per light curve.

    Parameters
    ----------
    df_long : pandas.DataFrame
        One row per light curve and band (output of fit_all).
    n_comp : int
        Number of FPCA coefficients per band.
    bands : list of str
        Bands of the chosen field. Columns are created for every band,
        filled with NaN where no light curve has a fit in that band.

    Returns
    -------
    pandas.DataFrame
        One row per light curve: SNID, Field, Photoz, Photoz_Err, and for
        each band <band>_<parameter> columns for
          - fit parameters : Pk_App_Mag, Beta1..BetaN, Pk_Time
          - their errors   : Err_Mag, Err_Beta1..Err_BetaN, Err_Time
          - fit quality    : Chi_2, DOF
        (e.g. R_Pk_App_Mag, R_Beta1, R_Err_Beta1, R_Chi_2).
    """
    beta_names = [f'Beta{k+1}' for k in range(n_comp)]
    df_long = df_long.copy()
    df_long['Band'] = df_long['Band'].astype(str)

    value_cols = ['Pk_App_Mag', *beta_names, 'Chi_2', 'DOF', 'Pk_Time',
                  'Err_Mag', *[f'Err_{b}' for b in beta_names], 'Err_Time']
    meta_cols = ['Field', 'Photoz', 'Photoz_Err']

    wide = df_long.pivot(index='SNID', columns='Band', values=value_cols)
    wide.columns = [f'{band}_{param}' for param, band in wide.columns]
    wide = wide.reset_index()

    for b in bands:                                   # make sure every band has its columns
        for v in value_cols:
            if f'{b}_{v}' not in wide.columns:
                wide[f'{b}_{v}'] = np.nan

    meta = df_long[['SNID'] + meta_cols].drop_duplicates(subset=['SNID']).reset_index(drop=True)

    out = meta.merge(wide, on='SNID', how='right')

    # sort by increasing SNID, numerically (9 before 10); non-numeric IDs go last
    out['_snid_num'] = pd.to_numeric(out['SNID'], errors='coerce')
    return out.sort_values(['_snid_num', 'SNID']).drop(columns='_snid_num').reset_index(drop=True)


def to_abs_mag(df_wide, cosmo):
    """
    Convert the peak apparent magnitudes in the wide table to absolute magnitudes.

    M = m + 5 - 5 log10(d_L ), where d_L is calculated from Photoz and the given cosmology.

    Parameters
    ----------
    df_wide : pandas.DataFrame
        One row per light curve (output of to_wide). Its <band>_Pk_App_Mag columns
        (peak apparent magnitudes) are converted; all other columns are kept.
    cosmo : astropy.cosmology.Cosmology
        Cosmology used for the luminosity distance.

    Returns
    -------
    pandas.DataFrame
        The wide table with <band>_Pk_App_Mag (peak apparent) replaced by
        <band>_Pk_Abs_Mag (peak absolute); all other columns unchanged.
    """

    d = cosmo.luminosity_distance(df_wide['Photoz'].to_numpy(dtype=float)).to(u.pc).value

    mag_cols = [c for c in df_wide.columns if c.endswith('_Pk_App_Mag')]
    df_out = df_wide.copy()
    df_out[mag_cols] = df_wide[mag_cols].to_numpy(dtype=float) + 5 - 5 * np.log10(d)[:, None]
    return df_out.rename(columns={c: c.replace('_Pk_App_Mag', '_Pk_Abs_Mag') for c in mag_cols})


@click.command(context_settings={'token_normalize_func': str.lower})   # option names case-insensitive
@click.option('--lc-dir', required=True, type=click.Path(exists=True, file_okay=False), help='folder with HEAD/PHOT FITS files')
@click.option('--field', default='ALL', show_default=True, type=click.Choice(list(FIELDS), case_sensitive=False), help='field: its bands and only its observations')
@click.option('--n-comp', default=2, show_default=True, type=click.IntRange(1, 4), help='number of FPCA components')
@click.option('--mjd-min', default=None, type=float, help='keep only observations with MJD >= mjd-min  [default: no cut]')
@click.option('--mjd-max', default=None, type=float, help='keep only observations with MJD <= mjd-max  [default: no cut]')
@click.option('--max-objects', default=None, type=int, help='fit only the first N light curves (for tests)  [default: all]')
def main(lc_dir, field, n_comp, mjd_min, mjd_max, max_objects):
    """
    FPCA fitting of Roman HLTDS light curves for the user-specified fields.
    Fits all light curves in lc_dir, converts the fits to one row per light
    curve, converts peak apparent magnitudes to absolute magnitudes, and saves each step.

    Parameters
    ----------
    lc_dir : str
        Folder with the HEAD/PHOT FITS files.
    field : str, optional
        'N_WIDE', 'S_WIDE', 'WIDE' (= both wide fields; bands R Z Y J H),
        'N_DEEP', 'S_DEEP', 'DEEP' (= both deep fields; bands Z Y J H F),
        or 'ALL' (all four fields; bands R Z Y J H F).
        Only observations from these fields are used. Default 'ALL'.
    n_comp : int, optional
        Number of FPCA components (1-4). Default 2.
    mjd_min, mjd_max : float, optional
        Keep only observations inside this MJD range (e.g. core survey only,
        dropping pilot visits). Default: no cut.
    max_objects : int, optional
        Fit only the first max_objects light curves (for tests). Default: all.

    Returns
    -------
    None
        Writes fpca_features_<field>.csv to OUT_DIR, and
        fpca_long_<field>.csv, fpca_wide_<field>.csv and
        fpca_features_<field>.json (field and model; read by classify.py)
        to AUX_DIR.
    """
    field = field.upper()
    long_csv     = os.path.join(AUX_DIR, f'fpca_long_{field}.csv')
    wide_csv     = os.path.join(AUX_DIR, f'fpca_wide_{field}.csv')
    features_csv = os.path.join(OUT_DIR, f'fpca_features_{field}.csv')
    info_json    = os.path.join(AUX_DIR, f'fpca_features_{field}.json')
    allowed_fields, model = FIELDS[field]
    bands = MODEL_BANDS[model]
    file_pairs = get_file_pairs(lc_dir, HEAD_PATTERN)
    print(f"Found {len(file_pairs)} HEAD/PHOT file pairs | fields: {allowed_fields} | bands: {bands}")
    if mjd_min is not None or mjd_max is not None:
        print(f"MJD range: {mjd_min if mjd_min is not None else '-inf'} to {mjd_max if mjd_max is not None else 'inf'}")
    _, imod0, imods = load_eigen(EIGEN_FILE, n_comp)

    os.makedirs(AUX_DIR, exist_ok=True)                    # also creates OUT_DIR

    df_long = fit_all(file_pairs, bands, imod0, imods, mjd_min, mjd_max, allowed_fields, max_objects)
    df_long.to_csv(long_csv, index=False)
    print(f"Rows in {long_csv} (one per SN-band fit): {len(df_long)}")

    df_wide = to_wide(df_long, n_comp, bands)
    df_wide.to_csv(wide_csv, index=False)
    print(f"Rows in {wide_csv} (one per light curve): {len(df_wide)}")

    df_abs = to_abs_mag(df_wide, COSMO)
    df_abs.to_csv(features_csv, index=False)
    print(f"Saved FPCA features for {len(df_abs)} SNe to {features_csv}")

    info = {'field': field, 'model': model}
    json.dump(info, open(info_json, 'w'), indent=2)
    print(f"Saved field and model to {info_json}")


if __name__ == '__main__':
    main()
