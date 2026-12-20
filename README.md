# roman_scmf

Binary classification of Roman HLTDS transients to identify Type Ia supernovae (SNe Ia) (Reza et al. 2026), using the Functional Principal Component Analysis (FPCA) light-curve fitter (He et al. 2018) and CatBoost (gradient-boosted decision-tree classifier) (Prokhorenkova et al. 2018).

Each light curve is fitted with an FPCA model, and the resulting fit parameters are used as features by CatBoost, which labels every object as **SN Ia** or **non-SN Ia**. The classifiers are trained on FPCA fits of simulated Roman HLTDS light curves.

---

## How it works

The pipeline has two steps: **light-curve fitting**, then **classification**. Trained models are included, so no training is needed to classify.

1. **Light-curve fitting** (`lc_fitting.py`)
   Each band of each light curve is fitted with an FPCA model (He et al. 2018): a mean template plus a weighted sum of n principal components,

   m(t) = m_peak + φ₀(t) + Σₖ βₖ φₖ(t),  k = 1 … n

   where m_peak is the peak apparent magnitude, φ₀ the mean template, φₖ the principal components and βₖ their weights. Peak apparent magnitudes are then converted to absolute magnitudes (flat ΛCDM, H₀ = 70, Ωm = 0.3).

2. **Classification** (`classify.py`)
   The features (peak absolute magnitude and β₁, …, βₙ for each band, plus redshift) are passed to a trained CatBoost model, which returns the probability that each object is an SN Ia and its type (SN Ia or non-SN Ia) based on a specified probability threshold (default 0.5). CatBoost handles missing values, so objects with unfitted bands can still be classified. The models are trained on FPCA fits of simulated Roman HLTDS light curves (Sundial simulations; Paulin et al., in prep.), with their true types. The included models use n = 2.

### Fields and models

The Roman HLTDS observes two tiers, each with a northern and a southern field:

| Field             | Tier | Bands observed |
|-------------------|------|----------------|
| `N_WIDE`, `S_WIDE` | wide | R Z Y J H      |
| `N_DEEP`, `S_DEEP` | deep | Z Y J H F      |

Because the tiers use different bands, there is one classifier per band set, each using only the features of its bands:

| Model  | Bands         | Used for                     |
|--------|---------------|------------------------------|
| `wide` | R Z Y J H     | wide-tier light curves       |
| `deep` | Z Y J H F     | deep-tier light curves       |
| `all`  | R Z Y J H F   | all light curves together    |

The `--field` option of `lc_fitting.py` and `classify.py` selects which observations are fitted and which model is used (see [Usage](#usage)).

**Retraining (optional).** `model_save.py` and the training data in `Data/` are included if you want to retrain the models yourself (see [Retraining the models](#3-retraining-the-models-optional)).

---

## Repository contents

```
roman_scmf/
├── lc_fitting.py        FPCA fitting of HEAD/PHOT light curves -> features
├── fpca_model.py        FPCA model and fitting functions
├── mpfit.py             Levenberg–Marquardt least-squares fitter used by fpca_model.py
├── eigen_val.txt        FPCA mean template and principal components
├── classify.py          SN Ia vs non-SN Ia classification with a trained model
├── models/              trained CatBoost models (wide, deep, all)
│   └── <model>/model.cbm, metadata.json
├── model_save.py        (optional) retrains and saves the models
├── Data/
│   └── Training_Data.csv   (optional) training features of simulated light curves (Sundial), with true type
├── requirements.txt
├── .gitignore
├── README.md
└── LICENSE
```

Keep all scripts, `eigen_val.txt` and `models/` in the same folder. The scripts find them, and write `output/`, relative to their own location.

---

## Installation

```bash
git clone https://github.com/Roman-Supernova-PIT/roman_scmf
cd roman_scmf
pip install -r requirements.txt
```

Requirements: `numpy`, `pandas`, `scipy`, `astropy`, `catboost`, `click`.

---

## Quick start

```bash
# 1. Fit the light curves
python lc_fitting.py --lc-dir /path/to/lc_dir

# 2. Classify
python classify.py
```

Results are written to `output/classified_ALL_threshold_0.5.csv`.

Every script lists its options with `--help`, for example `python lc_fitting.py --help`. Option names and choices are case-insensitive.

---

## Usage

### 1. Fit light curves: `lc_fitting.py`

```bash
python lc_fitting.py --lc-dir /path/to/lc_dir                                  # all fields (default)
python lc_fitting.py --lc-dir /path/to/lc_dir --field WIDE                     # N_WIDE + S_WIDE
python lc_fitting.py --lc-dir /path/to/lc_dir --field S_DEEP                   # one field
python lc_fitting.py --lc-dir /path/to/lc_dir --mjd-min 61927 --mjd-max 62672  # MJD range only
python lc_fitting.py --lc-dir /path/to/lc_dir --max-objects 10                 # quick test
```

| Option          | Description                                                          | Default  |
|-----------------|----------------------------------------------------------------------|----------|
| `--lc-dir`      | folder with the HEAD/PHOT FITS files (subfolders are searched too)   | (required) |
| `--field`       | `N_WIDE`, `S_WIDE`, `N_DEEP`, `S_DEEP`, `WIDE`, `DEEP` or `ALL`      | `ALL`    |
| `--n-comp`      | number of FPCA principal components n (1–4)                          | 2        |
| `--mjd-min`     | keep only observations with MJD ≥ this value                         | no cut   |
| `--mjd-max`     | keep only observations with MJD ≤ this value                         | no cut   |
| `--max-objects` | fit only the first N light curves                                    | all      |

**Note on `--field`:** the field decides which observations are used, which bands are fitted, and which model `classify.py` will use:

| `--field`          | Observations used   | Bands        | Model  |
|--------------------|---------------------|--------------|--------|
| `N_WIDE`, `S_WIDE` | that field          | R Z Y J H    | `wide` |
| `WIDE`             | N_WIDE + S_WIDE     | R Z Y J H    | `wide` |
| `N_DEEP`, `S_DEEP` | that field          | Z Y J H F    | `deep` |
| `DEEP`             | N_DEEP + S_DEEP     | Z Y J H F    | `deep` |
| `ALL`              | all four fields     | R Z Y J H F  | `all`  |

The field is also added to the output file names (e.g. `fpca_features_WIDE.csv`), so fits for different fields do not overwrite each other. If the data have no `FIELD` column, no field cut is applied and `--field` only chooses the bands and model.

### 2. Classify: `classify.py`

```bash
python classify.py                                  # field ALL, threshold 0.5
python classify.py --field WIDE                     # use the WIDE fit
python classify.py --field WIDE --threshold 0.7
```

| Option        | Description                                        | Default |
|---------------|----------------------------------------------------|---------|
| `--field`     | the `--field` used in `lc_fitting.py`              | `ALL`   |
| `--threshold` | objects with P(SN Ia) > threshold are called SN Ia | 0.5     |

**Note on `--field`:** use the same `--field` as in `lc_fitting.py`. `classify.py` reads `output/fpca_features_<field>.csv` and picks the matching model (`wide`, `deep` or `all`) automatically; if that field has not been fitted yet, it stops with a "file not found" error.

### 3. Retraining the models (optional)

The trained models are already in `models/`. To retrain them, for example with different training data:

```bash
python model_save.py --training-data Data/Training_Data.csv                 # all (default)
python model_save.py --training-data Data/Training_Data.csv --field wide
python model_save.py --training-data Data/Training_Data.csv --field deep
```

| Option            | Description                                              | Default    |
|-------------------|----------------------------------------------------------|------------|
| `--training-data` | CSV of fitted training light curves with a `Type` column | (required) |
| `--field`         | `wide`, `deep` or `all`                                  | `all`      |

Each run overwrites `models/<field>/model.cbm` (the trained model) and `models/<field>/metadata.json` (bands, feature columns, number of training light curves and CatBoost parameters). CatBoost settings: `depth=8`, `random_seed=42`.

The training file needs one row per light curve with the columns `<band>_Pk_Abs_Mag`, `<band>_Beta1`, `<band>_Beta2`, `Photoz` and `Type` (objects with `Type == 'SNIa'` are labelled SN Ia; everything else is non-SN Ia).

---

## Input data

`lc_fitting.py` reads light curves in HEAD/PHOT FITS format (`*_HEAD.FITS` and `*_PHOT.FITS`, gzipped or not). One HEAD/PHOT pair is used per object; duplicate copies (e.g. both `.FITS` and `.FITS.gz`) are read only once.

Columns used:
- **HEAD:** `SNID`, `REDSHIFT_HELIO`, `REDSHIFT_HELIO_ERR` (optional), `PTROBS_MIN`, `PTROBS_MAX`
- **PHOT:** `MJD`, `BAND`, `FLUXCAL`, `FLUXCALERR`, `FIELD` (optional)

The code works for both simulations and observed data:
- `SNID` may be stored as text or as an integer.
- Band names such as `R062-R` are reduced to their filter letter (`R`).
- Field names such as `S_DEEP+DEEP-PRISM` are shortened to `S_DEEP`.
- If `FIELD` is missing, the field is set to NaN and no field cut is applied (`--field` then only chooses the bands and model). If `REDSHIFT_HELIO_ERR` is missing, the redshift error is set to NaN.

---

## Outputs

All outputs go to `output/` next to the scripts (created automatically). `<field>` is the `--field` value used.

```
output/
├── fpca_features_<field>.csv                 one row per light curve: features for classification
├── classified_<field>_threshold_<t>.csv      SNID, P_SNIa, Best_Type
└── auxiliary/
    ├── fpca_long_<field>.csv                 one row per light curve and band: all fit parameters
    ├── fpca_wide_<field>.csv                 one row per light curve: fit parameters per band
    └── fpca_features_<field>.json            field and model used (read by classify.py)
```

The classification file contains:
- `SNID`: object ID
- `P_SNIa`: predicted probability of being an SN Ia
- `Best_Type`: `SNIa` if `P_SNIa` > threshold, otherwise `Non-SNIa`

---

## References

- Reza, M., Wang, L., & Hu, L. 2026, *An FPCA-enhanced Ensemble Learning Framework for Photometric Identification of Type Ia Supernovae*, ApJ, 1003(2), 223, doi:[10.3847/1538-4357/ae677b](https://doi.org/10.3847/1538-4357/ae677b)
- He, S., Wang, L., & Huang, J. Z. 2018, *Characterization of Type Ia Supernova Light Curves Using Principal Component Analysis of Sparse Functional Data*, ApJ, 857(2), 110
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. 2018, *CatBoost: unbiased boosting with categorical features*, Advances in Neural Information Processing Systems (NeurIPS), 31

## Related work

- SCMF, an earlier implementation of the FPCA + gradient-boosting classification method: https://github.com/MoonzarinReza/scmf

## License

This project is Copyright (c) Roman Supernova PIT and licensed under the terms of the BSD 3-Clause license. This package is based upon the [Roman Supernova PIT packaging guide](https://github.com/Roman-Supernova-PIT/package-template) which is licensed under the BSD 3-clause licence. See [LICENSE](LICENSE) for details.
