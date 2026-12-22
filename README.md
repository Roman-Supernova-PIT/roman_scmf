# roman_scmf

Binary classification of Roman HLTDS transients to identify Type Ia supernovae (SNe Ia) (Reza et al. 2026), using the Functional Principal Component Analysis (FPCA) light-curve fitter (He et al. 2018) and CatBoost (gradient-boosted decision-tree classifier) (Prokhorenkova et al. 2018).

Each light curve is fitted with an FPCA model, and the resulting fit parameters are used as features by CatBoost, which labels every object as **SN Ia** or **non-SN Ia**. The classifiers are trained on FPCA fits of simulated Roman HLTDS light curves.

---

## How it works

The pipeline has two steps: **light-curve fitting**, then **classification**. Trained models are included, so no training is needed to classify.

1. **Light-curve fitting** (`roman-scmf-fit`)
   Each band of each light curve is fitted with an FPCA model (He et al. 2018): a mean template plus a weighted sum of n principal components,

   m(t) = m_peak + φ₀(t) + Σₖ βₖ φₖ(t),  k = 1 … n

   where m_peak is the peak apparent magnitude, φ₀ the mean template, φₖ the principal components and βₖ their weights. Peak apparent magnitudes are then converted to absolute magnitudes (flat ΛCDM, H₀ = 70, Ωm = 0.3).

2. **Classification** (`roman-scmf-classify`)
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

The `--field` option of `roman-scmf-fit` and `roman-scmf-classify` selects which observations are fitted and which model is used (see [Usage](#usage)).

**Retraining (optional).** `roman-scmf-train` and the training data in `Data/` are included if you want to retrain the models yourself (see [Retraining the models](#3-retraining-the-models-optional)).

---

## Repository contents

```
roman_scmf/
├── roman_scmf/                 the Python package
│   ├── lc_fitting.py           FPCA fitting of HEAD/PHOT light curves -> features   (roman-scmf-fit)
│   ├── classify.py             SN Ia vs non-SN Ia classification                     (roman-scmf-classify)
│   ├── model_save.py           (optional) retrains and saves the models              (roman-scmf-train)
│   ├── fpca_model.py           FPCA model and fitting functions
│   ├── mpfit.py                Levenberg–Marquardt least-squares fitter used by fpca_model.py
│   ├── data/
│   │   ├── eigen_val.txt       FPCA mean template and principal components
│   │   └── models/             trained CatBoost models (wide, deep, all)
│   │       └── <model>/model.cbm, metadata.json
│   └── tests/
│       ├── test_pipeline.py    tests: fit and classify the test light curves
│       └── data/               two commissioning light curves used by the tests
├── Data/
│   └── training_data.csv       (optional) training features of simulated light curves (Sundial), with true type
├── docs/
├── pyproject.toml
├── README.md
└── LICENSE
```

The FPCA template and trained models are installed together with the package, so the commands work from any folder.

---

## Installation

Requires Python 3.11 or newer.

```bash
pip install roman_scmf
```

Or install the latest version from GitHub:

```bash
git clone https://github.com/Roman-Supernova-PIT/roman_scmf
cd roman_scmf
pip install .
```

or, without cloning:

```bash
pip install git+https://github.com/Roman-Supernova-PIT/roman_scmf
```

This installs the package with its dependencies (`numpy`, `pandas`, `scipy`, `astropy`, `catboost`, `click`) and the three commands `roman-scmf-fit`, `roman-scmf-classify` and `roman-scmf-train`.

To retrain the models or change the code, install in editable mode instead, so that changes in the folder take effect directly:

```bash
pip install -e .
```

---

## Quick start

```bash
# 1. Fit the light curves
roman-scmf-fit --lc-dir /path/to/lc_dir

# 2. Classify
roman-scmf-classify
```

Results are written to `output/classified_ALL_threshold_0.5.csv` in the folder you run the commands from.

You can also run the scripts with Python directly from the cloned folder, without installing the package (the dependencies must be installed):

```bash
python roman_scmf/lc_fitting.py --lc-dir /path/to/lc_dir
python roman_scmf/classify.py
```

Every command lists its options with `--help`, for example `roman-scmf-fit --help`. Option names and choices are case-insensitive.

---

## Usage

### 1. Fit light curves: `roman-scmf-fit`

```bash
roman-scmf-fit --lc-dir /path/to/lc_dir                                  # all fields (default)
roman-scmf-fit --lc-dir /path/to/lc_dir --field WIDE                     # N_WIDE + S_WIDE
roman-scmf-fit --lc-dir /path/to/lc_dir --field S_DEEP                   # one field
roman-scmf-fit --lc-dir /path/to/lc_dir --mjd-min 61927 --mjd-max 62672  # MJD range only
roman-scmf-fit --lc-dir /path/to/lc_dir --max-objects 10                 # quick test
```

| Option          | Description                                                          | Default  |
|-----------------|----------------------------------------------------------------------|----------|
| `--lc-dir`      | folder with the HEAD/PHOT FITS files (subfolders are searched too)   | (required) |
| `--field`       | `N_WIDE`, `S_WIDE`, `N_DEEP`, `S_DEEP`, `WIDE`, `DEEP` or `ALL`      | `ALL`    |
| `--n-comp`      | number of FPCA principal components n (1–4)                          | 2        |
| `--mjd-min`     | keep only observations with MJD ≥ this value                         | no cut   |
| `--mjd-max`     | keep only observations with MJD ≤ this value                         | no cut   |
| `--max-objects` | fit only the first N light curves                                    | all      |

**Note on `--field`:** the field decides which observations are used, which bands are fitted, and which model `roman-scmf-classify` will use:

| `--field`          | Observations used   | Bands        | Model  |
|--------------------|---------------------|--------------|--------|
| `N_WIDE`, `S_WIDE` | that field          | R Z Y J H    | `wide` |
| `WIDE`             | N_WIDE + S_WIDE     | R Z Y J H    | `wide` |
| `N_DEEP`, `S_DEEP` | that field          | Z Y J H F    | `deep` |
| `DEEP`             | N_DEEP + S_DEEP     | Z Y J H F    | `deep` |
| `ALL`              | all four fields     | R Z Y J H F  | `all`  |

The field is also added to the output file names (e.g. `fpca_features_WIDE.csv`), so fits for different fields do not overwrite each other. If the data have no `FIELD` column, no field cut is applied and `--field` only chooses the bands and model.

### 2. Classify: `roman-scmf-classify`

```bash
roman-scmf-classify                                  # field ALL, threshold 0.5
roman-scmf-classify --field WIDE                     # use the WIDE fit
roman-scmf-classify --field WIDE --threshold 0.7
```

| Option        | Description                                        | Default |
|---------------|----------------------------------------------------|---------|
| `--field`     | the `--field` used in `roman-scmf-fit`             | `ALL`   |
| `--threshold` | objects with P(SN Ia) > threshold are called SN Ia | 0.5     |

**Note on `--field`:** use the same `--field` as in `roman-scmf-fit`, and run both from the same folder. `roman-scmf-classify` reads `output/fpca_features_<field>.csv` and picks the matching model (`wide`, `deep` or `all`) automatically; if that field has not been fitted yet, it stops with a "file not found" error.

### 3. Retraining the models (optional)

The trained models are already included (`roman_scmf/data/models/`). To retrain them, for example with different training data, install with `pip install -e .` and run from the repository folder:

```bash
roman-scmf-train --training-data Data/training_data.csv                 # all (default)
roman-scmf-train --training-data Data/training_data.csv --field wide
roman-scmf-train --training-data Data/training_data.csv --field deep
```

| Option            | Description                                              | Default    |
|-------------------|----------------------------------------------------------|------------|
| `--training-data` | CSV of fitted training light curves with a `Type` column | (required) |
| `--field`         | `wide`, `deep` or `all`                                  | `all`      |

Each run overwrites `roman_scmf/data/models/<field>/model.cbm` (the trained model) and `roman_scmf/data/models/<field>/metadata.json` (bands, feature columns, number of training light curves and CatBoost parameters). CatBoost settings: `depth=8`, `random_seed=42`.

The training file needs one row per light curve with the columns `<band>_Pk_Abs_Mag`, `<band>_Beta1`, `<band>_Beta2`, `Photoz` and `Type` (objects with `Type == 'SNIa'` are labelled SN Ia; everything else is non-SN Ia).

---

## Testing

The tests fit and classify two commissioning light curves (in `roman_scmf/tests/data/`) and check that the outputs have the expected columns, one row per light curve, probabilities between 0 and 1, and types `SNIa` or `Non-SNIa`. To run them from the repository folder:

```bash
pip install -e ".[test]"
pytest
```

The tests also run automatically on GitHub for every push (Python 3.11, 3.12 and 3.13); see the **Actions** tab.

---

## Input data

`roman-scmf-fit` reads light curves in HEAD/PHOT FITS format (`*_HEAD.FITS` and `*_PHOT.FITS`, gzipped or not). One HEAD/PHOT pair is used per object; duplicate copies (e.g. both `.FITS` and `.FITS.gz`) are read only once.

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

All outputs go to `output/` in the folder you run the commands from (created automatically). `<field>` is the `--field` value used.

```
output/
├── fpca_features_<field>.csv                 one row per light curve: features for classification
├── classified_<field>_threshold_<t>.csv      SNID, P_SNIa, Best_Type
└── auxiliary/
    ├── fpca_long_<field>.csv                 one row per light curve and band: all fit parameters
    ├── fpca_wide_<field>.csv                 one row per light curve: fit parameters per band
    └── fpca_features_<field>.json            field and model used (read by roman-scmf-classify)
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
