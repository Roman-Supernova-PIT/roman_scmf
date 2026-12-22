"""
Basic tests for roman_scmf: fit a few commissioning light curves and classify them.

The light curves are in roman_scmf/tests/data/. Each test runs the pipeline in a
temporary folder, so the outputs never end up in the repository.

Run from the repository folder with:
    pytest
"""
import os
import subprocess
import sys

import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def run(module, *args, cwd):
    """
    Run one of the package's command-line modules in the folder cwd.

    Parameters
    ----------
    module : str
        Module to run, e.g. 'roman_scmf.lc_fitting'.
    *args : str
        Command-line options passed to the module.
    cwd : path
        Folder to run in; the outputs are written to cwd/output.

    Returns
    -------
    None
        Fails the test if the module exits with an error.
    """
    result = subprocess.run([sys.executable, '-m', module, *args], cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_lc_fitting(tmp_path):
    """Fitting runs and writes one row per light curve with the expected columns."""
    run('roman_scmf.lc_fitting', '--lc-dir', DATA, cwd=tmp_path)

    features = pd.read_csv(tmp_path / 'output' / 'fpca_features_ALL.csv')
    assert len(features) > 0
    assert features['SNID'].is_unique                      # duplicate .FITS/.FITS.gz copies read once
    for col in ['SNID', 'Photoz', 'H_Pk_Abs_Mag', 'H_Beta1', 'H_Beta2']:
        assert col in features.columns
    assert (tmp_path / 'output' / 'auxiliary' / 'fpca_features_ALL.json').exists()


def test_classify(tmp_path):
    """Classification runs on the fit and returns valid probabilities and types."""
    run('roman_scmf.lc_fitting', '--lc-dir', DATA, cwd=tmp_path)
    run('roman_scmf.classify', cwd=tmp_path)

    out = pd.read_csv(tmp_path / 'output' / 'classified_ALL_threshold_0.5.csv')
    assert list(out.columns) == ['SNID', 'P_SNIa', 'Best_Type']
    assert len(out) > 0
    assert out['P_SNIa'].between(0, 1).all()
    assert set(out['Best_Type']) <= {'SNIa', 'Non-SNIa'}
