"""
fpca_model.py — FPCA light-curve model and fitting functions.

The FPCA model describes a light curve in one band as

    m(t) = mag_o + vec0(phase) + sum_k beta_k * vec_k(phase),
    phase = (t - t_pk) / (1 + z),

where vec0 is the zero-order(mean) FPCA eigenfunction, vec_k are the higher order FPCA eigenfunctions,
t_pk is the time of peak, mag_o the peak apparent magnitude and beta_k the FPCA
coefficients. The model is defined for rest-frame phases -10 to 40 days.

Functions
---------
load_eigen     : load the eigenvector file and build interpolators
leng_calc      : count observations inside the phase window
modelcurve     : evaluate the model at one time
myfunctlin     : residuals for mpfit
mpfit_run_flux : fit the model to one band with mpfit
"""

import numpy as np
from scipy.interpolate import interp1d

try:
    from .mpfit import mpfit       # installed, or run with python -m
except ImportError:
    from mpfit import mpfit        # run as a plain script

PHASE_MIN, PHASE_MAX = -10.0, 40.0      # rest-frame phase window of the templates (days)


def load_eigen(eigen_val_path, n_comp):
    """
    Load the FPCA eigenvector file and build interpolators for the mean
    template (zero-order) and the first n_comp (higher-order) eigenfunctions.

    Parameters
    ----------
    eigen_val_path : str
        Path to the eigenvector file. The first row is a header; columns are
        phase, mean template, eigenfunction 1, 2, 3, 4.
    n_comp : int
        Number of eigenfunctions to use (1-4).

    Returns
    -------
    eigen_val : ndarray
        The full table read from the file.
    imod0 : scipy.interpolate.interp1d
        Interpolator for the mean template vec0(phase).
    imods : list of scipy.interpolate.interp1d
        Interpolators for the FPCA eigenfunctions, one per component
        (n_comp in total), each a function of phase.
    """
    eigen_val = np.genfromtxt(eigen_val_path)
    ph = eigen_val[1:, 0]
    imod0 = interp1d(ph, eigen_val[1:, 1], fill_value='extrapolate')
    imods = [interp1d(ph, eigen_val[1:, 2 + k], fill_value='extrapolate') for k in range(n_comp)]
    return eigen_val, imod0, imods


def leng_calc(time_obs, t_pk, redshift):
    """
    Count the observations that fall inside the FPCA template phase window.

    Converts observed times to rest-frame phase  and counts the number of datapoints with -10 <= phase <= 40 days.

    Parameters
    ----------
    time_obs : array_like
        Observation times (MJD).
    t_pk : float
        Time of peak brightness (MJD).
    redshift : float
        Photometric Redshift of the transient.
    Returns
    -------
    int
        Number of observations within the rest-frame phase window [-10, 40].
    """
    mphase = (time_obs - t_pk) / (1 + redshift)
    indsel = (np.where((mphase >= PHASE_MIN) & (mphase <= PHASE_MAX)))[0]
    return len(indsel)


def modelcurve(t_obs, theta, redshift, imod0, imods):
    """
    Evaluate the FPCA light-curve model at one observation time.

    Parameters
    ----------
    t_obs : float
        Observation time (MJD).
    theta : array_like
        Model parameters [t_pk, mag_pk, beta_1, ..., beta_N]:
        t_pk = time of peak (MJD), mag_pk = peak magnitude,
        beta_k = FPCA coefficients of the k-th order component.
    redshift : float
        Photometric redshift.
    imod0 : scipy.interpolate.interp1d
        Mean-template (zero-order) interpolator (from load_eigen).
    imods : list of scipy.interpolate.interp1d
        Higher-order eigenfunctions' interpolators (from load_eigen).

    Returns
    -------
    float
        Model magnitude at t_obs, or NaN if the rest-frame phase is outside
        the template window [-10, 40] days.
    """
    t_pk, mag_pk = theta[0], theta[1]
    betas = theta[2:]
    mphase = (t_obs - t_pk) / (1 + redshift)

    if PHASE_MIN <= mphase <= PHASE_MAX:
        y_calc = mag_pk + float(imod0(mphase))
        for k in range(len(imods)):
            y_calc += betas[k] * float(imods[k](mphase))
    else:
        y_calc = np.nan
    return y_calc


def myfunctlin(params, fjac=None, time_obs=None, mag_obs=None, mag_err=None, ini_params=None,
                redshift=None, imod0=None, imods=None):
    """
    Residual function for mpfit: weighted deviations between data and model.

    For each observation inside the template phase window, computes
    (data - model) / error. Points outside the window get a deviation of 0,
    so they do not contribute to chi-square.

    Parameters
    ----------
    params : array_like
        Current model parameters [t_pk, mag_pk, beta_1, ..., beta_N].
    fjac : None
        Unused; required by the mpfit interface.
    time_obs : array_like
        Observation times (MJD).
    mag_obs : array_like
        Observed magnitudes.
    mag_err : array_like
        Magnitude uncertainties.
    ini_params : array_like, optional
        Initial parameters (passed by mpfit; not used here).
    redshift : float
        Redshift of the object.
    imod0, imods :
        Template and eigenfunction interpolators (from load_eigen).

    Returns
    -------
    list
        [status, dev], where status = 0 (success flag for mpfit) and
        dev is an array of weighted residuals, one per observation.
    """
    dev = np.zeros((len(time_obs)), dtype=np.float64)
    for kk in range(len(dev)):
        mag_calc = modelcurve(time_obs[kk], params, redshift, imod0, imods)
        if not np.isnan(mag_calc):
            dev[kk] = (mag_obs[kk] - mag_calc) / mag_err[kk]
    status = 0
    return [status, dev]


def mpfit_run_flux(time_obs, mag_obs, mag_err, ini_params,
                    time_cons_low, time_cons_high, redshift, imod0, imods, min_point):
    """
    Fit the FPCA model to one band of a light curve with mpfit.

    The peak time is bounded to [time_cons_low, time_cons_high] and each beta
    coefficient to [-10, 10]. The fit is skipped if fewer than min_point
    observations fall inside the template phase window.

    Parameters
    ----------
    time_obs : array_like
        Observation times (MJD) for this band.
    mag_obs : array_like
        Observed magnitudes for this band.
    mag_err : array_like
        Magnitude uncertainties for this band.
    ini_params : array_like
        Initial guess [t_pk, mag_pk, beta_1, ..., beta_N].
    time_cons_low : float
        Lower bound on the peak time t_pk (MJD).
    time_cons_high : float
        Upper bound on the peak time t_pk (MJD).
    redshift : float
        Redshift of the object.
    imod0, imods :
        Mean template and eigenfunction interpolators (from load_eigen).
    min_point : int
        Minimum number of observations in the phase window needed to fit.

    Returns
    -------
    params : ndarray
        Best-fit parameters [t_pk, mag_pk, beta_1, ..., beta_N]
        (zeros if the fit failed or was skipped).
    perror : ndarray
        1-sigma parameter uncertainties (zeros if failed or skipped).
    chi : float
        Chi-square of the fit (10000.0 if failed or skipped).
    dof : int
        Degrees of freedom: points in the phase window minus the number of
        parameters (0 if failed or skipped).
    """
    n_par = len(imods) + 2

    leng = leng_calc(time_obs, ini_params[0], redshift)
    if leng < min_point:
        return np.zeros((n_par)), np.zeros((n_par)), 10000.0, 0

    parinfo = []
    for i in range(len(ini_params)):
        parinfo.append({'value': 0., 'fixed': 0, 'limited': [0, 0], 'limits': [0., 0.]})
    for i in range(len(ini_params)):
        parinfo[i]['value'] = ini_params[i]

    parinfo[0]['limited'][0] = 1
    parinfo[0]['limits'][0] = time_cons_low
    parinfo[0]['limited'][1] = 1
    parinfo[0]['limits'][1] = time_cons_high

    for i in range(2, n_par):
        parinfo[i]['limited'][0] = 1
        parinfo[i]['limits'][0] = -10
        parinfo[i]['limited'][1] = 1
        parinfo[i]['limits'][1] = 10

    fa = {'time_obs': time_obs, 'mag_obs': mag_obs, 'mag_err': mag_err, 'ini_params': ini_params,
          'redshift': redshift, 'imod0': imod0, 'imods': imods}

    m = mpfit(myfunctlin, parinfo=parinfo, quiet=True, functkw=fa)

    if m.status <= 0:
        return np.zeros((n_par)), np.zeros((n_par)), 10000.0, 0

    chi = m.fnorm
    leng_final = leng_calc(time_obs, m.params[0], redshift)     # recompute with FITTED t_pk
    return m.params, m.perror, chi, leng_final - n_par
