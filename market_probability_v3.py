"""Regularized shared linear residuals with prop intercepts and a fixed market offset."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

import market_probability as market
from market_probability_v2 import features

VERSION = 'market_shared_linear_v3'
FEATURES = ['line', 'mean5_gap', 'mean10_gap', 'mean20_gap', 'median_gap', 'q20_gap',
            'q80_gap', 'std10', 'std20', 'empirical_over', 'minutes5', 'minutes10',
            'minutes20', 'minutes_std10', 'minutes_change', 'per_minute5', 'per_minute20',
            'rest_days', 'prior_appearances']
PENALTIES = (.02, .2, 2.)


def matrix(frame, center, scale):
    raw = frame[FEATURES].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    standardized = np.clip(np.nan_to_num((raw-center)/scale, nan=0., posinf=0., neginf=0.), -3, 3)
    intercepts = np.column_stack([frame.prop.eq(prop).to_numpy(float) for prop in market.PROPS])
    return np.column_stack([intercepts, standardized])


def fit(frame, penalty):
    """Fit scaling and coefficients using only this chronological training block."""
    if penalty not in PENALTIES: raise ValueError('Undeclared regularization')
    valid = frame.feature_ready & frame.over_hit.isin([0, 1]) & frame.nv_over.between(1e-9, 1-1e-9)
    data = frame[valid]
    if len(data) < 50 or data.over_hit.nunique() != 2: raise ValueError('Insufficient binary history')
    raw = data[FEATURES].to_numpy(float)
    center = np.nanmean(raw, axis=0)
    scale = np.nanstd(raw, axis=0)
    center = np.nan_to_num(center)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.)
    X = matrix(data, center, scale)
    offset = logit(data.nv_over.to_numpy(float)); y = data.over_hit.to_numpy(float)
    def objective(beta):
        z = offset + X@beta
        return (np.mean(np.logaddexp(0, z)-y*z)+penalty*np.dot(beta,beta)/2,
                X.T@(expit(z)-y)/len(y)+penalty*beta)
    fitted = minimize(objective, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter':500, 'ftol':1e-12})
    if not fitted.success: raise RuntimeError(fitted.message)
    return {'version': VERSION, 'features': FEATURES, 'props': list(market.PROPS),
            'center': center.tolist(), 'scale': scale.tolist(), 'coefficients': fitted.x.tolist(),
            'penalty': penalty, 'trained_through': str(data.game_date.max()),
            'training_rows': len(data), 'calibration': [0., 1.]}


def predict(model, frame):
    """Invalid artifacts fail closed; missing history returns the market probability."""
    if model.get('version') != VERSION or model.get('features') != FEATURES or model.get('props') != list(market.PROPS):
        raise ValueError('Invalid candidate schema')
    center, scale, beta = [np.asarray(model[k], float) for k in ['center','scale','coefficients']]
    calibration = np.asarray(model.get('calibration', [0., 1.]), float)
    if (center.shape != (len(FEATURES),) or scale.shape != center.shape or (scale <= 0).any()
            or beta.shape != (len(FEATURES)+len(market.PROPS),) or calibration.shape != (2,)
            or not all(np.isfinite(v).all() for v in [center,scale,beta,calibration])):
        raise ValueError('Invalid candidate parameters')
    q = frame.nv_over.to_numpy(float)
    correction = np.clip(matrix(frame,center,scale)@beta, -.5, .5)
    correction = np.clip(calibration[0]+calibration[1]*correction, -.5, .5)
    valid = frame.feature_ready.to_numpy(bool) & np.isfinite(q) & (q > 0) & (q < 1)
    p = q.copy()
    p[valid] = expit(logit(q[valid])+correction[valid])
    p[~(np.isfinite(q) & (q > 0) & (q < 1))] = np.nan
    return p
