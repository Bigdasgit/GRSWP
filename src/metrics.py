"""Regression metrics for single-target wet grip prediction."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calc_metric(gt, pred):
    """Return MAE, RMSE, R² and squared Pearson correlation (RSQ).

    R² penalizes bias and scale errors. RSQ measures linear association, so
    an offset prediction can have perfect RSQ but poor R². Return NaN where
    a score is undefined instead of silently assigning a perfect or zero fit.
    """
    gt = np.asarray(gt, dtype=float).reshape(-1)
    pred = np.asarray(pred, dtype=float).reshape(-1)
    mae = mean_absolute_error(gt, pred)
    rmse = np.sqrt(mean_squared_error(gt, pred))
    r2 = r2_score(gt, pred) if len(gt) > 1 else np.nan
    rsq = np.nan
    if np.ptp(gt) > 0 and np.ptp(pred) > 0:
        rsq = np.corrcoef(gt, pred)[0, 1] ** 2
    return mae, rmse, r2, rsq
