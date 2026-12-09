"""Temporal feature extractor."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class TemporalFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract observation count, duration, burst frequency, and calendar features."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        fs_s = X["first_seen"] if "first_seen" in X.columns else pd.Series(pd.NaT, index=X.index)
        ls_s = X["last_seen"] if "last_seen" in X.columns else pd.Series(pd.NaT, index=X.index)
        obs_s = X["observation_count"] if "observation_count" in X.columns else pd.Series(1.0, index=X.index)
        fs = pd.to_datetime(fs_s, errors="coerce")
        ls = pd.to_datetime(ls_s, errors="coerce")
        dur_hours = ((ls - fs).dt.total_seconds() / 3600.0).clip(lower=1.0).fillna(1.0)
        obs = pd.to_numeric(obs_s, errors="coerce").fillna(1.0)
        burst_rate = obs / dur_hours

        return pd.DataFrame({
            "temp_obs_count": obs,
            "temp_duration_hours": dur_hours,
            "temp_burst_rate": burst_rate,
            "temp_day_of_week": fs.dt.dayofweek.fillna(0).astype(float),
            "temp_hour": fs.dt.hour.fillna(12).astype(float),
            "temp_has_redirect": X["redirect_target"].notna().astype(float) if "redirect_target" in X.columns else np.zeros(len(X)),
        }, index=X.index)
