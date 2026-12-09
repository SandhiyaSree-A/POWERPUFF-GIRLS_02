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
        fs = pd.to_datetime(X.get("first_seen", pd.Series(pd.NaT, index=X.index)), errors="coerce")
        ls = pd.to_datetime(X.get("last_seen", pd.Series(pd.NaT, index=X.index)), errors="coerce")
        dur_hours = ((ls - fs).dt.total_seconds() / 3600.0).clip(lower=1.0).fillna(1.0)
        obs = pd.to_numeric(X.get("observation_count", pd.Series(1.0, index=X.index)), errors="coerce").fillna(1.0)
        burst_rate = obs / dur_hours

        return pd.DataFrame({
            "temp_obs_count": obs,
            "temp_duration_hours": dur_hours,
            "temp_burst_rate": burst_rate,
            "temp_day_of_week": fs.dt.dayofweek.fillna(0).astype(float),
            "temp_hour": fs.dt.hour.fillna(12).astype(float),
            "temp_has_redirect": X["redirect_target"].notna().astype(float) if "redirect_target" in X.columns else np.zeros(len(X)),
        }, index=X.index)
