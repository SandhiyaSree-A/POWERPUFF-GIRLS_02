"""Social account feature extractor."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class SocialFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract behavioral & profile features from social account records."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        followers = pd.to_numeric(X["#followers"], errors="coerce").fillna(0.0)
        follows = pd.to_numeric(X["#follows"], errors="coerce").fillna(0.0)
        posts = pd.to_numeric(X["#posts"], errors="coerce").fillna(0.0)

        return pd.DataFrame({
            "soc_profile_pic": pd.to_numeric(X["profile pic"], errors="coerce").fillna(0.0),
            "soc_nums_username": pd.to_numeric(X["nums/length username"], errors="coerce").fillna(0.0),
            "soc_fullname_words": pd.to_numeric(X["fullname words"], errors="coerce").fillna(0.0),
            "soc_nums_fullname": pd.to_numeric(X["nums/length fullname"], errors="coerce").fillna(0.0),
            "soc_name_eq_username": pd.to_numeric(X["name==username"], errors="coerce").fillna(0.0),
            "soc_bio_length": pd.to_numeric(X["description length"], errors="coerce").fillna(0.0),
            "soc_external_url": pd.to_numeric(X["external URL"], errors="coerce").fillna(0.0),
            "soc_private": pd.to_numeric(X["private"], errors="coerce").fillna(0.0),
            "soc_posts": posts,
            "soc_followers": followers,
            "soc_follows": follows,
            "soc_follower_following_ratio": followers / np.maximum(1.0, follows),
            "soc_posts_per_follower": posts / np.maximum(1.0, followers),
        }, index=X.index)
