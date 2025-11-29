"""
Feature selection utilities

Usage:
- Call select_features(...) on training data (already preprocessed) to get a list of selected columns.
- Apply the same selected columns to validation/test sets; do NOT refit on val/test to avoid data leakage.
"""

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression


def select_by_mutual_info(
    X: pd.DataFrame,
    y: pd.Series,
    top_k: int = 50,
    random_state: Optional[int] = 42,
) -> List[str]:
    """Select top_k features by mutual information with the target (regression)."""
    # mutual_info_regression expects numeric; drop non-numeric columns
    num_cols = X.select_dtypes(include=[np.number, bool]).columns
    X_num = X[num_cols]
    mi = mutual_info_regression(X_num, y, random_state=random_state)
    mi_series = pd.Series(mi, index=num_cols).sort_values(ascending=False)
    return mi_series.head(top_k).index.tolist()


def select_by_importance(
    X: pd.DataFrame,
    y: pd.Series,
    top_k: int = 50,
    n_estimators: int = 100,
    random_state: Optional[int] = 42,
) -> List[str]:
    """Select top_k features by RandomForestRegressor feature importance."""
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X, y)
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    return imp.head(top_k).index.tolist()


def combine_feature_lists(*lists: List[str]) -> List[str]:
    """Combine multiple feature lists and keep order by first appearance."""
    seen = set()
    combined = []
    for lst in lists:
        for col in lst:
            if col not in seen:
                seen.add(col)
                combined.append(col)
    return combined


def select_features(
    X: pd.DataFrame,
    y: pd.Series,
    top_k_mi: int = 30,
    top_k_imp: int = 30,
    random_state: Optional[int] = 42,
) -> List[str]:
    """
    Convenience wrapper: compute mutual info top_k_mi and RF importance top_k_imp,
    then return the union list (order preserved by first appearance).
    """
    mi_list = select_by_mutual_info(X, y, top_k=top_k_mi, random_state=random_state)
    imp_list = select_by_importance(X, y, top_k=top_k_imp, random_state=random_state)
    return combine_feature_lists(mi_list, imp_list)
