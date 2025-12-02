"""
Pipeline class for cleaning/feature engineering with train/test-safe fit/transform.

Rules:
- Drop rows missing any of: zip_code/state/city/county_fips/population/density/latitude/longitude; coerce numeric cols; set price/house_size/bed/bath/density/acre_lot <= 0 to NaN.
- Price: remove rows outside [7000, 5_800_000] or missing; target is log1p(price), original price not used as feature.
- Numeric impute (with missing flags): bed/bath/house_size/acre_lot via zip -> city -> county_fips -> state -> global median.
- Crime: state crime NaN -> national median (with flag); county crime NaN -> corresponding state crime (with flag).
- Address/geo keys: brokered_by smoothing target encoding using log1p(price) (missing flag; unseen -> global mean); street/city/zip_code/county_fips dropped after use.
- Dates: prev_sold_date invalid/future -> NaT (flag); compute days_since_prev_sale vs 2024-12-06 (median fill) and prev_sold_month; drop original date and prev_sold_date_raw.
- Categorical: one-hot for status/state/leaning; leaning NaN -> Unknown; street not kept.
- New feature: bed_bath_ratio when bath > 0.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple

BASE_DATE = pd.Timestamp("2024-12-06") 


class HousingPreprocessor:
    def __init__(self, smoothing: float = 20.0, target_col: str = "price"):
        self.smoothing = smoothing
        self.target_col = target_col
        self.global_mean_: Optional[float] = None
        self.te_mapping_: Dict[str, pd.Series] = {}
        self.num_impute_: Dict[str, Dict[str, float]] = {}
        self.state_crime_median_: Dict[str, float] = {}
        self.global_crime_median_: Dict[str, float] = {}
        self.onehot_categories_: Dict[str, List[str]] = {}
        self.days_median_: Optional[float] = None

    # ---------------------- fit utilities ---------------------- #
    def _coerce_numeric(self, df: pd.DataFrame, cols: List[str]) -> None:
        for c in cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    def _set_non_positive_to_nan(self, df: pd.DataFrame, cols: List[str]) -> None:
        for c in cols:
            if c in df.columns:
                df.loc[df[c] <= 0, c] = np.nan

    def _compute_num_imputes(self, df: pd.DataFrame, cols: List[str]) -> None:
        # hierarchy: zip -> city -> county_fips -> state -> global
        for col in cols:
            self.num_impute_[col] = {}
            self.num_impute_[col]["zip"] = df.groupby("zip_code")[col].median()
            self.num_impute_[col]["city"] = df.groupby("city")[col].median()
            self.num_impute_[col]["county"] = df.groupby("county_fips")[col].median()
            self.num_impute_[col]["state"] = df.groupby("state")[col].median()
            self.num_impute_[col]["global"] = df[col].median()

    def _compute_crime_medians(self, df: pd.DataFrame) -> None:
        for col in ["state_violent_rate", "state_property_rate"]:
            if col in df.columns:
                self.state_crime_median_[col] = df[col].median()
            else:
                self.state_crime_median_[col] = np.nan
        # for county we fallback to state rate; keep global medians as safety
        for col in ["county_violent_rate", "county_property_rate"]:
            if col in df.columns:
                self.global_crime_median_[col] = df[col].median()
            else:
                self.global_crime_median_[col] = np.nan

    def _target_encode_fit(self, df: pd.DataFrame, cat_cols: List[str]) -> None:
        # use log1p(price) for encoding to align with target scale
        y_log = np.log1p(df[self.target_col])
        self.global_mean_ = y_log.mean()
        for col in cat_cols:
            if col not in df.columns:
                continue
            # smoothing: (mean*count + global*alpha)/(count+alpha)
            stats = y_log.groupby(df[col]).agg(["mean", "count"])
            smoothing = (stats["mean"] * stats["count"] + self.global_mean_ * self.smoothing) / (
                stats["count"] + self.smoothing
            )
            self.te_mapping_[col] = smoothing

    def _onehot_fit(self, df: pd.DataFrame, cat_cols: List[str]) -> None:
        for col in cat_cols:
            if col in df.columns:
                self.onehot_categories_[col] = sorted(df[col].dropna().unique().tolist())

    # ---------------------- transform helpers ---------------------- #
    def _impute_numeric(self, df: pd.DataFrame, col: str) -> pd.Series:
        maps = self.num_impute_[col]
        def _fill(row):
            if pd.notna(row[col]):
                return row[col]
            for key, series in [("zip_code", maps["zip"]), ("city", maps["city"]), ("county_fips", maps["county"]), ("state", maps["state"])]:
                val = series.get(row.get(key))
                if pd.notna(val):
                    return val
            return maps["global"]
        return df.apply(_fill, axis=1)

    def _apply_target_encode(self, df: pd.DataFrame, col: str) -> pd.Series:
        mapping = self.te_mapping_.get(col, pd.Series(dtype=float))
        global_mean = self.global_mean_ if self.global_mean_ is not None else df[self.target_col].mean()
        return df[col].map(mapping).fillna(global_mean)

    def _apply_onehot(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        cats = self.onehot_categories_.get(col, [])
        dummies = pd.get_dummies(df[col], prefix=col)
        # ensure all categories present
        for c in cats:
            name = f"{col}_{c}"
            if name not in dummies.columns:
                dummies[name] = 0
        return dummies[[f"{col}_{c}" for c in cats]] if cats else pd.DataFrame(index=df.index)

    # ---------------------- main API ---------------------- #
    def fit(self, df: pd.DataFrame) -> "HousingPreprocessor":
        df = df.copy()
        # ensure numeric cols are numeric for proper NaN handling
        self._coerce_numeric(df, ["price", "house_size", "bed", "bath", "density", "acre_lot", "population",
                                  "state_violent_rate", "state_property_rate", "county_violent_rate", "county_property_rate"])
        # set non-positive to NaN
        self._set_non_positive_to_nan(df, ["price", "house_size", "bed", "bath", "density", "acre_lot"])
        # drop rows with critical missing
        drop_na_cols = ["zip_code", "state", "city", "county_fips", "population", "density", "latitude", "longitude", "price"]
        df = df.dropna(subset=[c for c in drop_na_cols if c in df.columns])
        # drop price outliers / missing
        if self.target_col in df.columns:
            df = df[df[self.target_col].between(7000, 5_800_000)]
        # numeric imputes for bed/bath/house_size/acre_lot
        num_cols = ["bed", "bath", "house_size", "acre_lot"]
        self._compute_num_imputes(df, num_cols)
        # crime medians
        self._compute_crime_medians(df)
        # prev_sold_date median days (after cleaning)
        if "prev_sold_date" in df.columns:
            prev_dt = pd.to_datetime(df["prev_sold_date"], errors="coerce")
            prev_dt = prev_dt.where(prev_dt <= BASE_DATE)
            days_since = (BASE_DATE - prev_dt).dt.days
            self.days_median_ = days_since.median()
        # target encoding fit (brokered_by, zip_code; street is dropped)
        self._target_encode_fit(df.fillna({"brokered_by": "Unknown", "zip_code": "Unknown"}), ["brokered_by", "zip_code"])
        # onehot fit (leaning fill Unknown for stable categories)
        df_onehot = df.copy()
        if "leaning" in df_onehot.columns:
            df_onehot["leaning"] = df_onehot["leaning"].fillna("Unknown")
        self._onehot_fit(df_onehot, ["status", "state", "leaning"])
        return self

    def transform(self, df: pd.DataFrame, drop_rows_without_target: bool = False) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        df = df.copy()
        self._coerce_numeric(df, ["price", "house_size", "bed", "bath", "density", "acre_lot", "population",
                                  "state_violent_rate", "state_property_rate", "county_violent_rate", "county_property_rate"])
        # set non-positive to NaN
        self._set_non_positive_to_nan(df, ["price", "house_size", "bed", "bath", "density", "acre_lot"])
        # price outlier filter (only if target exists)
        # initial drops
        drop_na_cols = ["zip_code", "state", "city", "county_fips", "population", "density", "latitude", "longitude"]
        df = df.dropna(subset=[c for c in drop_na_cols if c in df.columns])
        if self.target_col in df.columns:
            df = df[df[self.target_col].between(7000, 5_800_000)]
            if drop_rows_without_target:
                df = df.dropna(subset=[self.target_col])
        # if any density turned NaN after coercion/non-positive handling, drop them
        if "density" in df.columns:
            df = df.dropna(subset=["density"])

        # numeric imputations with flags
        for col in ["bed", "bath", "house_size", "acre_lot"]:
            if col in df.columns:
                df[f"{col}_missing_flag"] = df[col].isna()
                df[col] = self._impute_numeric(df, col)

        # crime handling
        for col in ["state_violent_rate", "state_property_rate"]:
            if col in df.columns:
                df[f"{col}_missing_flag"] = df[col].isna()
                fill_val = self.state_crime_median_.get(col, df[col].median())
                df[col] = df[col].fillna(fill_val)
        # county crime using state rate fallback
        for col, state_col in [("county_violent_rate", "state_violent_rate"), ("county_property_rate", "state_property_rate")]:
            if col in df.columns:
                df[f"{col}_missing_flag"] = df[col].isna()
                df[col] = df[col].fillna(df[state_col] if state_col in df.columns else self.global_crime_median_.get(col, df[col].median()))

        # brokered_by target encoding
        if "brokered_by" in df.columns:
            df["brokered_by_missing_flag"] = df["brokered_by"].isna()
            df["brokered_by"] = df["brokered_by"].fillna("Unknown")
            df["brokered_by_te"] = self._apply_target_encode(df, "brokered_by")

        # zip_code target encoding
        if "zip_code" in df.columns:
            df["zip_code_te"] = self._apply_target_encode(df, "zip_code")

        # drop raw high-card fields and geo keys
        df = df.drop(columns=[c for c in ["brokered_by", "street", "city", "zip_code", "county_fips"] if c in df.columns], errors="ignore")

        # prev_sold_date handling
        if "prev_sold_date" in df.columns:
            prev_dt = pd.to_datetime(df["prev_sold_date"], errors="coerce")
            # invalidate future dates
            prev_dt = prev_dt.where(prev_dt <= BASE_DATE)
            df["prev_sold_date_missing_flag"] = prev_dt.isna()
            days_since = (BASE_DATE - prev_dt).dt.days
            # fill missing days_since with train median (stored in fit)
            fill_val = self.days_median_ if self.days_median_ is not None else days_since.median()
            days_since_filled = days_since.fillna(fill_val)
            df["days_since_prev_sale"] = days_since_filled
            df["prev_sold_month"] = prev_dt.dt.month.fillna(0).astype(int)
            df = df.drop(columns=["prev_sold_date"], errors="ignore")
        df = df.drop(columns=["prev_sold_date_raw"], errors="ignore")

        # ready_to_build: no previous sale; set days_since_prev_sale to 0 but keep missing flag
        if "status" in df.columns and "days_since_prev_sale" in df.columns:
            mask_rtb = df["status"] == "ready_to_build"
            df.loc[mask_rtb, "days_since_prev_sale"] = 0

        # bed/bath ratio
        if "bed" in df.columns and "bath" in df.columns:
            df["bed_bath_ratio"] = np.where(df["bath"] > 0, df["bed"] / df["bath"], np.nan)

        # log target
        y = None
        if self.target_col in df.columns:
            y = np.log1p(df[self.target_col])

        # one-hot encoding for status/state/leaning using train categories
        ohe_frames = []
        for col in ["status", "state", "leaning"]:
            if col in df.columns:
                if col == "leaning":
                    df[col] = df[col].fillna("Unknown")
                dummies = self._apply_onehot(df, col)
                ohe_frames.append(dummies)
                df = df.drop(columns=[col])
        if ohe_frames:
            df = pd.concat([df] + ohe_frames, axis=1)

        # drop original target from features if present
        if self.target_col in df.columns:
            df = df.drop(columns=[self.target_col])

        return df, y

    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        return self.fit(df).transform(df, drop_rows_without_target=True)


# Convenience function to load and prepare train test split with no leakage.
def prepare_train_test(train_df: pd.DataFrame, test_df: pd.DataFrame, drop_rows_without_target: bool = True):
    """
    Fit on train_df (or train+val 自行先合併好再傳入)，用同一套規則 transform test_df。
    回傳 X_train, y_train, X_test, y_test, 以及 preprocessor 物件。
    """
    prep = HousingPreprocessor()
    prep.fit(train_df)
    X_train, y_train = prep.transform(train_df, drop_rows_without_target=drop_rows_without_target)
    X_test, y_test = prep.transform(test_df, drop_rows_without_target=drop_rows_without_target)
    return X_train, y_train, X_test, y_test, prep


if __name__ == "__main__":
    print("This module defines HousingPreprocessor. Import and use fit/transform on your train/val/test splits.")
