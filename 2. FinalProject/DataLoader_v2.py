import os
import numpy as np
import pandas as pd


def safe_float(x):
    try:
        if pd.isna(x):
            return pd.NA
        return float(str(x).replace("$", "").replace(",", "").strip())
    except Exception:
        return pd.NA


def clean_realtor(csv_in="realtor-data.csv", csv_out="realtor-data-cleaned.csv", chunksize=200_000):
    first = True
    for chunk in pd.read_csv(csv_in, chunksize=chunksize, dtype=str):
        chunk.columns = [c.strip() for c in chunk.columns]

        if "zip_code" in chunk.columns:
            chunk["zip_code"] = (
                chunk["zip_code"]
                .astype(str)
                .str.strip()
                .str.replace(r"[^0-9]", "", regex=True)
                .str[:5]
            )
            chunk.loc[chunk["zip_code"].str.len() != 5, "zip_code"] = pd.NA

        for col in ["price", "house_size", "bed", "bath", "acre_lot"]:
            if col in chunk.columns:
                chunk[col] = chunk[col].apply(safe_float)

        if "prev_sold_date" in chunk.columns:
            chunk["prev_sold_date_raw"] = chunk["prev_sold_date"]

        mode = "w" if first else "a"
        chunk.to_csv(csv_out, index=False, mode=mode, header=first)
        first = False


class DataLoaderV2:
    def __init__(self, preload=True):
        self.raw_realtor = None
        self.cleaned_realtor = None
        self.zip_df = None
        self.zip_to_county = None
        self.county_political = None
        self.state_crime = None
        self.countyCrime = None
        self.county_population = None
        self.unmatched_county_crime = None
        self.state_mismatch_rows = None
        self.df = None

        if not os.path.isfile("realtor-data-cleaned.csv"):
            clean_realtor()
        if preload:
            self.prepare()

    def get_df(self):
        if self.df is None:
            self.prepare()
        return self.df

    def save_csv(self, path_out="data.csv"):
        df = self.get_df()
        df.to_csv(path_out, index=False)
        return path_out

    def prepare(self):
        self.df = pd.read_csv("realtor-data-cleaned.csv", dtype={"zip_code": str})

        self.zip_df = self.load_zip_data()
        self.df = self.df.merge(self.zip_df, on="zip_code", how="left")

        # 用 ZIP 對照的州名 修正原始洲名
        # 使用 zip_to_county 來取得州資訊
        if self.zip_to_county is not None and not self.zip_to_county.empty:
            zip_lookup = (
                self.zip_to_county[["zip_code", "state_name"]]
                .drop_duplicates(subset=["zip_code"])
                .rename(columns={"state_name": "state_from_zip"})
            )
            self.df = self.df.merge(zip_lookup, on="zip_code", how="left")
            # 若原始 state 欄位存在，標記是否與 ZIP 州名一致，並以 ZIP 州名為準
            if "state" in self.df.columns:
                self.df["state_mismatch_flag"] = (
                    (self.df["state"].notna())
                    & (self.df["state_from_zip"].notna())
                    & (self.df["state"].str.strip() != self.df["state_from_zip"].str.strip())
                )
                mism = self.df[self.df["state_mismatch_flag"]].copy()
                self.state_mismatch_rows = mism if not mism.empty else pd.DataFrame()
                if self.state_mismatch_rows is not None and not self.state_mismatch_rows.empty:
                    try:
                        self.state_mismatch_rows.to_csv("state_mismatch_rows.csv", index=False)
                        print("Saved state_mismatch_rows.csv")

                    except Exception:
                        pass

                self.df.loc[self.df["state_from_zip"].notna(), "state"] = self.df["state_from_zip"]
                
        else:
            self.df["state_from_zip"] = pd.NA

        self.county_political = self.load_county_political()
        self.df = self.df.merge(self.county_political, on="county_fips", how="left")

        self.state_crime = self.load_state_crime()
        self.df = self.df.merge(self.state_crime, on="state", how="left")

        self.countyCrime = self.load_county_crime()
        self.df = self.df.merge(self.countyCrime, on="county_fips", how="left")

        # 清除多餘欄位
        drop_cols = [
            "state_from_zip",
            "state_mismatch_flag",
        ]
        self.df = self.df.drop(columns=[c for c in drop_cols if c in self.df.columns])

    def load_zip_data(self, path_in="uszips.csv"):
        zip_df = pd.read_csv(path_in, dtype={"zip": str})
        zip_df = zip_df.rename(columns={"zip": "zip_code", "lat": "latitude", "lng": "longitude"})
        zip_df["county_fips"] = zip_df["county_fips"].astype(str)

        zip_df["population"] = pd.to_numeric(zip_df["population"], errors="coerce").fillna(0).astype(int)
        county_pop = (
            zip_df.groupby("county_fips", as_index=False)["population"]
            .sum()
            .rename(columns={"population": "county_population"})
        )
        self.county_population = county_pop

        self.zip_to_county = zip_df[
            ["zip_code", "county_fips", "population", "county_name", "state_name"]
        ].merge(county_pop, on="county_fips", how="left")

        self.zip_df = zip_df[
            ["zip_code", "county_fips", "latitude", "longitude", "population", "density"]
        ]
        return self.zip_df

    def load_county_political(self, path_in="2020_US_County_Level_Presidential_Results.csv"):
        if os.path.isfile(path_in):
            df = pd.read_csv(path_in, dtype={"county_fips": str})
        else:
            url = "https://raw.githubusercontent.com/tonmcg/County_Level_Election_Results_12-16/master/2020_US_County_Level_Presidential_Results.csv"
            df = pd.read_csv(url, dtype={"county_fips": str})
            df.to_csv(path_in, index=False)

        df["leaning"] = df.apply(
            lambda row: "Democrat" if row["votes_dem"] > row["votes_gop"] else "Republican",
            axis=1,
        )
        return df[["county_fips", "leaning"]]

    def load_state_crime(self, path_in="stateCrime.csv"):
        if os.path.isfile(path_in):
            state_crime = pd.read_csv(path_in)
        else:
            url = "https://corgis-edu.github.io/corgis/datasets/csv/state_crime/state_crime.csv"
            state_crime = pd.read_csv(url)
            state_crime.to_csv(path_in, index=False)

        state_crime = state_crime[["Year", "State", "Data.Rates.Violent.All", "Data.Rates.Property.All"]]
        state_crime = state_crime[state_crime.Year == 2019].drop(columns="Year")
        state_crime = state_crime.rename(
            columns={
                "State": "state",
                "Data.Rates.Violent.All": "state_violent_rate",
                "Data.Rates.Property.All": "state_property_rate",
            }
        )
        return state_crime

    def load_county_crime(
        self,
        path_in="CIUS_Table_10_Offenses_Known_to_Law_Enforcement_by_State_by_Metropolitan_and_Nonmetropolitan_Counties_2024.xlsx",
    ):
        if path_in.lower().endswith((".xls", ".xlsx")):
            raw = pd.read_excel(path_in, skiprows=[0, 1, 2, 3])
        else:
            raw = pd.read_csv(path_in)

        county_col = next((c for c in raw.columns if "county" in c.lower()), None)
        violent_col = next((c for c in raw.columns if "violent" in c.lower()), None)
        property_col = next((c for c in raw.columns if "property" in c.lower()), None)
        state_col = next((c for c in raw.columns if c.lower().startswith("state")), None)
        if not county_col or not violent_col or not property_col:
            raise ValueError("Could not find expected county/violent/property columns in county crime file")

        df = raw[[county_col, violent_col, property_col]].rename(
            columns={county_col: "county_name", violent_col: "violentCrime", property_col: "propertyCrime"}
        ).copy()
        # drop rows that are likely footnotes/empty (no crime numbers)
        df = df[~(df["violentCrime"].isna() & df["propertyCrime"].isna())].copy()
        df["state_name"] = raw[state_col] if state_col else pd.NA

        if self.county_population is None or self.zip_to_county is None:
            self.load_zip_data()
        mapping = self.zip_to_county[["county_name", "state_name", "county_fips", "county_population"]].drop_duplicates()

        def clean_name(s):
            if pd.isna(s):
                return ""
            s = str(s).lower()
            s = s.replace("county", "")
            s = " ".join(s.split())
            return s.strip()

        # derive clean keys
        df["county_name_only"] = df["county_name"].astype(str).str.strip()
        df["cn_clean"] = df["county_name_only"].apply(clean_name)
        # clean state: remove trailing footnote digits (e.g., "Florida2") and non-letters
        df["state_name"] = (
            df["state_name"]
            .astype(str)
            .str.replace(r"[^A-Za-z ]", "", regex=True)
            .str.strip()
        )
        df["state_clean"] = df["state_name"].str.lower().str.strip()

        mapping["cn_clean"] = mapping["county_name"].apply(clean_name)
        mapping["state_clean"] = mapping["state_name"].astype(str).str.lower().str.strip()

        merged = df.merge(mapping, on=["cn_clean", "state_clean"], how="left")

        # fallback only for counties whose name is unique nationwide
        if merged["county_fips"].isna().any():
            unique_keys = (
                mapping.groupby("cn_clean")["county_fips"]
                .nunique()
                .reset_index()
            )
            unique_keys = unique_keys[unique_keys["county_fips"] == 1]["cn_clean"]
            single_mapping = (
                mapping[mapping["cn_clean"].isin(unique_keys)][["cn_clean", "county_fips", "county_population"]]
                .drop_duplicates(subset=["cn_clean"])
            )
            alt = df.merge(single_mapping, on="cn_clean", how="left", suffixes=("", "_alt"))
            merged["county_fips"] = merged["county_fips"].fillna(alt["county_fips"])
            merged["county_population"] = merged["county_population"].fillna(alt["county_population"])

        merged["county_population"] = pd.to_numeric(merged.get("county_population"), errors="coerce")

        merged["county_violent_rate"] = np.where(
            merged["county_population"] > 0,
            merged["violentCrime"] / merged["county_population"] * 100_000,
            np.nan,
        )
        merged["county_property_rate"] = np.where(
            merged["county_population"] > 0,
            merged["propertyCrime"] / merged["county_population"] * 100_000,
            np.nan,
        )

        unmatched = merged[merged["county_fips"].isna()].copy()
        if not unmatched.empty:
            keep_cols = ["county_name", "state_name", "violentCrime", "propertyCrime", "cn_clean", "state_clean"]
            existing = [c for c in keep_cols if c in unmatched.columns]
            self.unmatched_county_crime = unmatched[existing].copy() if existing else unmatched.copy()
            try:
                self.unmatched_county_crime.to_csv("unmatched_county_crime_v2.csv", index=False)
                print(f"loadCountyCrime: {len(self.unmatched_county_crime)} unmatched rows saved to 'unmatched_county_crime_v2.csv'")
            except Exception:
                print(f"loadCountyCrime: {len(self.unmatched_county_crime)} unmatched rows (could not write CSV)")
        else:
            self.unmatched_county_crime = pd.DataFrame()
            print("loadCountyCrime: all rows matched")

        out = (
            merged[["county_fips", "county_violent_rate", "county_property_rate"]]
            .dropna(subset=["county_fips"])
            .drop_duplicates(subset=["county_fips"])
            .copy()
        )
        return out


if __name__ == "__main__":
    loader = DataLoaderV2(preload=True)
    loader.save_csv("data_v2.csv")
    print("Saved data_v2.csv")
