import pandas as pd
import os
import numpy as np
class DataLoader():

    # list of attrubites

    # constructor
    def __init__(self, preload=True):
        '''
            Return: A data loader object with completed data  
        '''
        self.raw_realtor = None
        self.cleaned_realtor = None
        self.zip_df = None # col: [zip_code, county_fips, latitude, longtitude, population, density] -> pd.DataFrame
        self.zip_to_county = None # zip code to county_fip 
        self.county_political = None # county_fip to political leaning
        self.state_crime = None # state to state crime rate
        self.df = None # DataFrame for the final output dataset
        self.countyCrime = None
        if not os.path.isfile("realtor-data-cleaned.csv"):
            getCleaned()
        if preload:
            self.prepareDF()

    
    def prepareDF(self):
        self.df = pd.read_csv("realtor-data-cleaned.csv", dtype={"zip_code": str})
        # Merge ZIP → county
        self.zip_df = self.loadZipData()
        self.df = self.df.merge(self.zip_df, on="zip_code", how="left")

        # Merge county → political leaning
        self.county_political = self.loadCountyPolitical()
        self.df = self.df.merge(self.county_political, on="county_fips", how="left")

        # Merge state -> state crime rate (violent crime rate and porperty crime rate)
        self.state_crime = self.loadStateCrimeData()
        self.df = self.df.merge(self.state_crime, left_on=["state"], right_on=["state"], how="left")
        
        self.countyCrime = self.loadCountyCrime()
        self.df = self.df.merge(self.countyCrime, on="county_fips", how="left")

    def getDF(self):
        return self.df
    def getCleanedRealtor(self):
        if not self.cleaned_realtor.empty: return self.cleaned_realtor
    def getZipDf(self):
        
        if not self.zip_df.empty: return self.zip_df
    def getCountyPolitical(self):
        if not self.county_political.empty: return self.county_political
    def getStateCrime(self):
        if not self.state_crime.empty: return self.state_crime
    
    def saveDF(self):
        if self.df.empty:
            self.prepareDF()
        self.df.to_csv('data.csv', mode='w')

    def loadZipData(self, path_in = 'uszips.csv'):
        # Load Simplemaps ZIP dataset
        zip_df = pd.read_csv(path_in, dtype={"zip": str})
        
        # Rename for easier merging
        zip_df.rename(columns={
            "zip": "zip_code",
            "lat": "latitude",
            "lng": "longitude"
        }, inplace=True)

        zip_df['county_fips'] = zip_df['county_fips'].astype(str)

        # save supporting data for later use
        self.zip_to_county = zip_df[['zip_code',
                                     'county_fips',
                                     'population',
                                     'county_name']]
        # Keep only useful columns
        zip_df = zip_df[[
            "zip_code",
            "county_fips",
            "latitude",
            "longitude",
            "population",
            "density"
        ]]
        self.zip_df = zip_df
        return zip_df    
    
    def loadCountyPolitical(self, path_in = "2020_US_County_Level_Presidential_Results.csv"):
        df = None
        if not os.path.isfile(path_in):
            url = "https://raw.githubusercontent.com/tonmcg/County_Level_Election_Results_12-16/master/2020_US_County_Level_Presidential_Results.csv"
            df = pd.read_csv(url, dtype={"county_fips": str})
            df.to_csv("2020_US_County_Level_Presidential_Results.csv", mode='w')
        else:
            df = pd.read_csv(path_in, dtype={"county_fips": str})    

        df["leaning"] = df.apply(
            lambda row: "Democrat" if row["votes_dem"] > row["votes_gop"] else "Republican",
            axis=1
        )
        self.county_political = df
        return df[["county_fips", "leaning"]]

    def loadStateCrimeData(self,path_in = 'stateCrime.csv'):
        if not os.path.isfile(path_in):
            url = "https://corgis-edu.github.io/corgis/datasets/csv/state_crime/state_crime.csv"
            state_crime = pd.read_csv(url)
            state_crime.to_csv('stateCrime.csv', index=False, mode='w')
        else:
            state_crime=pd.read_csv(path_in)    

        #print(state_crime.head())

        # Select relevant columns
        state_crime = state_crime[["Year", "State", "Data.Rates.Violent.All", "Data.Rates.Property.All"]]
        state_crime = state_crime[(state_crime.Year == 2019)]
        state_crime = state_crime.drop(columns='Year')
        state_crime.rename(columns={"State": 'state',
                                    "Data.Rates.Violent.All": "state_violent_rate", 
                                    "Data.Rates.Property.All": "state_property_rate"}, 
                                    inplace=True)
        #print(state_crime.head())
        self.state_crime = state_crime
        return state_crime

    def loadCountyCrime(self, path_in = 'countyCrime.csv'):
            df = pd.read_excel("CIUS_Table_10_Offenses_Known_to_Law_Enforcement_by_State_by_Metropolitan_and_Nonmetropolitan_Counties_2024.xlsx",
                               skiprows=[0,1,2,3])
            df = df[['County', 'Violent\ncrime', 'Property\ncrime']]
            df.rename(columns={'County': 'county_name', 'Violent\ncrime': 'violentCrime', 'Property\ncrime': 'propertyCrime'}, inplace=True)
            df = df[(df.county_name!= "NaN")]
            if self.zip_to_county is None:
                self.loadZipData()
            df = df.merge(self.zip_to_county[['county_name', 'county_fips', 'population']], on='county_name', how='left')
            
            df['ViolentCrimeRate'] = df['violentCrime'] / df['population'] * 100_000
            df['PropertyCrimeRate'] = df['propertyCrime'] / df['population'] * 100_000
            
            df = df.drop(columns=['violentCrime', 'propertyCrime', 'population', 'county_name'])

            self.countyCrime = df
            return df    
    
    def dataOverview(self, usability_threshold: float = 5.0) -> pd.DataFrame:
        """
        Analyzes missing data (NaN) rate for each column in a pandas DataFrame,
        provides a summary, and defines 'usable' data based on a threshold.

        Args:
            df: The input pandas DataFrame.
            usability_threshold: The maximum acceptable percentage of missing data 
                                for a column to be considered 'usable' (default is 5.0%).

        Returns:
            A new DataFrame summarizing the missing value count, percentage, and 
            whether the column is marked as 'Usable'.
        """
        if self.df.empty:
            print("The DataFrame is empty. No analysis performed.")
            return pd.DataFrame()

        print("--- Missing Data Analysis Report ---")
        
        total_rows = len(self.df)
        
        # 1. Calculate missing counts and percentages
        missing_count = self.df.isnull().sum()
        missing_rate = (missing_count / total_rows) * 100
        
        # 2. Create the summary DataFrame
        missing_summary = pd.DataFrame({
            'Missing Count': missing_count,
            'Missing Rate (%)': missing_rate.round(2)
        })
        
        # Sort the results by Missing Rate in descending order
        missing_summary = missing_summary.sort_values(by='Missing Rate (%)', ascending=False)
        
        # 3. Determine usability based on the threshold
        missing_summary['Usable'] = missing_summary['Missing Rate (%)'].apply(
            lambda x: 'Yes' if x <= usability_threshold else 'No'
        )
        
        # --- Print Usability Summary ---
        
        total_columns = len(missing_summary)
        
        print(f"\nTotal Records Analyzed: {total_rows}")
        print(f"Total Columns Analyzed: {total_columns}")
        print(f"Usability Threshold: {usability_threshold:.2f}% (Columns below this rate are 'Usable')")

        # Detailed usability output
        usable_columns = missing_summary[missing_summary['Usable'] == 'Yes']
        unusable_columns = missing_summary[missing_summary['Usable'] == 'No']
        
        print("\n--- Usable Data Summary ---")
        print(f"Columns considered 'Usable' (Rate <= {usability_threshold}%): {len(usable_columns)}/{total_columns}")
        
        if not usable_columns.empty:
            print("    Usable Columns List:")
            for col in usable_columns.index:
                rate = missing_summary.loc[col]['Missing Rate (%)']
                print(f"    - {col} (Missing: {rate:.2f}%)")

        print("\n--- High Missing Rate Data Summary (Requires Attention) ---")
        print(f"Columns requiring attention (Rate > {usability_threshold}%): {len(unusable_columns)}/{total_columns}")
        
        if not unusable_columns.empty:
            print("    Attention Required Columns:")
            for col in unusable_columns.index:
                rate = missing_summary.loc[col]['Missing Rate (%)']
                print(f"    - {col} (Missing: {rate:.2f}%)")
                
        return missing_summary

    



        
if __name__ == '__main__':
    loader = DataLoader()
    print(loader.getDF().head())
    loader.saveDF()
    '''
        if not os.path.isfile("realtor-data-cleaned,csv"):
            getCleaned()

        # merge zipdata into df
        df = pd.read_csv("realtor-data-cleaned.csv", dtype={"zip_code": str})
        zip_df = load_zip_data()


        # Merge ZIP → county
        df = df.merge(zip_df, on="zip_code", how="left")


        county_political = load_county_political()
        # Merge county → political leaning
        df = df.merge(county_political, on="county_fips", how="left")

        state_crime = load_crime_data()
        df = df.merge(state_crime, left_on=["state"], right_on=["state"], how="left")

        # Check the results
        print(df.columns)
        print(df[(df.state != 'Puerto Rico')].head())
        print(df[["zip_code", "county_fips", "leaning"]].head())
        print("Missing political leaning:", df["leaning"].isna().sum(), f"({df["leaning"].isna().sum()/len(df):.2%})")

        print('\n\n data overview')
        print("\n" + "="*50)
        print("Scenario 1: Default Usability Threshold (5.0%)")
        print("="*50)
        results_default = review_data(df)
        print("\n--- Summary DataFrame ---")
        print(results_default)

        # 3. Run the function with a different threshold (e.g., 20% to be more permissive)
        print("\n" + "="*50)
        print("Scenario 2: Relaxed Usability Threshold (20.0%)")
        print("="*50)
        results_relaxed = review_data(df, usability_threshold=20.0)
    '''


'''
    below are utility functions, user can simply ignore it. Accessing these functions directly is not recommanded
'''

def viewHead(csv_path = "./realtor-data.csv"):    
    sample = pd.read_csv(csv_path, nrows=1000, dtype=str) 
    print(sample.head())
    print("\nColumns and dtypes (sample read as strings):")
    print(sample.dtypes)

def getCleaned():

    csv_in = "realtor-data.csv"
    csv_out = "realtor-data-cleaned.csv"

    dtypes = {
        "realtor-data.csv": str 
    }

    # Define converters for numeric columns (safe conversion)
    def to_float_or_nan(x):
        try:
            if pd.isna(x): return pd.NA
            # remove common formatting like $ and commas
            return float(str(x).replace("$","").replace(",","").strip())
        except:
            return pd.NA

    chunksize = 200_000
    first = True

    cols_to_read = None 

    for chunk in pd.read_csv(csv_in, chunksize=chunksize, dtype=str):
        # normalize column names
        chunk.columns = [c.strip() for c in chunk.columns]

        # CLEAN ZIP: keep only first 5 digits if 9-digit zips appear
        if 'zip_code' in chunk.columns:
            chunk['zip_code'] = chunk['zip_code'].astype(str).str.strip().str.replace(r'[^0-9]', '', regex=True)
            chunk['zip_code'] = chunk['zip_code'].str[:5]  # keep first 5 digits
            chunk.loc[chunk['zip_code'].str.len() != 5, 'zip_code'] = pd.NA

        # CLEAN NUMERICS
        for col in ['price','house_size','bed','bath','acre_lot']:
            if col in chunk.columns:
                chunk[col] = chunk[col].apply(to_float_or_nan)

        # CLEAN DATES (keep raw for now; convert fully after)
        if 'prev_sold_date' in chunk.columns:
            chunk['prev_sold_date_raw'] = chunk['prev_sold_date']

        # write to a new cleaned CSV in append mode
        if first:
            chunk.to_csv(csv_out, index=False, mode='w')
            first = False
        else:
            chunk.to_csv(csv_out, index=False, mode='a', header=False)

def zcta():
    zip_url = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/2020_Gaz_zcta_national.zip"
    import zipfile
    import io
    import requests

    r = requests.get(zip_url)
    z = zipfile.ZipFile(io.BytesIO(r.content))

    df = pd.read_csv(z.open("2020_Gaz_zcta_national.txt"), sep="\t", dtype={"GEOID": str})
    df.rename(columns={
        "GEOID": "zip_code",
        "INTPTLAT": "latitude",
        "INTPTLONG": "longitude"
    }, inplace=True)

def load_zip_to_county():
    # Use the Metatab crosswalk CSV URL (hosted on metatab)
    if not os.path.isfile('county_zcta.csv'):
        csv_url = "https://library.metatab.org/census.gov-zcta_county-2.1.2/county_zcta.csv"
        df = pd.read_csv(csv_url, dtype={"zcta5": str, "geoid_county_20": str})
        df.to_csv('county_zcta.csv', mode='w')
    else:
        df = pd.read_csv('county_zcta.csv', dtype={"zcta5": str, "geoid_county_20": str})
    
    df = df.rename(columns={
        "zcta5": "zip_code",
        "geoid_county_20": "county_fips"
    })
    
    # Drop duplicates
    df = df[["zip_code", "county_fips"]].drop_duplicates()
    
    return df

def load_county_political():
    if not os.path.isfile("2020_US_County_Level_Presidential_Results.csv"):
        url = "https://raw.githubusercontent.com/tonmcg/County_Level_Election_Results_12-16/master/2020_US_County_Level_Presidential_Results.csv"
        df = pd.read_csv(url, dtype={"county_fips": str})
        df.to_csv("2020_US_County_Level_Presidential_Results.csv", mode='w')
    else:
        df = pd.read_csv("2020_US_County_Level_Presidential_Results.csv", dtype={"county_fips": str})    

    df["leaning"] = df.apply(
        lambda row: "Democrat" if row["votes_dem"] > row["votes_gop"] else "Republican",
        axis=1
    )
    
    return df[["county_fips", "leaning"]]
   
def load_zip_data():
    # Load Simplemaps ZIP dataset
    zip_df = pd.read_csv("uszips.csv", dtype={"zip": str})
    
    # Rename for easier merging
    zip_df.rename(columns={
        "zip": "zip_code",
        "lat": "latitude",
        "lng": "longitude"
    }, inplace=True)
    
    # Keep only useful columns
    zip_df = zip_df[[
        "zip_code",
        "county_fips",
        "latitude",
        "longitude",
        "population",
        "density"
    ]]
    zip_df['county_fips'] = zip_df['county_fips'].astype(str)
    return zip_df

def load_crime_data():

    if not os.path.isfile('stateCrime.csv'):
        url = "https://corgis-edu.github.io/corgis/datasets/csv/state_crime/state_crime.csv"
        state_crime = pd.read_csv(url)
        state_crime.to_csv('stateCrime.csv', index=False, mode='w')
    else:
        state_crime=pd.read_csv('stateCrime.csv')    

    #print(state_crime.head())

    # Select relevant columns
    state_crime = state_crime[["Year", "State", "Data.Rates.Violent.All", "Data.Rates.Property.All"]]
    state_crime = state_crime[(state_crime.Year == 2019)]
    state_crime.rename(columns={"Year": "year",
                                "State": 'state',
                                "Data.Rates.Violent.All": "violent_rate", 
                                "Data.Rates.Property.All": "property_rate"}, 
                                inplace=True)
    #print(state_crime.head())
    return state_crime

def review_data(df: pd.DataFrame, usability_threshold: float = 5.0) -> pd.DataFrame:
    """
    Analyzes missing data (NaN) rate for each column in a pandas DataFrame,
    provides a summary, and defines 'usable' data based on a threshold.

    Args:
        df: The input pandas DataFrame.
        usability_threshold: The maximum acceptable percentage of missing data 
                             for a column to be considered 'usable' (default is 5.0%).

    Returns:
        A new DataFrame summarizing the missing value count, percentage, and 
        whether the column is marked as 'Usable'.
    """
    if df.empty:
        print("The DataFrame is empty. No analysis performed.")
        return pd.DataFrame()

    print("--- Missing Data Analysis Report ---")
    
    total_rows = len(df)
    
    # 1. Calculate missing counts and percentages
    missing_count = df.isnull().sum()
    missing_rate = (missing_count / total_rows) * 100
    
    # 2. Create the summary DataFrame
    missing_summary = pd.DataFrame({
        'Missing Count': missing_count,
        'Missing Rate (%)': missing_rate.round(2)
    })
    
    # Sort the results by Missing Rate in descending order
    missing_summary = missing_summary.sort_values(by='Missing Rate (%)', ascending=False)
    
    # 3. Determine usability based on the threshold
    missing_summary['Usable'] = missing_summary['Missing Rate (%)'].apply(
        lambda x: 'Yes' if x <= usability_threshold else 'No'
    )
    
    # --- Print Usability Summary ---
    
    total_columns = len(missing_summary)
    
    print(f"\nTotal Records Analyzed: {total_rows}")
    print(f"Total Columns Analyzed: {total_columns}")
    print(f"Usability Threshold: {usability_threshold:.2f}% (Columns below this rate are 'Usable')")

    # Detailed usability output
    usable_columns = missing_summary[missing_summary['Usable'] == 'Yes']
    unusable_columns = missing_summary[missing_summary['Usable'] == 'No']
    
    print("\n--- Usable Data Summary ---")
    print(f"Columns considered 'Usable' (Rate <= {usability_threshold}%): {len(usable_columns)}/{total_columns}")
    
    if not usable_columns.empty:
        print("    Usable Columns List:")
        for col in usable_columns.index:
            rate = missing_summary.loc[col]['Missing Rate (%)']
            print(f"    - {col} (Missing: {rate:.2f}%)")

    print("\n--- High Missing Rate Data Summary (Requires Attention) ---")
    print(f"Columns requiring attention (Rate > {usability_threshold}%): {len(unusable_columns)}/{total_columns}")
    
    if not unusable_columns.empty:
        print("    Attention Required Columns:")
        for col in unusable_columns.index:
            rate = missing_summary.loc[col]['Missing Rate (%)']
            print(f"    - {col} (Missing: {rate:.2f}%)")
            
    return missing_summary

def cleaned_overview():
    df = pd.read_csv("realtor-data-cleaned.csv", dtype=str)

    # total rows
    total = len(df)
    print("Total rows:", total)

    # zip code completeness
    zip_missing = df['zip_code'].isna().sum() if 'zip_code' in df.columns else None
    print("Missing zip_code:", zip_missing, f"({zip_missing/total:.2%})")

    # basic numeric conversion checks (after loading numerics)
    for col in ['price','house_size','bed','bath','acre_lot']:
        if col in df.columns:
            non_numeric = df[col].isna().sum()
            print(f"Column {col}: missing/non-numeric count = {non_numeric} ({non_numeric/total:.2%})")

    # prev_sold_date parse attempt (count parseable)
    if 'prev_sold_date_raw' in df.columns:
        parsed = pd.to_datetime(df['prev_sold_date_raw'], errors='coerce')
        print("prev_sold_date parseable:", parsed.notna().sum(), f"({parsed.notna().sum()/total:.2%})")