# 特徵處理與資料清理流程說明

本文件詳細說明 `DataLoader_v2.py` 與 `DataPreprocessor.py` 中所使用的資料處理、清理與特徵工程方法。

# Sam's part
## 1. 資料載入與合併 (DataLoader_v2.py)

此階段負責將多個原始資料來源合併為單一資料集 (`data_v2.csv`)。

### 1.1 房地產數據清理 (`clean_realtor`)
- **來源**: `realtor-data.csv`
- **處理**:
    - **Zip Code**: 轉為字串，去除空白與非數字字符，僅保留前 5 碼。若長度不為 5 則視為缺失值。
    - **數值欄位**: 對 `price`, `house_size`, `bed`, `bath`, `acre_lot` 進行清理，移除 `$` 與 `,` 符號並轉為浮點數。無法轉換者設為 NA。
    - **日期**: 保留原始 `prev_sold_date` 供後續處理。

### 1.2 資料合併流程 (`DataLoaderV2.prepare`)
1.  **地理資訊合併 (US Zips)**:
    - 來源: `uszips.csv`
    - 依據 `zip_code` 合併，加入經緯度 (`latitude`, `longitude`)、人口 (`population`) 與密度 (`density`)。
    - 計算 `county_population` (該縣總人口) 並合併。
2.  **州名校正**:
    - 利用 Zip Code 對應的州名 (`state_from_zip`) 來修正原始資料中的 `state` 欄位，解決州名不一致的問題。
3.  **政治傾向合併**:
    - 來源: `2020_US_County_Level_Presidential_Results.csv`
    - 依據 `county_fips` 合併。
    - 新增特徵 `leaning`: 依據 2020 總統大選結果，標記該縣為 "Democrat" (民主黨) 或 "Republican" (共和黨)。
4.  **州級犯罪率合併**:
    - 來源: `stateCrime.csv` (2019年數據)
    - 依據 `state` 合併。
    - 新增特徵: `state_violent_rate` (州暴力犯罪率), `state_property_rate` (州財產犯罪率)。
5.  **縣級犯罪率合併**:
    - 來源: `CIUS_Table_10...xlsx`
    - 透過清理後的縣名 (`cn_clean`) 與州名 (`state_clean`) 進行匹配。
    - 計算犯罪率: (犯罪數 / 總人口) * 100,000。
    - 新增特徵: `county_violent_rate`, `county_property_rate`。

---

# Jerry's part
## 2. 資料前處理與特徵工程 (DataPreprocessor.py)

此階段負責將合併後的資料進行清洗、填補缺失值並轉換為模型可用的特徵。

### 2.1 基礎清理與過濾 (`fit` & `transform`)
- **數值強制轉換**: 確保所有數值欄位皆為數字格式，錯誤值轉為 NaN。
- **非正值處理**: 將 `price`, `house_size`, `bed`, `bath`, `density`, `acre_lot` 中小於等於 0 的值設為 NaN (物理上不合理)。
- **關鍵缺失值移除**: 若 `zip_code`, `state`, `city`, `county_fips`, `population`, `density`, `latitude`, `longitude` 或 `price` 缺失，則直接移除該筆資料。
- **價格異常值過濾**: 僅保留房價在 7,000 至 5,800,000 美元之間的資料。
- **Target Log Transformation**: 目標變數 `price` 取 `log1p` (log(x+1)) 轉換，使其分佈更接近常態。


### 2.2 缺失值填補策略 (Imputation)
採用階層式中位數填補 (Hierarchical Median Imputation)，針對 `bed`, `bath`, `house_size`, `acre_lot`：
1.  優先使用同 **Zip Code** 的中位數填補。
2.  若無，使用同 **City** 的中位數。
3.  若無，使用同 **County** 的中位數。
4.  若無，使用同 **State** 的中位數。
5.  最後使用 **全域 (Global)** 中位數。
*註: 填補後會新增 `_missing_flag` 欄位標記該值是否為填補而來。*

### 2.3 犯罪率填補
- **州級犯罪率**: 若缺失，使用全域中位數填補。
- **縣級犯罪率**: 若缺失，優先使用該州的州級犯罪率填補，若仍缺失則使用全域中位數。

### 2.4 特徵編碼 (Encoding)
- **Target Encoding**:
    - 針對 `brokered_by` (房仲) 與 `zip_code`。
    - 使用 `log1p(price)` 的平均值進行編碼。
    - 採用 **Smoothing (平滑化)**，避免樣本數過少的類別造成過擬合。
    - 公式: `(mean * count + global_mean * alpha) / (count + alpha)`
- **One-Hot Encoding**:
    - 針對 `status` (房屋狀態), `state` (州), `leaning` (政治傾向)。
    - `leaning` 缺失值填補為 "Unknown"。

### 2.5 時間特徵處理
- **基準日**: 2024-12-06
- **Days Since Previous Sale**: 計算 `prev_sold_date` 距離基準日的天數。
    - 若日期無效或為未來日期，視為缺失。
    - 缺失值以訓練集的中位數填補。
    - 若 `status` 為 "ready_to_build"，將此天數設為 0。
- **Month**: 提取上次交易的月份。
- **移除原始日期欄位**: 處理完畢後移除原始日期字串。
*註: 填補後會新增 `_missing_flag` 欄位標記該值是否為填補而來。*


### 2.6 新增特徵
- **bed_bath_ratio**: 臥室數與衛浴數的比值 (`bed / bath`)。若衛浴數為 0 則設為 NaN。

### 2.7 欄位移除
- 移除 High Cardinality 或已編碼的原始欄位: `brokered_by`, `street`, `city`, `zip_code`, `county_fips`。

*註: missing rate*
- **prev_sold_date**: 32.98%
- **house_size**: 25.53%
- **bath**: 22.99%
- **bed**: 21.62%
- **county_violent_rate**: 20.87%
- **county_property_rate**: 20.87%
- **leaning**: 18.49%
- **acre_lot**: 14.62%

---

# Feature Processing and Data Cleaning Logic (English Version)

This document details the data processing, cleaning, and feature engineering methods used in `DataLoader_v2.py` and `DataPreprocessor.py`.

# Sam's part
## 1. Data Loading and Merging (DataLoader_v2.py)

This stage is responsible for merging multiple raw data sources into a single dataset (`data_v2.csv`).

### 1.1 Realtor Data Cleaning (`clean_realtor`)
- **Source**: `realtor-data.csv`
- **Processing**:
    - **Zip Code**: Converted to string, whitespace and non-numeric characters removed, retaining only the first 5 digits. Considered missing if length is not 5.
    - **Numeric Columns**: Cleaned `price`, `house_size`, `bed`, `bath`, `acre_lot` by removing `$` and `,` symbols and converting to float. Values that cannot be converted are set to NA.
    - **Date**: Retained original `prev_sold_date` for later processing.

### 1.2 Data Merging Process (`DataLoaderV2.prepare`)
1.  **Geographic Information Merging (US Zips)**:
    - Source: `uszips.csv`
    - Merged by `zip_code`, adding latitude (`latitude`, `longitude`), population (`population`), and density (`density`).
    - Calculated and merged `county_population` (total population of the county).
2.  **State Name Correction**:
    - Used the state name corresponding to the Zip Code (`state_from_zip`) to correct the `state` column in the original data, resolving inconsistencies in state names.
3.  **Political Leaning Merging**:
    - Source: `2020_US_County_Level_Presidential_Results.csv`
    - Merged by `county_fips`.
    - Added feature `leaning`: Marked the county as "Democrat" or "Republican" based on 2020 presidential election results.
4.  **State-Level Crime Rate Merging**:
    - Source: `stateCrime.csv` (2019 data)
    - Merged by `state`.
    - Added features: `state_violent_rate` (state violent crime rate), `state_property_rate` (state property crime rate).
5.  **County-Level Crime Rate Merging**:
    - Source: `CIUS_Table_10...xlsx`
    - Matched using cleaned county name (`cn_clean`) and state name (`state_clean`).
    - Calculated crime rate: (Crime Count / Total Population) * 100,000.
    - Added features: `county_violent_rate`, `county_property_rate`.

---

# Jerry's part
## 2. Data Preprocessing and Feature Engineering (DataPreprocessor.py)

This stage is responsible for cleaning the merged data, imputing missing values, and transforming it into features usable by the model.

### 2.1 Basic Cleaning and Filtering (`fit` & `transform`)
- **Numeric Coercion**: Ensured all numeric columns are in number format; errors converted to NaN.
- **Non-Positive Value Handling**: Set `price`, `house_size`, `bed`, `bath`, `density`, `acre_lot` values less than or equal to 0 to NaN (physically unreasonable).
- **Critical Missing Value Removal**: Directly removed rows if `zip_code`, `state`, `city`, `county_fips`, `population`, `density`, `latitude`, `longitude`, or `price` is missing.
- **Price Outlier Filtering**: Retained only data with housing prices between $7,000 and $5,800,000.
- **Target Log Transformation**: Applied `log1p` (log(x+1)) transformation to the target variable `price` to make its distribution closer to normal.

### 2.2 Missing Value Imputation Strategy (Imputation)
Used Hierarchical Median Imputation for `bed`, `bath`, `house_size`, `acre_lot`:
1.  Prioritized using the median of the same **Zip Code**.
2.  If unavailable, used the median of the same **City**.
3.  If unavailable, used the median of the same **County**.
4.  If unavailable, used the median of the same **State**.
5.  Finally, used the **Global** median.
*Note: A `_missing_flag` column is added after imputation to indicate if the value was imputed.*

### 2.3 Crime Rate Imputation
- **State-Level Crime Rate**: If missing, imputed with the global median.
- **County-Level Crime Rate**: If missing, prioritized using the state-level crime rate for that state; if still missing, imputed with the global median.

### 2.4 Feature Encoding
- **Target Encoding**:
    - Applied to `brokered_by` (broker) and `zip_code`.
    - Encoded using the mean of `log1p(price)`.
    - Used **Smoothing** to avoid overfitting for categories with few samples.
    - Formula: `(mean * count + global_mean * alpha) / (count + alpha)`
- **One-Hot Encoding**:
    - Applied to `status` (housing status), `state` (state), `leaning` (political leaning).
    - Missing values in `leaning` filled as "Unknown".

### 2.5 Time Feature Processing
- **Base Date**: 2024-12-06
- **Days Since Previous Sale**: Calculated days from `prev_sold_date` to the base date.
    - If the date is invalid or in the future, treated as missing.
    - Missing values imputed with the median of the training set.
    - If `status` is "ready_to_build", set this to 0.
- **Month**: Extracted the month of the last transaction.
- **Original Date Column Removal**: Removed the original date string after processing.
*Note: A `_missing_flag` column is added after imputation to indicate if the value was imputed.*

### 2.6 New Features
- **bed_bath_ratio**: The ratio of bedrooms to bathrooms (`bed / bath`). Set to NaN if bathrooms is 0.

### 2.7 Column Removal
- Removed High Cardinality or already encoded original columns: `brokered_by`, `street`, `city`, `zip_code`, `county_fips`.

*Note: Missing rates*
- **prev_sold_date**: 32.98%
- **house_size**: 25.53%
- **bath**: 22.99%
- **bed**: 21.62%
- **county_violent_rate**: 20.87%
- **county_property_rate**: 20.87%
- **leaning**: 18.49%
- **acre_lot**: 14.62%