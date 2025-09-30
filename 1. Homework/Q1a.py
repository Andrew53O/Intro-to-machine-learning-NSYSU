import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

FILE = "Q1aData/202501_cht.ods"                 # Path to the excel file
SHEET_NAME = "進站資料"                         # Sheet name to be read
STATIONS = ["南京復興", "中山", "淡水", "西門"]      # Stations to be selected
df = pd.read_excel(FILE, engine = "odf", sheet_name = SHEET_NAME)

df.columns = df.columns.str.strip()             # Remove leading/trailing spaces in column names
df = df.set_index("車站日期")

#print(df.columns)

# Check if required stations exist
missing = [s for s in STATIONS if s not in df.columns]
if missing:
    print(f"找不到這些站名欄位：{missing}")
    print(f"可用欄位有：{list(df.columns)}")
    raise KeyError("請檢查欄位名稱")

#Extract only the selected stations 
df_sub = df[STATIONS]

plt.figure(figsize = (10, 5))
for col in df_sub.columns:
    plt.plot(df_sub.index, df_sub[col], label = col)

plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']  # Set Chinese font
plt.title("捷運各站進站人數 (四站) ")
plt.xlabel("日期")
plt.ylabel("進站人數")
plt.legend()

ax = plt.gca()  
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
plt.xticks(rotation=45)   # Rotate labels for readability

plt.show()
