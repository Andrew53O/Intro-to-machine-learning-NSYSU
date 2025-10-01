import pandas as pd
import matplotlib.pyplot as plt

# Read and combine data
files = ['Q1bData/202506_en.ods', 'Q1bData/202507_en.ods', 'Q1bData/202508_en.ods']
dsf = [pd.read_excel(file, engine='odf') for file in files]
data_all = pd.concat(dsf, ignore_index=True)

# Cleaning data
data_all.columns = data_all.columns.str.strip()
#Select station
taipei_main = data_all['Taipei Main Station'].dropna()

# Boxplot
plt.figure(figsize=(6,4))
plt.boxplot(taipei_main)
plt.title("Boxplot - Taipei Main Station (June - August 2025)")
plt.ylabel("Ridership Count")
plt.show()

# Histogram
plt.figure(figsize=(8,4))
plt.hist(taipei_main, bins=25, color="skyblue", edgecolor="black", alpha=0.8)
plt.title("Histogram - Taipei Main Station (June - August 2025)")
plt.xlabel("Ridership Count (Daily)")
plt.ylabel("Number of Days")
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()
