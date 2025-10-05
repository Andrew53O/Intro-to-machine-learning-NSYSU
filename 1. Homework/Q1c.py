import pandas as pd 
import matplotlib.pyplot as plt 

files = ['Q1cData/202501_en.ods', 'Q1cData/202502_en.ods', 'Q1cData/202503_en.ods']
data_frames = [pd.read_excel(file, engine='odf') for file in files]

# Combine all data (3 months), reset index
data = pd.concat(data_frames, ignore_index=True)

# Cleaning data

# Remove leading and trailing spaces from all string entries in the first row
data.columns = data.columns.str.strip() 

# Select first and second station
data_station1 = data['Taipei Main Station']
data_station2 = data['Ximen']

plt.figure(figsize=(8, 8))
plt.scatter(data_station1, data_station2)
plt.xlabel('Taipei Main Station Ridership')
plt.ylabel('Ximen Station Ridership')
plt.title('Ridership Correlation Between Taipei Main Station and Ximen\n(Jan-Mar 2025)')
plt.grid(True, alpha=0.3)

plt.show()

######## FOR MAKING THE AXIS EQUAL 
# def set_equal_axis_range():
#     # for the range 
#     min_value = min(min(data_station1), min(data_station2))
#     max_value = max(max(data_station1), max(data_station2))
#     # padding
#     plt.xlim(min_value * 0.9, max_value * 1.1)
#     plt.ylim(min_value * 0.9, max_value * 1.1)
    