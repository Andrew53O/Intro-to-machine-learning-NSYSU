import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
"""
function takes filenames of excel files, and the name of targeted sheet, read excel file and return concatnated data in type:pd.DataFrame 
args:
    file_names: names of targed files
    sheet_names: names of targed sheet in the file
return:
    concatnated DataFrame
"""
def read_data(file_names:list, sheet_name:str):
    df_list = []
    for name in file_names:
        name = os.getcwd() + '\\' + name
        df_list.append(pd.read_excel(name, sheet_name, engine='odf'))
    df = pd.concat(df_list, ignore_index=True)
    return df

def drop_date(df):
    df = df.drop("　　　　車站日期", axis=1)

def moving_avg(arr:np.ndarray, window_width):
    arr_ma = np.zeros(len(arr)-window_width+1)
    for i in range(0, len(arr)- window_width + 1):
        arr_ma[i] = sum(x for x in arr[i:i+window_width])/window_width
    return arr_ma

def line_plot(arr):

    index = range(len(arr))
    plt.plot(index, arr, 'ro-')  # 依序填入資料
    
WINDOW_SIZE = 10
paths = ["1. Homework\\Q2Data\\202501_cht.ods","1. Homework\\Q2Data\\202502_cht.ods","1. Homework\\Q2Data\\202503_cht.ods"]
#print(os.path.exists('.\\Q2Data'))
df =read_data(paths, "出站資料")
df = df.drop("　　　　車站日期", axis=1)
arr = df["松山機場"].to_numpy()

print(arr)
index1 = range((len(arr)-WINDOW_SIZE+1))
plt.plot(index1,arr[:len(arr)-WINDOW_SIZE+1], 'r-', label = 'Original')

ma = moving_avg(arr,WINDOW_SIZE)
index2 = range((len(ma)))
plt.plot(index2,ma, 'g-', label =f'Moving Average (window size={WINDOW_SIZE})')
plt.legend()
plt.title("Number of Exits at Station 松山機場(TPE Intl. Airport)")
plt.show()
#line_plot(moving_avg(arr,5))
