import pandas as pd
data = pd.read_csv('health.csv')
print(data.head())
print(data.tail())
print(data.shape)
print(data.describe())
print(data.info())
print(data.size)
print(data.isna())
