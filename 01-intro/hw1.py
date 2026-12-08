import pandas as pd
import numpy as np
#task1
print(pd.__version__)

df = pd.read_csv('car_fuel_efficiency_2026.csv')
#task2
print(df.shape)

print(df.columns)

#task3
print(df.fuel_type.nunique())

#task4
print(df.isnull().sum())

#task5
print(df[df['origin'] =='Asia'].fuel_efficiency_mpg.max())

#task6

median1 = df.horsepower.median()
mode = df.horsepower.mode().iloc[0]
#df['horsepower'] = df['horsepower'].fillna(mode)
median2 = df['horsepower'].fillna(mode).median()
print('before: ', median1, ' after: ', median2)

#task7
X = df[df['origin'] == 'Asia'][['vehicle_weight', 'model_year']][:7].to_numpy()
XTX = X.T @ X
y = [1100, 1300, 800, 900, 1000, 1100, 1200]
w = np.linalg.inv(XTX) @ X.T @ y
answer = sum(w)
print(answer)
