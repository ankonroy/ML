import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt
from sklearn import linear_model

df = pd.read_csv('homeprices.csv')

median_bedroom = math.floor(df.bedrooms.median())

# print(median_bedroom)

df.bedrooms = df.bedrooms.fillna(median_bedroom)

# print(df.to_string())
reg = linear_model.LinearRegression()

reg.fit(df[['area', 'bedrooms', 'age']], df.price)

print(reg.predict([[3000, 3, 5]]))
