import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model

df = pd.read_csv('canada_per_capita_income.csv')

# plot code

plt.xlabel('Year')
plt.ylabel('Income')
plt.plot(df['year'], df['per capita income (US$)'])
plt.show()

reg = linear_model.LinearRegression()
reg.fit(df[['year']], df['per capita income (US$)'])

print(reg.predict([[2020]]))

# answer is 41288.69409442