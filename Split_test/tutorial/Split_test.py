# %%
import pandas as pd
df = pd.read_csv("carprices.csv")
df.head()

import matplotlib.pyplot as plt
# matplotlib inline

# plt.scatter(df['Mileage'],df['Sell Price($)'])
# plt.scatter(df['Age(yrs)'],df['Sell Price($)'])

X = df[['Mileage','Age(yrs)']]
y = df['Sell Price($)']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3)
X_train
X_test

y_train
y_test

from sklearn.linear_model import LinearRegression
clf = LinearRegression()
clf.fit(X_train, y_train)

# print(clf.predict(X_test))
# print(y_test)

clf.score(X_test, y_test)
# %%
