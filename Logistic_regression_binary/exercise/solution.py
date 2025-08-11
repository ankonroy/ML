# %%
import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt
from sklearn import linear_model

df = pd.read_csv("HR_comma_sep.csv")



left = df[df.left==1]
left.shape

retained = df[df.left==0]
retained.shape

df.groupby('left').mean(numeric_only=True)

# pd.crosstab(df.salary,df.left).plot(kind='bar')
# pd.crosstab(df.Department,df.left).plot(kind='bar')

subdf = df[['satisfaction_level','average_montly_hours','promotion_last_5years','salary']]

subdf.head()
salary_dummies = pd.get_dummies(subdf.salary, prefix="salary")
df_with_dummies = pd.concat([subdf,salary_dummies],axis='columns')
df_with_dummies.head()

df_with_dummies.drop('salary',axis='columns',inplace=True)
df_with_dummies.head()

X = df_with_dummies
y = df.left

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size = 0.3)

from sklearn.linear_model import LogisticRegression
model = LogisticRegression()

model.fit(X_train, y_train)

model.predict(X_test)

model.score(X_test,y_test)
# %%