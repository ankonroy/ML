# %%
import pandas as pd

df = pd.read_csv("homeprices.csv")
df

dummies = pd.get_dummies(df.town)
dummies

merged = pd.concat([df, dummies], axis = "columns")
merged

final = merged.drop(["town"], axis = "columns")
final

final = final.drop(["west windsor"], axis = "columns")
final


X = final.drop(["price"], axis = "columns")
X

y = final.price

from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X, y)

model.predict(X)

model.score(X, y)

model.predict([[3400,0,0]]) # 3400 sqr ft home in west windsor

model.predict([[2800,0,1]]) # 2800 sqr ft home in robbinsville

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

dfle = df
dfle.town = le.fit_transform(dfle.town)
dfle

X = dfle[['town','area']].values

X

y = dfle.price.values
y

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

ct = ColumnTransformer([('town', OneHotEncoder(), [0])], remainder = 'passthrough')

X = ct.fit_transform(X)
X = X[:,1:]
X

model.fit(X,y)
model.predict([[0,1,3400]]) # 3400 sqr ft home in west windsor
model.predict([[1,0,2800]]) # 2800 sqr ft home in robbinsville
# %%
