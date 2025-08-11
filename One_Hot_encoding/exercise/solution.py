# %%
import pandas as pd

df = pd.read_csv("carprices.csv")
df

dummies = pd.get_dummies(df["Car Model"])
dummies

merged = pd.concat([df, dummies], axis = "columns")
merged

final = merged.drop(["Car Model"], axis = "columns")
final

final = final.drop(["Mercedez Benz C class"], axis = "columns")
final


X = final.drop(["Sell Price($)"], axis = "columns")
X

y = final["Sell Price($)"]

from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X, y)

model.predict(X)

model.score(X, y)

model.predict([[45000,4,0,0]])

model.predict([[86000,7,0,1]])
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

dfle = df
df
dfle["Car Model"] = le.fit_transform(dfle["Car Model"])
dfle

X = dfle[['Car Model','Mileage', "Age(yrs)"]].values

X
y = dfle["Sell Price($)"].values
y

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

ct = ColumnTransformer([('Car Model', OneHotEncoder(), [0])], remainder = 'passthrough')


X = ct.fit_transform(X)
X = X[:,1:]
X

model.fit(X,y)
model.predict([[0,1,45000,4]])

model.predict([[1,0,86000,7]])
# %%

