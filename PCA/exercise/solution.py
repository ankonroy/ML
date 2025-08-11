# %%
import pandas as pd
import numpy as np

df = pd.read_csv("heart.csv")

df.head()

# sex_dummies = pd.get_dummies(df["Sex"])
df.Sex = df.Sex.map({ "M": 1, "F": 0})
chest_pain_dummies = pd.get_dummies(df["ChestPainType"])
resting_ecg_dummies = pd.get_dummies(df["RestingECG"])
exercise_angina_dummies = pd.get_dummies(df["ExerciseAngina"])
st_slope_dummies = pd.get_dummies(df["ST_Slope"])
df = pd.concat([df, chest_pain_dummies, resting_ecg_dummies, exercise_angina_dummies, st_slope_dummies], axis='columns')

df.drop(["ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope", "N", "Up", "ASY"], axis = 'columns', inplace = True)

df.head()
df.shape

df.describe()

df.isna().any()

X = df.drop(columns=["HeartDisease"])
y = df["HeartDisease"]

X.isna().any()

# from sklearn.preprocessing import StandardScaler

# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)
# X_scaled

X_scaled = X

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size = 0.2, random_state = 30)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter = 1000)
model.fit(X_train, y_train)

model.score(X_test, y_test)



from sklearn.decomposition import PCA

pca = PCA(0.99)
X_pca = pca.fit_transform(X)
X_pca.shape

pca.explained_variance_ratio_
pca.n_components_

X_pca

X_train_pca, X_test_pca, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=30)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter = 1000)
model.fit(X_train_pca, y_train)
model.score(X_test_pca, y_test)

pca = PCA(n_components = 7)
X_pca = pca.fit_transform(X)
X_pca.shape

pca.explained_variance_ratio_

X_train_pca, X_test_pca, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=30)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_pca, y_train)
model.score(X_test_pca, y_test)
# %%
