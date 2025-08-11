# %%
import pandas as pd
import numpy as np

df = pd.read_csv("heart.csv")

df.Sex = df.Sex.map({ "M": 1, "F": 0})
df.ExerciseAngina = df.ExerciseAngina.map({ "Y": 1, "N": 0})
df.ST_Slope = df.ST_Slope.map({ "Flat": 1, "Up": 2, "Down": 0})
df.RestingECG = df.RestingECG.map({ "Normal": 1, "LVH": 2, "ST": 0})
df.ChestPainType = df.ChestPainType.map({ "ASY": 1, "NAP": 2, "ATA": 0, "TA": 3})
# df.ChestPainType.value_counts()
df.head()
df.shape
df = df[(df.RestingBP <= (df.RestingBP.mean() + 3 * df.RestingBP.std())) & (df.RestingBP >= (df.RestingBP.mean() - 3 * df.RestingBP.std()))]
df = df[(df.Cholesterol <= (df.Cholesterol.mean() + 3 * df.Cholesterol.std())) & (df.Cholesterol >= (df.Cholesterol.mean() - 3 * df.Cholesterol.std()))]
df = df[(df.MaxHR <= (df.MaxHR.mean() + 3 * df.MaxHR.std())) & (df.MaxHR >= (df.MaxHR.mean() - 3 * df.MaxHR.std()))]

df.shape


X = df.drop(columns=["HeartDisease"])
y = df["HeartDisease"]



from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size = 0.2, random_state = 30)

# Train a model using standalone support vector machine and then using bagging

from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score

scores = cross_val_score(SVC(), X, y, cv = 5)
scores.mean()

# Use bagging now with svm

from sklearn.ensemble import BaggingClassifier, RandomForestClassifier

bag_model = BaggingClassifier(
    estimator = SVC(),
    n_estimators = 100,
    max_samples=0.9,
    oob_score=True,
    random_state=0
)

scores = cross_val_score(bag_model, X, y, cv = 5)
scores.mean()

from sklearn.tree import DecisionTreeClassifier

scores = cross_val_score(DecisionTreeClassifier(random_state = 0), X, y, cv = 5)
scores.mean()

bag_model = BaggingClassifier(
    estimator = DecisionTreeClassifier(),
    n_estimators = 100,
    max_samples=0.9,
    oob_score=True,
    random_state=0
)

scores = cross_val_score(bag_model, X, y, cv = 5)
scores.mean()

scores = cross_val_score(RandomForestClassifier(random_state = 0), X, y, cv = 5)
scores.mean()

# %%

