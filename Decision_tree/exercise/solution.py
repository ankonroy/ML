# %%
import pandas as pd

df = pd.read_csv("titanic.csv")
df.head()

inputs = df.drop('Survived', axis='columns')
target = df['Survived']

from sklearn.preprocessing import LabelEncoder

le_sex = LabelEncoder()

inputs['sex_n'] = le_sex.fit_transform(inputs['Sex'])

inputs.head()

inputs_n = inputs.drop(['PassengerId','Name','SibSp', 'Parch', 'Ticket', 'Cabin', 'Sex', 'Embarked'],axis='columns')

inputs_n['Age'] = inputs_n['Age'].fillna(inputs_n['Age'].mean())
# inputs_n['Age'] = inputs_n['Age'].dropna()
inputs_n
target

from sklearn import tree
from sklearn.model_selection import train_test_split
model = tree.DecisionTreeClassifier()

X_train, X_test, y_train, y_test = train_test_split(inputs_n, target, test_size = 0.2)

model.fit(X_train, y_train)

model.score(X_test,y_test)
# model.score(X_train,y_train)
# %%