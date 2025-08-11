# %%
import pandas as pd
from sklearn.datasets import load_iris
iris = load_iris()

dir(iris)

iris.target

# %matplotlib inline
import matplotlib.pyplot as plt

# plt.gray() 
# for i in range(4):
#     plt.matshow(digits.images[i])

df = pd.DataFrame(iris.data)
df.head()

df['target'] = iris.target

df[50:70]

X = df.drop('target',axis='columns')
y = df.target

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=40)
model.fit(X_train, y_train)

model.score(X_test, y_test)

y_predicted = model.predict(X_test)

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_predicted)
cm

import matplotlib.pyplot as plt
import seaborn as sn
plt.figure(figsize=(10,7))
sn.heatmap(cm, annot=True)
plt.xlabel('Predicted')
plt.ylabel('Truth')

# %%