# %%

from sklearn.datasets import load_iris
import matplotlib.pyplot as plt

iris = load_iris()

iris
dir(iris)

# plt.gray()

# for i in range(5):
#     plt.matshow(digits.images[i])


from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter = 1000)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size = 0.2)

model.fit(X_train, y_train)

model.score(X_test, y_test)

from sklearn.metrics import confusion_matrix

y_predicted = model.predict(X_test)

cm = confusion_matrix(y_test, y_predicted)
cm

import seaborn as sn
plt.figure(figsize = (10, 7))
sn.heatmap(cm, annot = True)
plt.xlabel('Predicted')
plt.ylabel('Truth')

# %%