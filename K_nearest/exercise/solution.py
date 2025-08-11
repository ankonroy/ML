# %%
from sklearn.datasets import load_digits
import matplotlib.pyplot as plt
import pandas as pd

digits = load_digits()

dir(digits)
digits.target_names
df = pd.DataFrame(digits.data, digits.target)
df.head()

df['target'] = digits.target


from sklearn.model_selection import train_test_split

X = df.drop(['target'], axis='columns')
y = df.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2)

from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=3)

knn.fit(X_train, y_train)
knn.score(X_test, y_test)
# %%
