# %%
from sklearn.datasets import load_digits
import matplotlib.pyplot as plt
import pandas as pd

digits = load_digits()

dir(digits)
digits.target_names
df = pd.DataFrame(digits.data, digits.target)
df.head()

df['target'] = df['target'] = digits.target


from sklearn.model_selection import train_test_split

X = df.drop(['target'], axis='columns')
y = df.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2)

from sklearn.svm import SVC

rbf_model = SVC(kernel='rbf')

rbf_model.fit(X_train, y_train)
rbf_model.score(X_test, y_test)
# %%
linear_model = SVC(kernel='linear')

linear_model.fit(X_train,y_train)
linear_model.score(X_test,y_test)
# %%
