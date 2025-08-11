# %%
import pandas as pd
from sklearn import datasets

wine = datasets.load_wine()

dir(wine)
wine.data
wine.feature_names
wine.frame
wine.target_names

df = pd.DataFrame(wine.data, columns = wine.feature_names)
df

inputs = df
target = pd.DataFrame(wine.target, columns = ['target'])

inputs
target
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(inputs, target, test_size = 0.3)

from sklearn.naive_bayes import GaussianNB
model = GaussianNB()

model.fit(X_train,y_train)

model.score(X_test,y_test)



from sklearn.model_selection import cross_val_score
cross_val_score(GaussianNB(),X_train, y_train, cv = 5)



# from sklearn.feature_extraction.text import CountVectorizer
# v = CountVectorizer()
# X_train_count = v.fit_transform(X_train.values)
# X_train_count.toarray()[:2]

from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB()
model.fit(X_train, y_train)
model.score(X_test,y_test)
# %%