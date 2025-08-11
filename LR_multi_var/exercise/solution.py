import pandas as pd
import numpy as np
import math
# import matplotlib.pyplot as plt
from sklearn import linear_model
from word2number import w2n

df = pd.read_csv('hiring.csv')
# print(df.to_string())

# median_bedroom = math.floor(df.bedrooms.median())

df.experience = df.experience.fillna('zero')
test_scr_med = df['test_score(out of 10)'].median()
df['test_score(out of 10)'] = df['test_score(out of 10)'].fillna(np.floor(test_scr_med))
df.experience = [w2n.word_to_num(x) for x in df.experience]
# print(df)

# print(df.to_string())
reg = linear_model.LinearRegression()

reg.fit(df[['experience', 'test_score(out of 10)', 'interview_score(out of 10)']], df['salary($)'])

pre_data = [[2, 9, 6], [12, 10, 10]]

print(reg.predict(pre_data))

# answer is 53205.96797671 & 92002.18340611