# %%
import numpy as np
import pandas as pd

import math

df = pd.read_csv("test_scores.csv")

print(df)

def gradient_descent(x, y):
    m_curr = b_curr = 0
    # iteration = 100
    n = len(x)

    learning_rate = 0.0002
    prev_cost = 0
    flag = False

    while (not flag):
        y_pred = m_curr * x + b_curr

        cost = (1 / n) * sum([val * val for val in (y - y_pred)])
        md = -(2 / n) * sum(x * (y - y_pred))
        bd = -(2 / n) * sum((y - y_pred))
        m_curr = m_curr - learning_rate * md
        b_curr = b_curr - learning_rate * bd

        flag = math.isclose(prev_cost, cost)
        prev_cost = cost
        # print("m {}, b {}, cost {} ".format(m_curr,b_curr,cost))

    print(m_curr, b_curr)
    return m_curr, b_curr



x = np.array(df["math"])
y = np.array(df["cs"])

print(x, y)

m, b = gradient_descent(x,y)

import matplotlib.pyplot as plt
plt.scatter(x, y)
plt.plot(x, m * x + b)

# %%
