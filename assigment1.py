import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
# Load California housing dataset
housing = fetch_california_housing(as_frame=True)
X = housing.data
y = housing.target
print(X.head())
print(X.info())
print(X.describe())
# Distribution of features
X.hist(bins=30, figsize=(12, 10))
plt.tight_layout()
plt.show()

# Distribution of target
plt.hist(y, bins=30, color='orange')
plt.title("Target: Median House Value Distribution")
plt.show()
# Combine X and y for correlation
df = X.copy()
df['MedHouseVal'] = y

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
# Missing values
print(X.isnull().sum())

# Quick outlier check (boxplot)
plt.figure(figsize=(12, 6))
sns.boxplot(data=df, orient="h")
plt.title("Outlier Check")
plt.show()
# Add intercept column
X_b = np.c_[np.ones((X.shape[0], 1)), X]

# Closed-form solution
theta_closed_form = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)
print("Closed-form coefficients (θ):")
print(theta_closed_form)
lin_reg = LinearRegression()
lin_reg.fit(X, y)

print("Intercept (bias):", lin_reg.intercept_)
print("Coefficients:", lin_reg.coef_)
print("Closed-form solution θ:", theta_closed_form)
print("Sklearn LinearRegression θ:", [lin_reg.intercept_, *lin_reg.coef_])
