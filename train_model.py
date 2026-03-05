import pandas as pd
import pickle

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

dataset = pd.read_csv("PR.csv")

X = dataset[['YearsExperience']]
y = dataset['Salary']

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)

pickle.dump((model, poly), open("models/pr_model.pkl","wb"))

print("Polynomial Regression model saved")