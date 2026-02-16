import pandas as pd
from sklearn.tree import DecisionTreeRegressor

data = pd.read_csv("dataset.csv")

X = data[["feature"]]
y = data["target"]

model = DecisionTreeRegressor()
model.fit(X, y)

print("Decision Tree model trained")
