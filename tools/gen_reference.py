import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# 8 rows, 2 features. Relationship: y = x0 + 2*x1 + 1
X = np.array([
    [0.0, 0.0],
    [1.0, 1.0],
    [2.0, 0.0],
    [0.0, 2.0],
    [0.0, 0.0],
    [1.0, 1.0],
    [2.0, 0.0],
    [0.0, 2.0]
])
y = np.array([1.0, 4.0, 3.0, 5.0, 1.0, 4.0, 3.0, 5.0])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LinearRegression()
model.fit(X_scaled, y)

print("--- Scikit-Learn Reference ---")
print(f"Coefficients: {model.coef_}")
print(f"Intercept:    {model.intercept_}")
print("\n--- C++ Snippet ---")
for i, row in enumerate(X):
    print(f"X({i}, 0) = {row[0]}; X({i}, 1) = {row[1]};")