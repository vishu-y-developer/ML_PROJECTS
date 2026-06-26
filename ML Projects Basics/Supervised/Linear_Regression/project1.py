# 1. imports
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 2. data
df = pd.DataFrame({
    "Hours": [1,2,3,4,5,6,7,8],
    "Attendance": [60,65,70,75,80,85,90,95],
    "Marks": [20,30,40,50,60,70,80,90]
})

# 3. X and y
X = df[["Hours", "Attendance"]]
y = df["Marks"]

# 4. train test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 5. model
model = LinearRegression()

# 6. train
model.fit(X_train, y_train)

# 7. predict
y_pred = model.predict(X_test)

# 8. evaluate
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)

# 9. new prediction
new_pred = model.predict([[5, 80]])
print("Prediction:", new_pred)
