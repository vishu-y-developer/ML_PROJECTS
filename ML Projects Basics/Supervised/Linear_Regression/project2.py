import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
df = pd.DataFrame({
    "Size_sqft": [500, 700, 900, 1100, 1300, 1500, 1700, 1900],
    "Bedrooms": [1, 2, 2, 3, 3, 3, 4, 4],
    "Age_Years": [10, 8, 6, 5, 4, 3, 2, 1],
    "Price_Lakhs": [25, 35, 45, 55, 65, 75, 85, 95]
})
X = df[["Size_sqft","Bedrooms","Age_Years"]]
y = df["Price_Lakhs"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = LinearRegression()
model.fit(X_train,y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5

new_pred = model.predict([[5, 80]])
print("Prediction:", new_pred)