import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
df = pd.DataFrame({
    "Experience_Years": [1,2,3,4,5,6,7,8,9,10],
    "Education_Level": [1,1,2,2,2,3,3,3,4,4],
    "Salary_LPA": [3,4,5,6,7,8,9,10,11,12]
})

x = df[["Experience_Years","Education_Level"]]
y = df["Salary_LPA"]

x_train,x_test,y_train,y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(x_train,y_train)
y_pred = model.predict(x_test)

mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
final_pred = model.predict([[50,10]])
print(final_pred)
