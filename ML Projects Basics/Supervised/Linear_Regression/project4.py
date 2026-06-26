import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error

import pandas as pd

df = pd.DataFrame({
    "Engine_CC": [800,1000,1200,1400,1600,1800,2000,2200],
    "Car_Age": [10,9,8,7,6,5,4,3],
    "Mileage": [25,23,21,19,17,15,13,11],
    "Price_Lakhs": [2,3,4,5,6,7,8,9]
})

x = df[["Engine_CC","Car_Age","Mileage"]]
y = df["Price_Lakhs"]

x_train,x_test,y_train,y_test = train_test_split(
    x,
    y,
    test_size= 0.,
    random_state=42
)

model = LinearRegression()
model.fit(x,y)
y_pred = model.predict(x_test)
mae = mean_absolute_error(y_test,y_pred)
mse = mean_absolute_error(y_test,y_pred)
rms = mse**5
new = pd.DataFrame({
    "Engine_CC": [1203],
    "Car_Age": [25],
    "Mileage": [100],
})
final_pred = model.predict(new)
