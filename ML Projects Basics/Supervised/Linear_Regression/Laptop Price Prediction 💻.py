import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

df = pd.DataFrame({
    "RAM_GB": [4,8,8,16,16,32,32,64],
    "Storage_GB": [128,256,512,512,1024,1024,2048,2048],
    "Processor_Score": [3,4,5,6,7,8,9,10],
    "Price_Thousands": [25,35,45,55,65,80,95,120]
})

x = df[["RAM_GB","Storage_GB","Processor_Score"]]
y = df[["Price_Thousands"]]

x_train,x_test,y_train,y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)
model = LinearRegression()
model.fit(x_train,y_train)
print(model.coef_)
print(model.intercept_)
y_predict = model.predict(x_test)
mae = mean_absolute_error(y_test,y_predict)
mse = mean_squared_error(y_test,y_predict)
rmse = mse**0.5
new_laptop = pd.DataFrame({
    "RAM_GB": [16],
    "Storage_GB": [512],
    "Processor_Score": [7]
})

prediction = model.predict(new_laptop)

print(prediction)  