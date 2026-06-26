import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = {
    "income": [25000, 40000, 60000, 80000, 20000, 90000, 30000, 75000, 50000, 100000],
    "age": [22, 25, 35, 45, 21, 50, 24, 40, 30, 55],
    "loan_amount": [200000, 300000, 500000, 700000, 250000, 800000, 350000, 650000, 400000, 900000],
    "credit_score": [550, 620, 700, 750, 500, 780, 580, 720, 660, 800],
    "approved": [0, 0, 1, 1, 0, 1, 0, 1, 1, 1]
}

df = pd.DataFrame(data)
x = df[["income","age","loan_amount","credit_score",]]
y = df["approved"]
x_train,x_test,y_train,y_test = train_test_split(
    x,
    y,
    test_size=0.20,
    random_state=42
)
model = LogisticRegression()
model.fit(x_train,y_train)



y_pred = model.predict(x_test)
acc_score = accuracy_score(y_test,y_pred)

print("Accuracy:", acc_score)
new_customer = pd.DataFrame({
    "income": [11000],
    "age": [60],
    "loan_amount": [450000],
    "credit_score":[550]
})

prediction = model.predict(new_customer)

print("Prediction:", prediction)