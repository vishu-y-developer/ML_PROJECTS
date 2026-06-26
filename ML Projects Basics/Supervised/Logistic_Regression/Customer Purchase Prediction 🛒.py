import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
df = pd.DataFrame({
    "Age": [18,22,25,28,32,35,40,45,50,55],
    "Salary": [15000,20000,25000,30000,40000,50000,60000,70000,80000,90000],
    "Purchased": [0,0,0,0,1,1,1,1,1,1]
})
X = df[["Age", "Salary"]]
y = df["Purchased"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
new_customer = pd.DataFrame({
    "Age": [30],
    "Salary": [35000]
})

prediction = model.predict(new_customer)

print("Prediction:", prediction)