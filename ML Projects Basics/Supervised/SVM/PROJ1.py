import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

data = {
    "Age": [22, 25, 47, 52, 46, 56, 55, 60, 30, 35],
    "Salary": [25000, 30000, 50000, 70000, 60000, 80000, 75000, 90000, 35000, 40000],
    "Purchased": [0, 0, 1, 1, 1, 1, 1, 1, 0, 0],
}

df = pd.DataFrame(data)


X = df[["Age", "Salary"]]
y = df["Purchased"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = SVC(kernel="linear")

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Precision:", precision_score(y_test, y_pred))

print("Recall:", recall_score(y_test, y_pred))

print("F1 Score:", f1_score(y_test, y_pred))

# New Customer Prediction

new_customer = [[40, 65000]]

new_customer_scaled = scaler.transform(new_customer)

prediction = model.predict(new_customer_scaled)

print("Prediction:", prediction)

if prediction[0] == 1:
    print("Customer will purchase")
else:
    print("Customer will not purchase")

prediction = model.predict
