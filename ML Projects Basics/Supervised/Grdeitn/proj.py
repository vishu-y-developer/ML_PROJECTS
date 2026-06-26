import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

data = {
    "Age": [22, 25, 28, 30, 35, 40, 45, 50, 55, 60, 27, 33, 48, 52, 38],
    "Income": [
        20000,
        25000,
        30000,
        35000,
        45000,
        55000,
        65000,
        75000,
        85000,
        95000,
        28000,
        42000,
        70000,
        82000,
        50000,
    ],
    "LoanApproved": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1],
}

df = pd.DataFrame(data)

X = df[
    [
        "Age",
        "Income",
    ]
]

y = df["LoanApproved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = GradientBoostingClassifier(n_estimators=50, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Precision:", precision_score(y_test, y_pred))

print("Recall:", recall_score(y_test, y_pred))

print("F1 Score:", f1_score(y_test, y_pred))


new_customer = pd.DataFrame({"Age": [32], "Income": [40000]})

prediction = model.predict(new_customer)

if prediction[0] == 1:
    print("y")
else:
    print("n")
