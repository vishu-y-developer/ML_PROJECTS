import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score

data = {
    "Age": [22, 25, 47, 52, 46, 56, 55, 60, 30, 35],
    "Salary": [25000, 30000, 50000, 70000, 60000, 80000, 75000, 90000, 35000, 40000],
    "Purchased": [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
}

df = pd.DataFrame(data)
print(df)

X = df[["Age","Salary"]]
y = df["Purchased"]
scaler = StandardScaler()
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = KNeighborsClassifier(n_neighbors=3)

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
new_customer = [[40, 65000]]

new_customer_scaled = scaler.transform(new_customer)

new_prediction = model.predict(new_customer_scaled)

print("New Customer Prediction:", new_prediction)

if new_prediction[0] == 1:
    print("Customer will purchase")
else:
    print("Customer will not purchase")

