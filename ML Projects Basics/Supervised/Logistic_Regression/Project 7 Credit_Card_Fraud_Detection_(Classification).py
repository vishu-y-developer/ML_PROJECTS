import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score


data = {
    "amount": [500, 12000, 300, 45000, 700, 90000, 1000, 25000, 400, 80000],
    "transactions_today": [2, 15, 1, 25, 2, 30, 3, 20, 1, 35],
    "international": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    "fraud": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

x = df[["amount","transactions_today","international"]]
y = df["fraud"]

x_train,x_test,y_train,y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression()
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
acc = accuracy_score(y_test,y_pred)
conf = confusion_matrix(y_test,y_pred)
f1 = f1_score(y_test,y_pred)
rec = recall_score(y_test,y_pred)
precision = precision_score(y_test,y_pred)

print("Confusion Matrix:\n", conf)
print("Precision:", precision)
print("Recall:", rec)
print("F1 Score:", f1)

new = pd.DataFrame({
    "amount" : [65000],
    "transactions_today" : [28],
    "international" : [1]
})

prediction = model.predict(new)
if(prediction[0]==1):
    print("Fraud")
else:
    print("not_fraud")