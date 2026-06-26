import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
data = {
    "hours_played": [2, 5, 8, 1, 10, 7, 3, 12, 4, 15],
    "days_active": [5, 20, 40, 3, 60, 35, 10, 80, 15, 100],
    "in_game_purchases": [0, 2, 5, 0, 7, 4, 1, 10, 2, 12],
    "friends_added": [1, 5, 10, 0, 15, 8, 2, 20, 4, 25],
    "leave_game": [1, 0, 0, 1, 0, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

X = df[["hours_played","days_active","in_game_purchases","friends_added"]]
Y = df["leave_game"]

X_train,X_test,Y_train,Y_test = train_test_split(
    X,
    Y,
    test_size= 0.20,
    random_state=42
)

model = DecisionTreeClassifier()

model.fit(X_train,Y_train)
y_pred = model.predict(X_test)

confusion = confusion_matrix(Y_test,y_pred)
accuracy  = accuracy_score(Y_test,y_pred)
precision = precision_score(Y_test,y_pred)
recall = recall_score(Y_test,y_pred)
f1 = f1_score(Y_test,y_pred)

print("Accuracy:", accuracy)
print("Confusion Matrix:\n", confusion)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

New_player =  pd.DataFrame({
    "hours_played": [2, 10, 1, 15, 4],
    "days_active": [4, 60, 2, 100, 12],
    "in_game_purchases": [0, 7, 0, 12, 1],
    "friends_added": [1, 15, 0, 25, 3]
})

prediction = model.predict(New_player)
print(prediction)
for i in prediction:
     
    if(i==1):
        print("LE")
    else:
        print("not")