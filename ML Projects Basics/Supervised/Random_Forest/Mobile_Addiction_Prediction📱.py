import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

data = {
    "daily_screen_time": [2, 8, 1, 10, 3, 9, 2, 11, 4, 12],
    "social_media_hours": [1, 5, 0, 6, 1, 5, 1, 7, 2, 8],
    "notifications_per_day": [20, 150, 10, 200, 30, 180, 25, 220, 40, 250],
    "sleep_hours": [8, 5, 9, 4, 8, 5, 8, 4, 7, 3],
    "addicted": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

X = df[["daily_screen_time","social_media_hours","notifications_per_day","sleep_hours"]]
y = df["addicted"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

new_data = pd.DataFrame({
    "daily_screen_time": [10],
    "social_media_hours": [6],
    "notifications_per_day": [190],
    "sleep_hours": [4]
})

prediction = model.predict(new_data)

if prediction[0] == 1:
    print("m")
else:
    print("nm")

