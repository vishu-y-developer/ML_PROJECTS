import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

data = {
    "Message": [
        "win free money now",
        "claim your lottery prize",
        "urgent winner call now",
        "free offer just for you",
        "hello bro how are you",
        "meeting at 5 pm",
        "project report is ready",
        "let us study machine learning",
        "free cash reward",
        "congratulations you won lottery",
        "assignment submission tomorrow",
        "team meeting today",
    ],
    "Label": [
        "spam",
        "spam",
        "spam",
        "spam",
        "ham",
        "ham",
        "ham",
        "ham",
        "spam",
        "spam",
        "ham",
        "ham",
    ],
}

df = pd.DataFrame(data)

X = df["Message"]
y = df["Label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
vectorizer = CountVectorizer()
X_train_vectorized = vectorizer.fit_transform(X_train)

X_test_vectorized = vectorizer.transform(X_test)

model = MultinomialNB()

model.fit(X_train_vectorized, y_train)
y_pred = model.predict(X_test_vectorized)
print("Predictions:", y_pred)
print("Actual:", y_test.values)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, pos_label="spam"))
print("Recall:", recall_score(y_test, y_pred, pos_label="spam"))
print("F1 Score:", f1_score(y_test, y_pred, pos_label="spam"))

new_message = ["free lottery winner"]

new_message_vectorized = vectorizer.transform(new_message)

new_prediction = model.predict(new_message_vectorized)

print("New Message Prediction:", new_prediction)

if new_prediction[0] == "spam":
    print("This message is Spam")
else:
    print("This message is Ham")
