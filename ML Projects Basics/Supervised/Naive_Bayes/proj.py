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

# Step 1: Dataset
data = {
    "Message": [
        "win free money now",
        "hello bro how are you",
        "claim your free prize",
        "meeting at 5 pm",
        "urgent lottery winner",
        "let us study machine learning",
        "free offer just for you",
        "project report is ready",
    ],
    "Label": ["spam", "ham", "spam", "ham", "spam", "ham", "spam", "ham"],
}

df = pd.DataFrame(data)
print(df)


# Step 2: X and y
X = df["Message"]
y = df["Label"]


# Step 3: Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)


# Step 4: Text to Numbers
vectorizer = CountVectorizer()

X_train_vectorized = vectorizer.fit_transform(X_train)

X_test_vectorized = vectorizer.transform(X_test)


# Step 5: Model
model = MultinomialNB()


# Step 6: Train Model
model.fit(X_train_vectorized, y_train)


# Step 7: Predict
y_pred = model.predict(X_test_vectorized)


# Step 8: Evaluation
print("Predictions:", y_pred)
print("Actual:", y_test.values)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, pos_label="spam"))
print("Recall:", recall_score(y_test, y_pred, pos_label="spam"))
print("F1 Score:", f1_score(y_test, y_pred, pos_label="spam"))


# Step 9: New Message Prediction
new_message = ["free lottery prize"]

new_message_vectorized = vectorizer.transform(new_message)

new_prediction = model.predict(new_message_vectorized)

print("New Message Prediction:", new_prediction)

if new_prediction[0] == "spam":
    print("This message is Spam")
else:
    print("This message is Ham")
