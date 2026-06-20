import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import CountVectorizer

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

df = pd.read_csv("spam.csv")

print(df.head())

print(df.info())
print(df.describe())
print(df.isnull().sum())
print(df.head())
print(df.shape)
print(df["Label"].value_counts())

X = df["Message"]

y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

vectorizer = CountVectorizer()

X_train_vec = vectorizer.fit_transform(
    X_train
)

X_test_vec = vectorizer.transform(
    X_test
)

model = MultinomialNB()

model.fit(
    X_train_vec,
    y_train
)

y_pred = model.predict(
    X_test_vec
)

print(
    accuracy_score(
        y_test,
        y_pred
    )
)

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)

print(
    classification_report(
        y_test,
        y_pred
    )
)

new_message = [
    "win free iphone now"
]

new_message_vec = vectorizer.transform(
    new_message
)

prediction = model.predict(
    new_message_vec
)

print(prediction)

