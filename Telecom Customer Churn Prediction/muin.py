import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load Dataset
df = pd.read_csv("telecom_churn.csv")

# Basic EDA
print(df.head())

df.info()

print(df.describe())

print(df.isnull().sum())

print(df["Churn"].value_counts())

# Business Analysis
print(df["Contract"].value_counts())

print(df["Payment_Method"].value_counts())

print(df["Internet_Service"].value_counts())

print(df.groupby("Churn")["Support_Calls"].mean())

print(df.groupby("Churn")["Payment_Delay"].mean())

print(df.groupby("Churn")["Tenure"].mean())

# Encoding
df["Gender"] = df["Gender"].map({
    "Male": 1,
    "Female": 0
})

df["Partner"] = df["Partner"].map({
    "Yes": 1,
    "No": 0
})

df["Dependents"] = df["Dependents"].map({
    "Yes": 1,
    "No": 0
})

df["Phone_Service"] = df["Phone_Service"].map({
    "Yes": 1,
    "No": 0
})

df["Internet_Service"] = df["Internet_Service"].map({
    "No": 0,
    "DSL": 1,
    "Fiber optic": 2
})

df["Contract"] = df["Contract"].map({
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
})

df["Payment_Method"] = df["Payment_Method"].map({
    "Electronic check": 0,
    "Mailed check": 1,
    "Bank transfer": 2,
    "Credit card": 3
})

# Features and Target
X = df.drop(
    ["Customer_ID", "Churn"],
    axis=1
)

y = df["Churn"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling (For Logistic Regression)
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# Logistic Regression
model = LogisticRegression()

model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

print("\n===== Logistic Regression =====")

print("Accuracy:",
      accuracy_score(y_test, y_pred))

print(confusion_matrix(y_test, y_pred))

print(classification_report(y_test, y_pred))

# Decision Tree
tree_model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

tree_model.fit(X_train, y_train)

tree_pred = tree_model.predict(X_test)

print("\n===== Decision Tree =====")

print("Accuracy:",
      accuracy_score(y_test, tree_pred))

print(confusion_matrix(y_test, tree_pred))

print(classification_report(y_test, tree_pred))

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("\n===== Random Forest =====")

print("Accuracy:",
      accuracy_score(y_test, rf_pred))

print(confusion_matrix(y_test, rf_pred))

print(classification_report(y_test, rf_pred))

# Model Comparison
print("\n===== Model Comparison =====")

print("Logistic Regression:",
      accuracy_score(y_test, y_pred))

print("Decision Tree:",
      accuracy_score(y_test, tree_pred))

print("Random Forest:",
      accuracy_score(y_test, rf_pred))

# Feature Importance
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

print("\n===== Feature Importance =====")

print(
    feature_importance.sort_values(
        by="Importance",
        ascending=False
    )
)

# New Customer Prediction
new_customer = pd.DataFrame({
    "Gender": [1],
    "Senior_Citizen": [0],
    "Partner": [0],
    "Dependents": [0],
    "Tenure": [3],
    "Phone_Service": [1],
    "Internet_Service": [2],
    "Contract": [0],
    "Monthly_Charges": [95],
    "Total_Charges": [285],
    "Payment_Method": [0],
    "Support_Calls": [8],
    "Payment_Delay": [15]
})

# Logistic Regression Prediction
prediction = model.predict(
    scaler.transform(new_customer)
)

# Decision Tree Prediction
prediction2 = tree_model.predict(
    new_customer
)

# Random Forest Prediction
prediction3 = rf_model.predict(
    new_customer
)

print("\n===== New Customer Prediction =====")

if prediction3[0] == 1:
    print("Customer likely to churn")
else:
    print("Customer likely to stay")

    