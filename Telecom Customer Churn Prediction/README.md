# Telecom Customer Churn Prediction using Machine Learning

## Project Overview
This project predicts whether a telecom customer is likely to leave the company or stay.

- `Churn = 1` → Customer may leave
- `Churn = 0` → Customer may stay

This is an industry-style machine learning project covering data preprocessing, EDA, encoding, scaling, model training, model comparison, evaluation, and new customer prediction.

## Problem Statement
Telecom companies lose revenue when customers cancel their services. The goal of this project is to identify high-risk customers early so the company can take retention actions.

## Dataset Features

| Column | Description |
|---|---|
| Customer_ID | Unique customer identifier |
| Gender | Male/Female |
| Senior_Citizen | 1 if senior citizen, else 0 |
| Partner | Whether customer has a partner |
| Dependents | Whether customer has dependents |
| Tenure | Number of months customer stayed |
| Phone_Service | Whether phone service is active |
| Internet_Service | DSL, Fiber optic, or No internet |
| Contract | Month-to-month, One year, or Two year |
| Monthly_Charges | Monthly bill amount |
| Total_Charges | Total amount charged |
| Payment_Method | Payment method used |
| Support_Calls | Number of support calls |
| Payment_Delay | Payment delay in days |
| Churn | Target variable |

## ML Workflow

1. Load dataset
2. Basic EDA
3. Check missing values
4. Encode categorical columns
5. Feature engineering
6. Train-test split
7. Feature scaling
8. Train multiple models
9. Compare model performance
10. Evaluate best model
11. Predict churn for new customer
12. Save final model

## Models To Use

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report

## Important Concepts Covered

- Classification
- Encoding
- Scaling
- Train-test split
- Model evaluation
- Cross validation
- GridSearchCV
- Feature importance
- New data prediction

## Expected Repository Structure

```text
telecom-customer-churn-prediction/
│
├── data/
│   └── telecom_churn.csv
│
├── notebooks/
│   └── churn_analysis.ipynb
│
├── src/
│   └── main.py
│
├── models/
│   └── best_model.pkl
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Future Improvements

- Use a larger real-world telecom churn dataset
- Add hyperparameter tuning using GridSearchCV
- Add feature importance visualization
- Save model using joblib
- Build a Streamlit app for prediction
