import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

data = {
    "CustomerID": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    "Age": [20, 22, 25, 27, 30, 35, 50, 55, 58, 60, 62, 65],
    "Income": [
        20000,
        25000,
        30000,
        35000,
        40000,
        45000,
        70000,
        75000,
        80000,
        85000,
        90000,
        95000,
    ],
}

df = pd.DataFrame(data)

X = df[["Age", "Income"]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = KMeans(n_clusters=2, random_state=42)

df["Cluster"] = model.fit_predict(X_scaled)

print(df)

new_customer = pd.DataFrame({"Age": [28], "Income": [38000]})

new_customer_scaled = scaler.transform(new_customer)

prediction = model.predict(new_customer_scaled)

print("New Customer Cluster:", prediction[0])
