import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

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
wscc = []

"""for i in range(1, 11):

    model = KMeans(n_clusters=i, random_state=42)

    model.fit(X_scaled)

    wscc.append(model.inertia_)


plt.plot(range(1, 11), wscc, marker="o")

plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")

plt.show()"""


model = KMeans(n_clusters=4, random_state=42)
df["cluster"] = model.fit_predict(X_scaled)

print(df)

new_customers = pd.DataFrame({"Age": [24, 40, 58], "Income": [28000, 50000, 85000]})

new_customers_scqled = scaler.transform(new_customers)
prediction = model.predict(new_customers_scqled)
print(prediction)
