from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans


def main():
    root = Path(__file__).resolve().parent
    data_file = root / "data" / "Mall_Customers.csv"
    output_dir = root / "data" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_file)
    X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

    kmeans = KMeans(n_clusters=5, random_state=42)
    df["Cluster"] = kmeans.fit_predict(X)

    df.to_csv(output_dir / "segmented_customers.csv", index=False)

    plt.figure(figsize=(8, 6))
    plt.scatter(X["Annual Income (k$)"], X["Spending Score (1-100)"], c=df["Cluster"])
    plt.scatter(
        kmeans.cluster_centers_[:, 0],
        kmeans.cluster_centers_[:, 1],
        s=200,
        marker="X",
    )

    plt.title("Customer Segmentation")
    plt.xlabel("Annual Income")
    plt.ylabel("Spending Score")

    plt.savefig(output_dir / "customer_segments.png")
    plt.show()

    print("Project completed successfully!")


if __name__ == "__main__":
    main()
