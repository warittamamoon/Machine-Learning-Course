import os
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMean
from sklearn.metrics import silhouette_score

BASE_DIR = os.path.join(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")

print("TUNE K-MEAN...")

if __name__ == "__main__":
        os.makedirs(FIG_DIR,exist_ok=True)
        X_scaled = pd.read_csv(os.path.join(OUT_DIR, "X_scaled.csv"))
        
        records = []
        for k in range (2,9):
        km = KMean(n_clusters = k , init = "k-means++", n_init = 10, random_state = 42)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled , labels)
        records.append({
            "K":k,
            "intertia": round(km.inertia_,2),
            "silhouette": round(sil,4),
        })
        print(f"k = {k} | Inertia={km.inertia_:,.1f} | silhouette={sil:.4f}")
        