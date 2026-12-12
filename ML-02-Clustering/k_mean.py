import os
import pandas as pd
from sklearn.cluster import KMeans

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
k = 3 #number of groph

print("K_MEAN...")

FEATURE_COLS = [
    "avg_daily_Kwh",
    "max_halfhour_Kwh",
    "std_daily_Kwh",
    "avg_intraday_std",
    "load_factor"
]

if __name__ == "__main__" :
  user_data = pd.read_csv(os.path.join(OUT_DIR, "user_features.csv"))
  X_scaled = pd.read_csv(os.path.join(OUT_DIR, "X_scaled.csv"))

  kmeans = KMeans(n_clusters=k , init="k-means++" , n_init=10 , random_state= 42)
  user_data["cluster"] = kmeans.fit_predict(X_scaled[FEATURE_COLS])

  summary = user_data.groupby("cluster")[FEATURE_COLS].mean().round(3)
  summary["user_count"] = user_data["cluster"].value_counts()

  user_data.to_csv(os.path.join(OUT_DIR, "clustered_users.csv"), index=False)
  summary.to_csv(os.path.join(OUT_DIR, "cluster_summary.csv"))

  print("Cluster Behavior Summary")
  print("=================================================================================================================================================")
  print(summary)
  print("=================================================================================================================================================")