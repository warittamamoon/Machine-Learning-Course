import os
import pandas as pd
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")

if __name__ == "__main__":
  X_scaled = pd.read_csv(os.path.join(OUT_DIR, "X_scaled.csv"))
  clutered = pd.read_csv(os.path.join(OUT_DIR, "clustered_users.csv"))
  labels = clutered["cluster"]

  metrics = pd.DataFrame(
    [
      {
        "n_clusters" : labels.nunique(),
        "silhouette_score" : round(silhouette_score(X_scaled, labels), 4),
        "davies_bouldin_index" : round(davies_bouldin_score(X_scaled, labels), 4),
        "calinski_harabasz_index" : round(calinski_harabasz_score(X_scaled, labels), 2),
      }
    ]
  )

  out_path = os.path.join(OUT_DIR, "evaluation_metrics.csv")
  metrics.to_csv(out_path, index=False)

print("Evaluation...")
print("================================================================")