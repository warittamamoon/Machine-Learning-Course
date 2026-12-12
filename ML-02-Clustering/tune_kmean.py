import os
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")

print("TUNE K-MEAN...")

if __name__ == "__main__":
        os.makedirs(FIG_DIR,exist_ok=True)
        X_scaled = pd.read_csv(os.path.join(OUT_DIR, "X_scaled.csv"))
    
        records = []
        for k in range (2,9):

            km = KMeans(n_clusters = k , init = "k-means++", n_init = 10, random_state = 42)

            labels = km.fit_predict(X_scaled)
            sil = silhouette_score(X_scaled , labels)

            records.append({
                "k":k,
                "inertia": round(km.inertia_,2),
                "silhouette": round(sil,4),
            })

            print(f"k = {k} | Inertia={km.inertia_:,.1f} | silhouette={sil:.4f}")

        tune_df = pd.DataFrame(records)
        tune_df.to_csv(os.path.join(OUT_DIR, "tune_k_results.csv"), index=False)

        fig, axes = plt.subplots(1 , 2, figsize=(12,4.5))
        axes[0].plot(tune_df["k"],tune_df["inertia"],marker="o",linewidth=2)
        axes[0].set_title("Elbow Method (Inertia)")
        axes[0].set_xlabel("Number of Clusters (k)")
        axes[0].set_ylabel("Inertia")
        axes[0].grid(True, linestyle="--", alpha=0.5)

        axes[1].plot(tune_df["k"], tune_df["silhouette"], marker="s", color="darkorange", linewidth=2)
        axes[1].set_title("Silhouette Score by K")
        axes[1].set_xlabel("Number of Clusters (K)")
        axes[1].set_ylabel("Silhouette Score")
        axes[1].grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        fig_path = os.path.join(FIG_DIR, "tune_k_elbow_silhouette.png")
        plt.savefig(fig_path, dpi=150)
        plt.close()

        print("================================================================")
