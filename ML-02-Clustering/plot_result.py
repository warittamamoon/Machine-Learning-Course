
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")

FEATURE_COLS = [
    "avg_daily_Kwh",
    "max_halfhour_Kwh",
    "std_daily_Kwh",
    "avg_intraday_std",
    "load_factor",
]

print("PLOT RESULT...")

if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    X_scaled = pd.read_csv(os.path.join(OUT_DIR, "X_scaled.csv"))
    clustered = pd.read_csv(os.path.join(OUT_DIR, "clustered_users.csv"))
    summary = pd.read_csv(os.path.join(OUT_DIR, "cluster_summary.csv"))

    # 1. ย่อข้อมูล 5 มิติลงเหลือ 2 มิติด้วย PCA เพื่อวาด Scatter Plot
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled[FEATURE_COLS])
    clustered["pca1"] = coords[:, 0]
    clustered["pca2"] = coords[:, 1]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # กราฟซ้าย: การกระจายตัวของทั้ง 3 กลุ่ม (PCA 2D)
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    for idx, cid in enumerate(sorted(clustered["cluster"].unique())):
        sub = clustered[clustered["cluster"] == cid]
        axes[0].scatter(
            sub["pca1"],
            sub["pca2"],
            label=f"Cluster {cid} (n={len(sub)})",
            alpha=0.6,
            s=18,
            color=colors[idx % len(colors)],
        )
    axes[0].set_title("Household Clusters (PCA 2D Projection)")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # กราฟขวา: เปรียบเทียบค่าไฟเฉลี่ยรายวัน (avg_daily_Kwh) ของแต่ละกลุ่ม
    summary_sorted = summary.sort_values("cluster")
    bars = axes[1].bar(
        [f"Cluster {c}" for c in summary_sorted["cluster"]],
        summary_sorted["avg_daily_Kwh"],
        color=colors[: len(summary_sorted)],
        width=0.5,
    )
    axes[1].set_title("Average Daily Consumption by Cluster (kWh)")
    axes[1].set_ylabel("Avg Daily Energy (kWh)")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)

    for bar in bars:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.5,
            f"{h:.2f}",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "cluster_visualization.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()

    print(f"Saved plot -> {fig_path}")
    print("=" * 40)