# Household Electricity Consumption Clustering (K-Means)

An unsupervised machine learning pipeline that segments **5,555 London households** into distinct electricity consumption profiles using **K-Means Clustering** on the *Smart Meters in London* dataset.

---

## Project Structure

```text
ML-02-Clustering/
├── Data/                         # Raw datasets (ignored in Git)
│   ├── daily_dataset.csv
│   └── informations_households.csv
├── figures/                      # Generated visualizations
│   ├── cluster_visualization.png
│   └── tune_k_elbow_silhouette.png
├── results/                      # Processed data, cluster assignments & metrics
│   ├── user_features.csv
│   ├── X_scaled.csv
│   ├── clustered_users.csv
│   ├── cluster_summary.csv
│   ├── evaluation_metrics.csv
│   └── tune_k_results.csv
├── load_data.py                  # Step 1: Load & filter complete daily records (48 half-hours)
├── preprocess.py                 # Step 2: Engineer household features & apply StandardScaler
├── k_mean.py                     # Step 3: Train K-Means model (K=3) & generate cluster summary
├── evaluation.py                 # Step 4: Compute Silhouette, Davies-Bouldin & Calinski-Harabasz scores
├── tune_kmean.py                 # Step 5: Evaluate K=2..8 (Elbow Method & Silhouette Score)
├── plot_result.py                # Step 6: Generate 2D PCA cluster projection & consumption bar chart
├── k_cluster_run.py              # Master pipeline script executing Steps 1–6 sequentially
├── Requirements.txt              # Python dependencies
└── README.md

