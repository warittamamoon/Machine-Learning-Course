# Household Electricity Consumption Clustering (K-Means)

An unsupervised machine learning pipeline that segments **5,555 London households** into distinct electricity consumption profiles using **K-Means Clustering** on the [Smart Meters in London](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london?select=daily_dataset.csv) dataset.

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
```

---

## Feature Engineering

Daily smart meter records are filtered for complete days (`energy_count == 48`) and households with at least 30 active days (`active_day >= 30`), resulting in **5,555 households**. Five behavioral features are extracted per household and standardized using `StandardScaler`:

| Feature | Description |
| :--- | :--- |
| `avg_daily_Kwh` | Mean daily electricity consumption (kWh) |
| `max_halfhour_Kwh` | Mean daily peak half-hourly power draw (kWh) |
| `std_daily_Kwh` | Standard deviation of daily consumption across days (day-to-day volatility) |
| `avg_intraday_std` | Average within-day half-hourly consumption standard deviation |
| `load_factor` | Ratio of mean half-hourly load to peak half-hourly load, clipped to `[0, 1]` |

---

## Installation & Usage

**Python:** `3.11` (recommended)

1. **Install dependencies:**
   ```bash
   pip install -r Requirements.txt
   ```

2. **Download and prepare the dataset:**
   Download `daily_dataset.csv` and `informations_households.csv` from Kaggle:
   - **Dataset Link:** [Smart Meters in London (Kaggle)](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london?select=daily_dataset.csv)

   Place both downloaded CSV files inside the `Data/` directory (`Data/daily_dataset.csv` and `Data/informations_households.csv`).

3. **Run the full pipeline:**
   ```bash
   python k_cluster_run.py
   ```
   *(Alternatively, execute each module individually from `load_data.py` through `plot_result.py`.)*

---

## Results & Cluster Profiles (K = 3)

With **K = 3**, the model achieves a **Silhouette Score of `0.3627`** and segments households into three distinct behavioral groups:

### Cluster Behavior Summary

| Cluster | Households | Share | `avg_daily_Kwh` | `max_halfhour_Kwh` | `std_daily_Kwh` | `avg_intraday_std` | `load_factor` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cluster 1** | 3,357 | 60.4% | 6.176 | 0.537 | 2.061 | 0.105 | 0.250 |
| **Cluster 2** | 1,849 | 33.3% | 13.872 | 1.168 | 5.046 | 0.245 | 0.256 |
| **Cluster 0** | 349 | 6.3% | 29.835 | 2.012 | 14.530 | 0.452 | 0.322 |

* **Cluster 1 — Low-Consumption / Energy-Saving (60.4%):** Largest segment with consistently low daily consumption (`6.18 kWh/day`) and minimal fluctuation.
* **Cluster 2 — Moderate / Standard Households (33.3%):** Typical residential usage (`13.87 kWh/day`) with moderate daily and intraday variation.
* **Cluster 0 — High-Consumption / High-Volatility (6.3%):** Heavy electricity consumers (`29.84 kWh/day`, ~4.8x higher than Cluster 1) exhibiting large seasonal or high-load appliance swings (`std_daily_Kwh = 14.530`).

### Cluster Visualization (PCA 2D & Average Daily Consumption)

The first two principal components (`PC1 = 68.8%`, `PC2 = 23.3%`) capture **92.1%** of the total variance across the five standardized features:

![Cluster Visualization](figures/cluster_visualization.png)

---

## Hyperparameter Tuning (K = 2 to 8)

K-Means was evaluated across **K = 2** to **8** using **Inertia (Elbow Method)** and **Silhouette Score**:

| K | Inertia | Silhouette Score |
| :---: | :---: | :---: |
| 2 | 16,396.25 | 0.5096 |
| **3** | **12,576.48** | **0.3627** |
| 4 | 10,272.88 | 0.3253 |
| 5 | 8,836.19 | 0.3198 |
| 6 | 7,853.28 | 0.3058 |
| 7 | 7,138.08 | 0.2980 |
| 8 | 6,519.45 | 0.2868 |

* **Selection Rationale (K = 3):** Inertia drops sharply from K = 2 to K = 3 before bending at the elbow (K = 3 to 4), while maintaining a strong Silhouette Score (`0.3627`) and providing three actionable consumer tiers rather than an overly coarse binary split.

![Elbow Method and Silhouette Score](figures/tune_k_elbow_silhouette.png)
