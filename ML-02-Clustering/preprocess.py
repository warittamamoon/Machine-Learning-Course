import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")
OUT_DIR = os.path.join(BASE_DIR, "results")

print("PREPROCESS...")

FEATURE_COLS = [
    "avg_daily_Kwh",
    "max_halfhour_Kwh",
    "std_daily_Kwh",
    "avg_intraday_std",
    "load_factor"
]

if __name__ == "__main__":
    df_clean = pd.read_csv(os.path.join(OUT_DIR , "daily_clean.csv"))
    info_df = pd.read_csv(os.path.join(DATA_DIR, "informations_households.csv"))
    
    print("READ CSV")

    user_data = (
        df_clean.groupby("LCLid")
            .agg(
            active_day = ("day" , "count"),
            avg_daily_Kwh = ("energy_sum" , "mean"),
            max_halfhour_Kwh = ("energy_max","mean"),
            std_daily_Kwh = ("energy_sum" , "std"),
            mean_halfhour_Kwh = ("energy_mean" , "mean"),
            avg_intraday_std=("energy_std" , "mean")
        )
        .reset_index()
    )

    user_data = user_data[user_data[ "active_day" ] >= 30]

    user_data["load_factor"] = (
        user_data["mean_halfhour_Kwh"] / user_data["max_halfhour_Kwh"]
    ).clip(0,1)

    user_data = user_data.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    print("LOAD LCLid...")

    user_data = pd.merge(user_data, info_df , on="LCLid", how="left")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(user_data[FEATURE_COLS])
    df_scaled = pd.DataFrame(X_scaled, columns=FEATURE_COLS)

    user_data.to_csv(os.path.join(OUT_DIR, "user_features.csv"), index=False)
    df_scaled.to_csv(os.path.join(OUT_DIR,"X_scaled.csv"), index=False)

    print("PREPROCESS SUCCES...")
    print("================================================================")