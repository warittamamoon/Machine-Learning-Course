import os
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR , "Data" , "earthquake1826_2026.csv")
RESULT_CSV_DIR = os.path.join(BASE_DIR , "result_csv")

os.makedirs(RESULT_CSV_DIR , exist_ok=True)

def preprocess_data():
    
    print("PREPROCRESS DATA...")

    df = pd.read_csv(DATA_PATH)

    df = df[df["type"]== "earthquake"].copy()
    df["time"] = pd.to_datetime(df["time"], format="mixed", utc=True, errors="coerce")
    df = df.dropna(subset=["time", "depth", "mag"])

    df["Year"] = df["time"].dt.year
    df["Month"] = df["time"].dt.month
    df["DayOfWeek"] = df["time"].dt.dayofweek
    df["Hour"] = df["time"].dt.hour
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)


    #drop data that nah over 60% in file (nst , gap , dmin ,horizontalerror)
    df["rms"] = df["rms"].fillna(df["rms"].median())
    df["depthError"] = df["depthError"].fillna(df["depthError"].median())

    #Taget
    df["mag_class"] = pd.qcut(df["mag"], q=3, labels=["Low", "Medium", "High"])
    print("\n--- Class Distribution (Target: mag_class) ---")
    print(df["mag_class"].value_counts().sort_index())

    print("\n--- Magnitude Range per Class ---")
    print(df.groupby("mag_class", observed=False)["mag"].agg(["min", "max", "count"]))

    # col for train model (cut id place updated status (data leakage))
    feature_cols = [
        "latitude",
        "longitude",
        "depth",
        "rms",
        "depthError",
        "Year",
        "Month",
        "DayOfWeek",
        "Hour",
        "IsWeekend",
    ]
    Taget_col = "mag_class"

    df_final = df[feature_cols + [Taget_col]].copy()

    train_df , test_df = train_test_split(
       df_final,
       test_size=0.2,
       random_state=42,
       stratify=df_final[Taget_col],
    )

    train_path = os.path.join(RESULT_CSV_DIR , "train_data.csv")
    test_path = os.path.join(RESULT_CSV_DIR , "test_data.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    return train_df, test_df

if __name__ == "__main__":
  preprocess_data()