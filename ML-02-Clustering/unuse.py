## Requestment##
#  pip install pandas numpy scikit-learn matplotlib

import pandas as pd
import numpy as np

# load Data
df = pd.read_csv("Data/daily_dataset.csv")
print("Read Pass!")

cols = [ "energy_mean","energy_max","energy_sum","energy_std" ]
for c in cols:
    #set data add Nan in data
    df[c] = pd.to_numeric(df[c], errors="coerce")

#clear Nan data#
df_clean = df.dropna(subset = cols )
df_clean = df_clean[df_clean["energy_count"] == 48]
print("Clear Trash Data Pass!")

#collect data to in one line#
user_features = (
    df_clean.groupby("LCLid")
    .agg(
        active_day = ("day" , "count"),
        avg_daily_Kwh = ("energy_sum" , "mean"),
        max_halfhour_Kwh = ("energy_max","mean"),
        std_daily_Kwh = ("energy_sum" , "std"),
        mean_halfhour_Kwh = ("energy_mean" , "mean"),
        avg_intraday_std=("energy_std" , "std")
    )
)
print("consolidated Pass!")

user_features = user_features[user_features[ "active_day" ] >= 30].dropna()

user_features["load_factor"] = (
    user_features["mean_halfhour_Kwh"] / user_features["max_halfhour_Kwh"]
).clip(0,1)
print("Load factor pass!")

