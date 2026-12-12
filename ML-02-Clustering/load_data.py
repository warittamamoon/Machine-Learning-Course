import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")
OUT_DIR = os.path.join(BASE_DIR,"results")
print("================================================================")
print("LOAD DATA...")

if __name__ == "__main__":
    os.makedirs( OUT_DIR , exist_ok= True )

    df = pd.read_csv(os.path.join(DATA_DIR , "daily_dataset.csv"))
    cols = [ "energy_mean","energy_max","energy_sum","energy_std" ]
    for c in cols:
        #set data add Nan in data
        df[c] = pd.to_numeric(df[c], errors="coerce")
    print("Loading...")
    #clear Nan data#
    df_clean = df.dropna(subset = cols )
    df_clean = df_clean[df_clean["energy_count"] == 48]

    out_path = os.path.join(OUT_DIR, "daily_clean.csv")
    df_clean.to_csv(out_path, index=False)
    print("CLEAN DATA SUCCESS...")
    print("================================================================")