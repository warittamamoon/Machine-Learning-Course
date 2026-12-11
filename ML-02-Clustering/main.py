## Requestment##
#  pip install pandas numpy scikit-learn matplotlib

import pandas as pd
import numpy as np

# load Data
df = pd.read_csv("Data/daily_dataset.csv")
print("Read Pass")

cols = [ "energy_mean","energy_max","energy_sum","energy_std" ]
for c in cols:
    #set data add Nan in data
    df[c] = pd.to_numeric(df[c], errors="coerce")

df_clean = df.dropna(subset = cols )

