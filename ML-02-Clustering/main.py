## Requestment##
#  pip install pandas numpy scikit-learn matplotlib

import pandas as pd
import numpy as np

# load Data
df = pd.read_csv("Data/daily_dataset.cvs")
print("Read Pass")

col = [ "energy_mean","energy_max","energy_sum","energy_std" ]
for c in col{
    #set data add Nan in data
    df[c] = pd.to_numeric(df[c], errors="coerce")
}

df_clean = 

