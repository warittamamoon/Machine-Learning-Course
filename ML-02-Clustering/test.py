import pandas as pd
df_check = pd.read_csv('../ML-02-Clustering/eeg_dataset.csv')
print(df_check.columns.tolist()[:10])
print(df_check.head(3))


##Answer show
#subject_id  session_id  age gender time_of_day  eeg_mean    eeg_std    eeg_max    eeg_min  valence  arousal  stress
#0           7           5   22      M   afternoon  0.087994  19.900146  74.278498 -77.301263        2        0       1
#1          14           1   46      F   afternoon -0.105921  19.697661  66.772557 -68.679944        1        2       1
#2          24           2   20      F     evening  0.253896  19.848347  80.748857 -70.739731        0        2       1
#this data have gender age afternoon we can't use this file 