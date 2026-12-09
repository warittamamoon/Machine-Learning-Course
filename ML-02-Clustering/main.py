import os
import numpy as np
from pyod.models import hbos
from pyod.utils.data import evaluate_print
from sklearn.metrics import confusion_matrix,cohen_kappa_score,f1_score
from scipy import signal
import matplotlib.pyplot as plt
import pickle
import pandas as pd

#####
#pip install pyod
#pip install pandas
#####

#####
# Trial or epoch = eeg segment
#####

channels = 32
seconds = 0.5    # Size of each segment we want
fs = 256.0         # Dtaset eeg sampling rate
data_portion = 1
save_model = False

df = pd.read_csv('../ML-02-Clustering/features_raw.csv')
df.head()

print(df.head())

plt.plot(df['Fp1'])

plt.plot(df['AF3'])

plt.plot(df['F3'])

plt.show()