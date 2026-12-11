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
#requestment#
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

df = pd.read_csv('../ML-02-Clustering/Old develoment/features_raw.csv')
df.head()

class EEGDataset2:
    def __init__(self, train_csv, seconds=0.500, fs=256, data_portion=1, normalize=True, isolated_channels=False):
        assert data_portion > 0.0 and data_portion <= 1, 'data_portion should be > 0 and <= 1'
        
        self.isolated_channels = isolated_channels
        self.normalize = normalize
        self.train_csv = train_csv
        self.seconds = seconds
        self.fs = fs
        self.data_portion = data_portion
    
    def get_data(self):
        df = pd.read_csv(self.train_csv)
        array_size = int(self.seconds * self.fs)
        # Dataset shape is: [data x channels]
        # we want shape: [segments x features]
        
        if self.normalize:
            df = (df - df.mean()) / df.std()
 
        if self.isolated_channels:
            channels = []
            for channel in df.columns[0:32]:
                isolated_channel = []
                for i in range(int(len(df) / array_size)):
                    isolated_channel.append(df[channel][i*array_size:(i+1)*array_size].to_numpy())
                channels.append(np.array(isolated_channel))
            return np.array(channels)
            
        dataset = []
        
        for channel in df.columns[0:32]:
            for i in range(int(len(df) / array_size)):
                dataset.append(df[channel][i*array_size:(i+1)*array_size].to_numpy())
                
        return np.array(dataset)
train_csv = '../ML-02-Clustering/features_raw.csv'
eegDataset = EEGDataset2(train_csv, seconds, fs, data_portion, normalize=True)

train_dataset = eegDataset.get_data()
train_dataset.shape
clf = hbos.HBOS(n_bins=17, alpha=0.07, tol=0.5,contamination=.15)
clf.fit(train_dataset)

print("="*20)
print("TRAINING THE MODEL")

pred = clf.predict(train_dataset)

for i in range(len(pred)):    
    plt.rcParams["figure.figsize"] = (20,8)
    
    if pred[i] == 1: plt.plot(range(128*i,128*(i+1)), train_dataset[i], color='red')
    else: plt.plot(range(128*i,128*(i+1)), train_dataset[i], color='b')


plt.show()

#########################################################################################

channels = 32
selected_channels = 32
dataset_trial_duration = 1200 # Original dataset size of each trial (1.2 seconds)
fs = 1000.0        # Original dataset eeg sampling rate
seconds = 0.5      # Size of each segment we want
new_fs = 256.0     # Resize the dataset eeg sampling rate to 250.0 Hz
initial_time = 500 # We aren't going to pick the firsts 500ms because don't contain noise

class EEGDataset:
    def __init__(self, data, datalabels, labels, artifact_label, seconds=0.3, fs=1000.0, new_fs=500.0, initial_time=200, channels=22, normalize=True):
        self.normalize = normalize
        self.data = np.load(data)
        self.datalabels = np.load(datalabels)
        
        self.labels = labels
        self.artifact_label = artifact_label
        
        self.seconds = seconds
        self.fs = fs 
        self.duration = int(self.fs * self.seconds)
        self.initial_time = initial_time
        self.channels = channels
        
    def get_trials_from_channels(self):
        trials = []
        classes = []
        artifacts = []
        
        if self.normalize:
            self.data = (self.data - self.data.mean()) / self.data.std()
        
        for i in range(self.data.shape[2]):
            class_ = self.datalabels[i]
            if class_ not in self.labels:
                                continue
            # [channels x duration, trials]
            for channel in range(self.data.shape[0]):
                trial = self.data[channel,self.initial_time:self.duration+self.initial_time,i]
                trials.append(trial)
                classes.append(class_)
            
                if class_ == self.artifact_label: artifacts.append(1)
                else: artifacts.append(0)
        
        # Converting to np array
        trials = np.array(trials)
        
        # Resampling to 500 Hz
        trials = signal.resample(trials, int(new_fs*seconds), axis=1)
                
        return trials, classes, artifacts
train_data_path = '../ML-02-Clustering/eeg_dataset.csv'
train_datalabels_path = '../ML-02-Clustering/eeg_dataset.csv'
train_labels = [7,8,9,10,11,12,13]
train_artifact_label = 7

## shape: [chans x ms x epochs]

dataset = EEGDataset(train_data_path, train_datalabels_path, train_labels, train_artifact_label, seconds, fs, new_fs, initial_time, selected_channels)
train_eegData, train_classes, train_artifacts = dataset.get_trials_from_channels()
train_eegData.shape
plt.rcParams["figure.figsize"] = (6.4,4.8)
plt.plot(train_eegData[10])
plt.show()