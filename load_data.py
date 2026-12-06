"""
Human activity recognition with Inception

Problem Definition:
    - sensor data is produced in wearable devices ( smartphones, smartwatches )
    - this data is time series data.
    - the goal is to classify different human activities with inception architecture.
    - activities include walking, sitting, standing, laying, walking upstairs, walking downstairs.

Dataset:
    - https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
    
Plan:
    - load_data.py
    - preprocessing.py: one hot encoding, normalization.
    - model.py: build inception model.
    - train.py
    - test.py
libraries:
pip install numpy pandas matplotlib scikit-learn tensorflow seaborn

"""

import numpy as np
import os

# read segmented inertial signals
def load_inertial_signals(folder_path, subset='train'):
    """
    folder_path: UCI HAR Dataset/train/Inertial Signals/
    subset: 'train' or 'test'
    """
    signal_names = [
        "body_acc_x", "body_acc_y", "body_acc_z",
        "body_gyro_x", "body_gyro_y", "body_gyro_z",
        "total_acc_x", "total_acc_y", "total_acc_z"
    ]
    signals_data = []
    for signal in signal_names:
        filename = f"{signal}_{subset}.txt"
        file_path = os.path.join(folder_path, filename)
        data = np.loadtxt(file_path)
        signals_data.append(data)

    # shape: (9, num_samples, 128) -> (num_samples, 128, 9)
    stacked = np.stack(signals_data, axis=0).transpose(1, 2, 0)
    return stacked

X_train = load_inertial_signals('UCI HAR Dataset/train/Inertial Signals', subset='train')
X_test = load_inertial_signals('UCI HAR Dataset/test/Inertial Signals', subset='test')
y_train = np.loadtxt('UCI HAR Dataset/train/y_train.txt').astype(int) - 1 
y_test = np.loadtxt('UCI HAR Dataset/test/y_test.txt').astype(int) - 1
# subject ids: the official split keeps train and test people apart (21 vs 9 subjects)
subject_train = np.loadtxt('UCI HAR Dataset/train/subject_train.txt').astype(int)

print(X_train.shape)  # (7352, 128, 9)
print(X_test.shape)   # (2947, 128, 9)
print(y_train.shape)  # (7352,)
print(y_test.shape)   # (2947,)

np.save('X_train.npy', X_train)
np.save('X_test.npy', X_test)
np.save('y_train.npy', y_train)
np.save('y_test.npy', y_test)
np.save('subject_train.npy', subject_train)