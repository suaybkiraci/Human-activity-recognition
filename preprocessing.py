import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import to_categorical
import joblib

X_train = np.load('X_train.npy')
y_train = np.load('y_train.npy')
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')
subject_train = np.load('subject_train.npy')

# validation set = 5 whole training subjects, so early stopping never sees the test set
# and, like the test set, validation measures performance on people the model has not seen
VAL_SUBJECTS = np.random.RandomState(0).choice(np.unique(subject_train), 5, replace=False)
val_mask = np.isin(subject_train, VAL_SUBJECTS)
X_val, y_val = X_train[val_mask], y_train[val_mask]
X_train, y_train = X_train[~val_mask], y_train[~val_mask]
print(f'validation subjects: {sorted(VAL_SUBJECTS.tolist())}')
print(f'train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)} windows')

num_classes = 6
splits = {'train': (X_train, y_train), 'val': (X_val, y_val), 'test': (X_test, y_test)}

# per-channel standardisation, fitted on the training subjects only
scalers = {i: StandardScaler().fit(X_train[:, :, i]) for i in range(X_train.shape[2])}
for name, (X, y) in splits.items():
    X_scaled = np.zeros_like(X)
    for i, scaler in scalers.items():
        X_scaled[:, :, i] = scaler.transform(X[:, :, i])
    np.save(f'X_{name}_scaled.npy', X_scaled)
    np.save(f'y_{name}_cat.npy', to_categorical(y, num_classes=num_classes))

joblib.dump(scalers, 'scalers.pkl')
