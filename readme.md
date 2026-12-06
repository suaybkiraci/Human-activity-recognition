# Human Activity Recognition with a 1D Inception CNN

Classifies six daily activities (walking, walking upstairs, walking downstairs, sitting, standing,
laying) from raw smartphone accelerometer and gyroscope signals, using an Inception-style 1D CNN.

## Data

[UCI HAR Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones):
30 people wearing a phone on the waist, 2.56 s windows of 128 readings × 9 inertial channels
(body acceleration, gyroscope and total acceleration on x/y/z). The model uses the raw
`Inertial Signals`, not the 561 hand-crafted features.

The official split keeps people apart: 21 subjects for training, 9 for testing. For early stopping,
5 of the training subjects are held out as a validation set, so the test set is never used during
training and both validation and test measure accuracy on people the model has not seen.

| Split | Subjects | Windows |
| --- | --- | --- |
| Train | 16 | 5,619 |
| Validation | 5 (3, 15, 19, 22, 30) | 1,733 |
| Test | 9 | 2,947 |

## Model

Two Inception modules (parallel 1, 3 and 5 kernel convolutions plus a pooled branch, 32 filters
each), batch normalization, global average pooling, a 32-unit dense layer and softmax. Inputs are
standardized per channel with scalers fitted on the training subjects only.

## Results

Test set (9 unseen subjects), three training runs with different seeds:

| Metric | Result |
| --- | --- |
| Accuracy | 93.1% ± 0.3 (92.7–93.3) |
| Macro-F1 | 93.2% ± 0.3 |

| Activity | F1 (seed 1) |
| --- | --- |
| Walking | 0.99 |
| Walking upstairs | 0.95 |
| Walking downstairs | 0.97 |
| Sitting | 0.83 |
| Standing | 0.87 |
| Laying | 1.00 |

Most errors are sitting vs. standing: with the phone on the waist both are near-static postures
with similar orientation, which is the known hard pair in this dataset.

## How to run

Download the dataset, extract `UCI HAR Dataset/` into the project folder, then:

```bash
pip install -r requirements.txt
python load_data.py       # raw inertial signals -> .npy
python preprocessing.py   # subject-held-out validation split, per-channel scaling
python train.py           # trains, early stopping on the validation subjects -> best_model.h5
python test.py            # accuracy, macro-F1, per-class report, confusion matrix
```
