import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.optimizers import Adam
from model import build_inception_model
import tensorflow as tf

tf.keras.utils.set_random_seed(1)

# Load preprocessed data
X_train = np.load('X_train_scaled.npy')
y_train = np.load('y_train_cat.npy')
X_val = np.load('X_val_scaled.npy')
y_val = np.load('y_val_cat.npy')

# inception model
input_shape = (X_train.shape[1], X_train.shape[2])  # (128, 9)
num_classes = y_train.shape[1]

model = build_inception_model(input_shape, num_classes)
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
# callbacks: ModelCheckpoint, EarlyStopping
early_stop=EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
checkpoint=ModelCheckpoint('best_model.h5', monitor='val_loss', save_best_only=True)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50, 
    batch_size=32,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

# Plot training & validation accuracy/loss
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()