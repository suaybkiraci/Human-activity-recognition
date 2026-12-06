import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from tensorflow.keras.models import load_model

# Load test data
X_test = np.load('X_test_scaled.npy')
y_test = np.load('y_test_cat.npy')
model= load_model('best_model.h5')

y_pred_probs = model.predict(X_test)
y_pred_classes = np.argmax(y_pred_probs, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

# define class names
activity_labels = [
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING"
]

print(f'Test accuracy: {accuracy_score(y_true_classes, y_pred_classes):.4f}')
print(f'Test macro-F1: {f1_score(y_true_classes, y_pred_classes, average="macro"):.4f}')

# Classification report
print(classification_report(y_true_classes, y_pred_classes, target_names=activity_labels))

# Confusion matrix
cm = confusion_matrix(y_true_classes, y_pred_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=activity_labels,
            yticklabels=activity_labels)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()