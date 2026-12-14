
import tensorflow as tf
import numpy as np

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from prepare_dataset import test_ds, class_names

MODEL_PATH = "models/best_mango_model.keras"

print("\nMANGO DISEASE CLASSIFICATION REPORT")
print("=" * 50)

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Get actual labels and predictions
y_true = []
y_pred = []

for images, labels in test_ds:
    predictions = model.predict(images, verbose=0)

    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(predictions, axis=1))

# Classification report
print("\nCLASSIFICATION REPORT")
print("-" * 50)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )
)

# Confusion matrix
print("\nCONFUSION MATRIX")
print("-" * 50)

cm = confusion_matrix(y_true, y_pred)

print(cm)

print("\nClassification report completed successfully!")
